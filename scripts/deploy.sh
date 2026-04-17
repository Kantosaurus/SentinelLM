#!/usr/bin/env bash
#
# Idempotent deploy + relaunch for SentinelLM on a rented H100 (no Docker).
# Usage:   ./scripts/deploy.sh
# Access:  ssh -L 3000:localhost:3000 -L 8000:localhost:8000 user@<gpu-host>
#          then open http://localhost:3000 in your browser.
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

need() { command -v "$1" >/dev/null 2>&1; }
log()  { printf '\n\033[1;36m[deploy]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[deploy]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[deploy]\033[0m %s\n' "$*" >&2; exit 1; }

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    need sudo || die "sudo required but not installed"
    SUDO="sudo"
fi

# ---------- 1. preflight ----------
log "Preflight"
need nvidia-smi || die "nvidia-smi not found; is this a GPU host?"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1

# ---------- 2. system packages ----------
log "System packages"
APT_PKGS=(python3.11 python3.11-venv python3.11-dev build-essential git tmux curl ca-certificates)
MISSING=()
for p in "${APT_PKGS[@]}"; do
    dpkg -s "$p" >/dev/null 2>&1 || MISSING+=("$p")
done
if [ "${#MISSING[@]}" -gt 0 ]; then
    log "Installing: ${MISSING[*]}"
    $SUDO apt-get update -y
    $SUDO apt-get install -y "${MISSING[@]}"
else
    log "apt packages already satisfied"
fi

if ! need node; then
    log "Installing Node.js 20 LTS via NodeSource"
    curl -fsSL https://deb.nodesource.com/setup_20.x | ${SUDO:+$SUDO -E} bash -
    $SUDO apt-get install -y nodejs
fi
log "Node: $(node --version), npm: $(npm --version)"

# ---------- 3. python venv ----------
log "Python venv"
if [ ! -d .venv ]; then
    python3.11 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel >/dev/null

# ---------- 4. python deps ----------
log "Python deps"
if ! python -c "import torch" 2>/dev/null; then
    pip install torch --index-url https://download.pytorch.org/whl/cu121
fi
if ! python -c "import sentinellm" 2>/dev/null; then
    pip install -e '.[llm]'
fi
pip show fastapi >/dev/null 2>&1 || pip install fastapi
pip show peft    >/dev/null 2>&1 || pip install 'peft<0.15'
log "torch $(python -c 'import torch;print(torch.__version__, "cuda="+str(torch.cuda.is_available()))')"

# ---------- 5. frontend build ----------
log "Frontend"
pushd GUI_frontend >/dev/null
if [ ! -d node_modules ]; then
    npm ci
fi
if [ ! -f .next/BUILD_ID ] || [ package.json -nt .next/BUILD_ID ]; then
    npm run build
else
    log "frontend build up to date; skipping"
fi
popd >/dev/null

# ---------- 6. adapter reconstruction (from docker/entrypoint.sh) ----------
log "LoRA adapter"
CHECKPOINT_DIR="$REPO_ROOT/checkpoints"
TARGET="$CHECKPOINT_DIR/adapter_model.safetensors"
mkdir -p "$CHECKPOINT_DIR"
if [ ! -f "$TARGET" ]; then
    PARTS=$(ls "$CHECKPOINT_DIR"/sentinellm-lora-part-* 2>/dev/null | sort || true)
    if [ -n "$PARTS" ]; then
        log "Reconstructing adapter from split parts"
        BUNDLE="$CHECKPOINT_DIR/adapter_bundle.zip"
        # shellcheck disable=SC2086
        cat $PARTS > "$BUNDLE.tmp" && mv "$BUNDLE.tmp" "$BUNDLE"
        if python -c "import zipfile,sys; zipfile.ZipFile('$BUNDLE').testzip()" 2>/dev/null; then
            log "Detected zip bundle; extracting"
            python -m zipfile -e "$BUNDLE" "$CHECKPOINT_DIR"
        else
            log "Raw concat; writing $TARGET"
            # shellcheck disable=SC2086
            cat $PARTS > "$TARGET.tmp" && mv "$TARGET.tmp" "$TARGET"
        fi
    else
        warn "no $TARGET and no sentinellm-lora-part-* found — scp an adapter into $CHECKPOINT_DIR before /analyze"
    fi
else
    log "adapter present at $TARGET"
fi

# ---------- 7. tmux session ----------
SESS=sentinellm
if tmux has-session -t "$SESS" 2>/dev/null; then
    log "Killing existing tmux session '$SESS'"
    tmux kill-session -t "$SESS"
fi

log "Starting tmux session '$SESS'"
# ---------- backend launch: dual-model loading ----------
# The backend loads BOTH the base and the fine-tuned (LoRA-adapter) Qwen
# into VRAM at startup whenever $CHECKPOINT_DIR contains adapter_model.safetensors.
# The runtime GUI eval-page toggle decides per-request which variant serves
# each /eval/start call; /analyze always uses the fine-tuned variant.
# To run base-only (single 7B in VRAM): delete
# "$CHECKPOINT_DIR/adapter_model.safetensors" before launching, and the
# server will boot with only the base pipeline.
tmux new-session -d -s "$SESS" -n backend \
    "cd '$REPO_ROOT' && source .venv/bin/activate && \
     SENTINELLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct \
     SENTINELLM_ADAPTER_PATH='$CHECKPOINT_DIR' \
     SENTINELLM_QUANTIZE=none \
     uvicorn GUI_backend.main:app --host 127.0.0.1 --port 8000"

tmux new-window -t "$SESS" -n frontend \
    "cd '$REPO_ROOT/GUI_frontend' && npm run start -- --hostname 127.0.0.1 --port 3000"

# ---------- 8. usage ----------
cat <<EOF

================================================================
SentinelLM is starting in tmux session '$SESS'.

From your laptop, open the SSH tunnel:
  ssh -L 3000:localhost:3000 -L 8000:localhost:8000 user@<this-host>

Then point your browser at:
  http://localhost:3000

Attach to the tmux session:   tmux attach -t $SESS
Switch window:                Ctrl-B then 0 (backend) / 1 (frontend)
Detach:                       Ctrl-B then D
Stop everything:              tmux kill-session -t $SESS

First request will be slow while models load into VRAM:
  - ~60-90s when the LoRA adapter is present (both base + fine-tuned 7B loaded).
  - ~30-60s in base-only mode (single 7B loaded).
================================================================
EOF
