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

# Ensure ~/.cargo/bin is on PATH for rustup-managed cargo
export PATH="$HOME/.cargo/bin:$PATH"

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
# NOTE: pkg-config and libssl-dev are required by reqwest (TLS)
# They must come before Rust install so cargo can link OpenSSL.
log "System packages"
APT_PKGS=(python3.11 python3.11-venv python3.11-dev build-essential git tmux curl ca-certificates pkg-config libssl-dev)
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

# ---------- 3. Rust toolchain ----------
log "Rust toolchain"
if ! need cargo; then
    log "Installing Rust via rustup"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
fi
log "Rust: $(rustc --version), Cargo: $(cargo --version)"

# ---------- 3b. Build Rust binaries ----------
log "Building Rust workspace (release)"
pushd "$REPO_ROOT/rust" >/dev/null
cargo build --release 2>&1
popd >/dev/null
RUST_BIN="$REPO_ROOT/rust/target/release"
log "Rust binaries: sentinellm-api, sentinellm-proxy"

# ---------- 4. python venv ----------
log "Python venv"
if [ ! -d .venv ]; then
    python3.11 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel >/dev/null

# ---------- 5. python deps ----------
log "Python deps"
if ! python -c "import torch" 2>/dev/null; then
    pip install torch --index-url https://download.pytorch.org/whl/cu121
fi
pip install -e '.[llm]'
pip show fastapi >/dev/null 2>&1 || pip install fastapi
pip show peft    >/dev/null 2>&1 || pip install 'peft<0.15'
pip show vllm    >/dev/null 2>&1 || pip install vllm
log "torch $(python -c 'import torch;print(torch.__version__, "cuda="+str(torch.cuda.is_available()))')"

# ---------- 6. frontend build ----------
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

# ---------- 7. adapter reconstruction (from docker/entrypoint.sh) ----------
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

# ---------- 8. tmux session ----------
SESS=sentinellm
if tmux has-session -t "$SESS" 2>/dev/null; then
    log "Killing existing tmux session '$SESS'"
    tmux kill-session -t "$SESS"
fi

log "Starting tmux session '$SESS'"

# Window 0 — vLLM: serves the Qwen + LoRA adapter on port 8001
# The adapter is loaded by name via --lora-modules; vLLM uses PagedAttention
# and continuous batching — much faster than plain transformers inference.
VLLM_MODEL="Qwen/Qwen2.5-7B-Instruct"
VLLM_LORA_NAME="sentinellm"
VLLM_PORT=8001
VLLM_CMD="source '$REPO_ROOT/.venv/bin/activate' && \
    vllm serve '$VLLM_MODEL' \
        --enable-lora \
        --lora-modules $VLLM_LORA_NAME='$CHECKPOINT_DIR' \
        --host 127.0.0.1 --port $VLLM_PORT 2>&1"

if [ -f "$CHECKPOINT_DIR/adapter_model.safetensors" ]; then
    tmux new-session -d -s "$SESS" -n vllm \
        "cd '$REPO_ROOT' && eval $VLLM_CMD"
    log "vLLM window started (port $VLLM_PORT) — waiting ~30s for it to be ready"
    # Poll until vLLM responds or give up after 120s
    for i in $(seq 1 24); do
        sleep 5
        if curl -sf "http://127.0.0.1:$VLLM_PORT/health" >/dev/null 2>&1; then
            log "vLLM ready"; break
        fi
        log "vLLM not ready yet (${i}/24)..."
    done
    VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
else
    warn "No adapter found — starting vLLM without LoRA (base Qwen model)"
    VLLM_CMD="source '$REPO_ROOT/.venv/bin/activate' && \
        vllm serve '$VLLM_MODEL' --host 127.0.0.1 --port $VLLM_PORT 2>&1"
    tmux new-session -d -s "$SESS" -n vllm \
        "cd '$REPO_ROOT' && eval $VLLM_CMD"
    VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
    VLLM_LORA_NAME="$VLLM_MODEL"
fi

# Window 1 — Rust API backend (Axum, zero Python overhead at runtime).
# SENTINELLM_VLLM_URL tells the binary which vLLM server to call for SFT classification.
tmux new-window -t "$SESS" -n backend \
    "cd '$REPO_ROOT' && \
     SENTINELLM_VLLM_URL='$VLLM_URL' \
     SENTINELLM_VLLM_MODEL='$VLLM_LORA_NAME' \
     '$RUST_BIN/sentinellm-api' --host 127.0.0.1 --port 8000"

# Window 2 — Next.js frontend
tmux new-window -t "$SESS" -n frontend \
    "cd '$REPO_ROOT/GUI_frontend' && npm run start -- --hostname 127.0.0.1 --port 3000"

# ---------- 9. usage ----------
cat <<EOF

================================================================
SentinelLM is starting in tmux session '$SESS'.

From your laptop, open the SSH tunnel:
  ssh -L 3000:localhost:3000 -L 8000:localhost:8000 user@<this-host>

Then point your browser at:
  http://localhost:3000

Attach to the tmux session:   tmux attach -t $SESS
Switch window:                Ctrl-B then 0 (vllm) / 1 (backend) / 2 (frontend)
Detach:                       Ctrl-B then D
Stop everything:              tmux kill-session -t $SESS

Windows:
  0 vllm    — vLLM serving Qwen2.5-7B + LoRA adapter on port 8001
  1 backend — Rust sentinellm-api on port 8000 (calls vLLM for SFT classification)
  2 frontend — Next.js GUI on port 3000

First request will be slow while vLLM loads the model into VRAM (~30-90s).
================================================================
EOF
