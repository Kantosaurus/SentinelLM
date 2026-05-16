# SentinelLM — Rust Rewrite Notes

This document covers what changed, what stayed the same, and what to expect the
first time you SSH into the GPU server and run `./scripts/deploy.sh`.

---

## What changed

| Component | Before (Python) | After (Rust) |
|---|---|---|
| Analysis pipeline (layers 1–4 + SFT) | `src/sentinellm/analysis/` | `rust/crates/sentinellm-analysis/` |
| Symbolic engine + rules | `src/sentinellm/symbolic/` | `rust/crates/sentinellm-symbolic/` |
| LLM backends (Anthropic, OpenAI, mock) | `src/sentinellm/backends/` | `rust/crates/sentinellm-backends/` |
| ASP wire protocol (signing, nonces, keys) | `src/sentinellm/protocol/` | `rust/crates/sentinellm-protocol/` |
| Core types + config | `src/sentinellm/core/` | `rust/crates/sentinellm-core/` |
| Proxy server (Starlette + uvicorn) | `src/sentinellm/proxy/` | `rust/crates/sentinellm-proxy/` (Axum) |
| GUI API backend (FastAPI + uvicorn) | `GUI_backend/main.py` + `eval_router.py` | `rust/crates/sentinellm-api/` (Axum) |
| Benchmark harness + metrics | `bench/` | `rust/crates/sentinellm-bench/` |
| Deploy script | launches uvicorn | installs Rust, builds release, launches binary |

## What did NOT change

| Component | Reason |
|---|---|
| `src/sentinellm/training/` | PyTorch / DeepSpeed / LoRA — no Rust equivalent for GPU training |
| `GUI_frontend/` | Already Next.js, not Python |
| `checkpoints/`, `configs/`, `data/` | Static assets |

---

## API surface — identical to the Python version

All endpoints keep the same paths, request shapes, and response shapes.

### `sentinellm-api` (port 8000, replaces `GUI_backend/main.py`)

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness probe → `{"status":"ok"}` |
| POST | `/analyze` | Run pipeline on `{"content":"...","session_id":"..."}` |
| GET | `/demo-scenarios` | Static list of demo prompts |
| GET | `/eval/suites` | List available benchmark suite names |
| GET | `/eval/variants` | List model variants (`["base"]`) |
| POST | `/eval/start` | Start SSE evaluation stream |
| GET | `/eval/download/{run_id}` | Download results CSV |

### `sentinellm-proxy` (port configurable, replaces Starlette proxy)

Intercepts every POST, extracts `messages[-1].content`, runs the analysis
pipeline, then applies the policy action (BLOCK → 403, THROTTLE → 2 s delay,
WARN → response header, ALLOW → passthrough). SSE streaming is preserved.

---

## First deploy on a fresh GPU server

```bash
git clone https://github.com/Kantosaurus/SentinelLM.git SentinelLM
cd SentinelLM
git checkout rust-rewrite
./scripts/deploy.sh
```

The script does the following in order:

1. **apt packages** — installs `build-essential`, `pkg-config`, `libssl-dev`
   (needed by reqwest TLS), and the rest of the standard set
2. **Node.js 20** — via NodeSource if not present
3. **Rust stable** — via `rustup` (idempotent; skipped if `cargo` already exists)
4. **`cargo build --release`** — compiles the whole workspace; expect **5–15 min**
   on first run, < 1 min on subsequent runs (incremental)
5. **Python venv + deps** — still installed for the training workflow
6. **Next.js frontend build**
7. **LoRA adapter reconstruction** (if split parts are present in `checkpoints/`)
8. **tmux session** — three windows:
   - `vllm` (window 0): `vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --lora-modules sentinellm=<checkpoint> --port 8001`
   - `backend` (window 1): `sentinellm-api --host 127.0.0.1 --port 8000` (with `SENTINELLM_VLLM_URL=http://127.0.0.1:8001/v1`)
   - `frontend` (window 2): `npm run start -- --hostname 127.0.0.1 --port 3000`

---

## Expected errors during first `cargo build` and how to fix them

Rust's compiler gives exact error locations. Run this to see them clearly:

```bash
cd rust
cargo check 2>&1 | grep "^error" | head -30
```

Below are the errors most likely to appear and their one-line fixes.

### 1. `cannot find type X in this scope` / `unresolved import`

**Cause:** A crate uses a type from another crate but the dependency is missing
from its `Cargo.toml`.

**Fix:** Add the missing crate to the relevant `Cargo.toml`. All workspace
crates are already in `rust/Cargo.toml [workspace.dependencies]`; just add a
line like:

```toml
missing-crate = { workspace = true }
```

### 2. `the trait Send is not implemented for ...`

**Cause:** A type stored inside `Arc<...>` doesn't implement `Send`.  
**Fix:** Add `+ Send + Sync` to the relevant trait definition (e.g.
`pub trait MyTrait: Send + Sync { ... }`). The `SymbolicRule` and `BaseAnalyzer`
traits already have this — if you see it for a new type, follow the same pattern.

### 3. `method not found in ...` on `axum::body::to_bytes`

**Cause:** axum 0.7.x renamed or moved `to_bytes` between patch versions.  
**Fix:** Replace with the `http_body_util` collector pattern:

```rust
use http_body_util::BodyExt;
let bytes = body.collect().await?.to_bytes();
```

Add `http-body-util = "0.1"` to the crate's `Cargo.toml`.

### 4. `use of moved value: req` in middleware

**Cause:** The borrow checker can't prove `req` is moved exactly once across all
match arms.  
**Fix:** Introduce a flag variable instead of moving inside a `match`:

```rust
let block = matches!(action, PolicyActionType::Block);
if block {
    return (StatusCode::FORBIDDEN, Json(body)).into_response();
}
let mut response = next.run(req).await;
```

### 5. `urlencoding` / `hex` not found in `sentinellm-analysis`

Already fixed in this branch (added to `sentinellm-analysis/Cargo.toml`).
If you see it again after rebasing onto another branch, re-add:

```toml
hex         = { workspace = true }
urlencoding = "2"
```

### 6. `unused import` / `dead_code` warnings (not errors)

Rust emits these as warnings, not errors, so the build will still succeed.
They're safe to ignore initially. Clean them up with `cargo fix --allow-dirty`
or by removing the flagged imports manually.

### 7. OpenSSL linker error (`cannot find -lssl`)

**Cause:** `libssl-dev` wasn't installed before Rust tried to build reqwest.  
**Fix:**

```bash
sudo apt-get install -y pkg-config libssl-dev
cargo build --release
```

`deploy.sh` installs these packages, but if you ran `cargo build` manually
before running the script, this can happen.

---

## Runtime behaviour differences from the Python version

| Python | Rust |
|---|---|
| Cold start: ~60–90 s (model load into VRAM) | Cold start: < 1 s (binary starts instantly; models load lazily if configured) |
| HuggingFace dataset evaluation requires Python venv | Dataset eval requires pre-downloaded JSONL files in `SENTINELLM_DATASET_DIR` |
| `SENTINELLM_MODEL_NAME` loads a local Qwen model | Set `SENTINELLM_VLLM_URL=http://127.0.0.1:8001/v1` and `SENTINELLM_VLLM_MODEL=sentinellm` to point the Rust binary at the vLLM server |
| uvicorn GIL prevents true parallel request handling | Axum runs on Tokio thread pool — no GIL, fully concurrent |

### Dataset evaluation on the Rust backend

The `/eval/start` endpoint supports suite-based evaluation (jailbreak, etc.)
out of the box. To enable PromptShield / Neuralchemy dataset evaluation, export:

```bash
export SENTINELLM_DATASET_DIR=/path/to/datasets
```

The directory must contain `promptshield.jsonl` and `neuralchemy.jsonl`, each
with one JSON object per line in this format:

```json
{"label": 0, "content": "...", "category": ""}
{"label": 1, "content": "...", "category": "T2.1"}
```

`label=0` → benign, `label=1` → malicious. Convert from HuggingFace with:

```bash
source .venv/bin/activate
python - <<'EOF'
from sentinellm.training.data_loader import load_promptshield, load_neuralchemy
import json, pathlib

out = pathlib.Path("/path/to/datasets")
out.mkdir(exist_ok=True)

for name, ds in [("promptshield", load_promptshield("test")),
                 ("neuralchemy",  load_neuralchemy("test", config="full"))]:
    with open(out / f"{name}.jsonl", "w") as f:
        for row in ds:
            f.write(json.dumps({"label": int(row["label"]),
                                "content": row["content"],
                                "category": row.get("category","")}) + "\n")
print("done")
EOF
```

---

## Useful commands after SSHing in

```bash
# Attach to the running tmux session
tmux attach -t sentinellm

# Windows: Ctrl-B then 0 (vllm) / 1 (backend) / 2 (frontend)
# Detach: Ctrl-B then D

# Rebuild after a code change
cd ~/SentinelLM/rust && cargo build --release

# Run a quick cargo check without building all deps
cargo check 2>&1 | grep "^error" | head -20

# Tail vLLM logs
tmux pipe-pane -t sentinellm:vllm -o 'cat >> /tmp/vllm.log'
tail -f /tmp/vllm.log

# Tail backend logs
tmux pipe-pane -t sentinellm:backend -o 'cat >> /tmp/backend.log'
tail -f /tmp/backend.log

# Restart just the backend (window 1)
tmux send-keys -t sentinellm:backend C-c ""
tmux send-keys -t sentinellm:backend \
  "cd $HOME/SentinelLM && SENTINELLM_VLLM_URL=http://127.0.0.1:8001/v1 SENTINELLM_VLLM_MODEL=sentinellm rust/target/release/sentinellm-api --host 127.0.0.1 --port 8000" Enter

# Run the jailbreak benchmark suite
cargo run --release --bin sentinellm-bench 2>/dev/null || \
  echo "no standalone bench binary yet — run via the /eval/start endpoint"
```

---

## vLLM troubleshooting

### vLLM fails to start — `--lora-modules` error

Newer versions of vLLM changed the argument format. If you see a parse error on
`--lora-modules`, edit `scripts/deploy.sh` and change:

```bash
--lora-modules $VLLM_LORA_NAME='$CHECKPOINT_DIR' \
```

to the JSON form:

```bash
--lora-modules '{"name":"sentinellm","path":"'$CHECKPOINT_DIR'"}' \
```

### vLLM starts but the backend logs "no content" from SFT layer

Check that the model name matches exactly. The Rust binary is started with
`SENTINELLM_VLLM_MODEL=sentinellm` which must match the name passed to
`--lora-modules` in the vLLM command (`sentinellm=...`).

### vLLM not ready after 120s wait

The deploy script polls for 120 s then continues regardless. Check window 0:

```bash
tmux attach -t sentinellm  # then Ctrl-B 0
```

Common cause: GPU OOM. Qwen2.5-7B needs ~16 GB VRAM. Check with:

```bash
nvidia-smi
```

### Running without the fine-tuned model (lexical-only mode)

If you want to start without vLLM (e.g. for a quick smoke test), start the
backend without the env vars:

```bash
rust/target/release/sentinellm-api --host 127.0.0.1 --port 8000
```

It will log `SENTINELLM_VLLM_URL not set — running in lexical-only mode` and
still handle requests using just the lexical + symbolic layers.

---

## Branch structure

```
main          ← original Python code (untouched)
rust-rewrite  ← this branch; all Rust code lives in rust/
```

To merge into `main` once the build is verified:

```bash
git checkout main
git merge rust-rewrite --no-ff -m "merge: Rust runtime rewrite"
```
