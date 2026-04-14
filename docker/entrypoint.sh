#!/bin/sh
set -e

CHECKPOINT_DIR="${SENTINELLM_ADAPTER_PATH:-/app/checkpoints}"
TARGET="${CHECKPOINT_DIR}/adapter_model.safetensors"

if [ ! -f "${TARGET}" ]; then
    PARTS="$(ls "${CHECKPOINT_DIR}"/sentinellm-lora-part-* 2>/dev/null | sort)"
    if [ -n "${PARTS}" ]; then
        echo "[entrypoint] Reconstructing adapter_model.safetensors from split parts..."
        cat ${PARTS} > "${TARGET}.tmp"
        mv "${TARGET}.tmp" "${TARGET}"
        echo "[entrypoint] Reconstruction complete: $(wc -c < "${TARGET}") bytes"
    else
        echo "[entrypoint] WARNING: neither ${TARGET} nor split parts found; adapter load will fail"
    fi
else
    echo "[entrypoint] ${TARGET} already present; skipping reconstruction"
fi

exec "$@"
