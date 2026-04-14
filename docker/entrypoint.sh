#!/bin/sh
set -e

CHECKPOINT_DIR="${SENTINELLM_ADAPTER_PATH:-/app/checkpoints}"
TARGET="${CHECKPOINT_DIR}/adapter_model.safetensors"

if [ ! -f "${TARGET}" ]; then
    PARTS="$(ls "${CHECKPOINT_DIR}"/sentinellm-lora-part-* 2>/dev/null | sort)"
    if [ -n "${PARTS}" ]; then
        echo "[entrypoint] Reconstructing adapter bundle from split parts..."
        BUNDLE_ZIP="${CHECKPOINT_DIR}/adapter_bundle.zip"
        cat ${PARTS} > "${BUNDLE_ZIP}.tmp"
        mv "${BUNDLE_ZIP}.tmp" "${BUNDLE_ZIP}"

        # The split parts may represent a zip bundle (common for large artifacts).
        # If so, extract it to produce adapter_model.safetensors and related files.
        if python - <<PY
import zipfile, sys
from pathlib import Path
p = Path("${BUNDLE_ZIP}")
try:
    with zipfile.ZipFile(p, "r") as z:
        z.testzip()
except Exception:
    sys.exit(1)
sys.exit(0)
PY
        then
            echo "[entrypoint] Detected zip bundle; extracting..."
            python -m zipfile -e "${BUNDLE_ZIP}" "${CHECKPOINT_DIR}"
            echo "[entrypoint] Extraction complete"
        else
            echo "[entrypoint] Bundle is not a zip; reconstructing adapter_model.safetensors directly..."
            cat ${PARTS} > "${TARGET}.tmp"
            mv "${TARGET}.tmp" "${TARGET}"
            echo "[entrypoint] Reconstruction complete: $(wc -c < "${TARGET}") bytes"
        fi
    else
        echo "[entrypoint] WARNING: neither ${TARGET} nor split parts found; adapter load will fail"
    fi
else
    echo "[entrypoint] ${TARGET} already present; skipping reconstruction"
fi

exec "$@"
