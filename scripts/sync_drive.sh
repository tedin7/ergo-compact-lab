#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="/tmp/ergo-compact-lab"
DST_REMOTE="gdrive:Progetti/ergo-compact-lab"

if ! command -v rclone >/dev/null 2>&1; then
    echo "WARNING: rclone is not installed; skipping sync to ${DST_REMOTE}." >&2
    exit 0
fi

if ! rclone listremotes 2>/dev/null | grep -q '^gdrive:$'; then
    echo "WARNING: rclone remote 'gdrive:' is not configured; skipping sync to ${DST_REMOTE}." >&2
    exit 0
fi

rclone copy "${SRC_DIR}" "${DST_REMOTE}" \
    --exclude "*.gguf" \
    --exclude "*.safetensors" \
    --exclude "*.bin" \
    --exclude "*.o" \
    --exclude "*.so" \
    --exclude "*.pt" \
    --exclude "*.pth" \
    --exclude "*.npy" \
    --exclude "*.npz" \
    --exclude ".git/**" \
    --exclude "__pycache__/**" \
    --exclude ".hf_cache/**" \
    --include "*.py" \
    --include "*.sh" \
    --include "*.c" \
    --include "*.h" \
    --include "*.cpp" \
    --include "*.hpp" \
    --include "*.json" \
    --include "*.jsonl" \
    --include "*.log" \
    --include "*.md" \
    --include "*.txt" \
    --include "*.yaml" \
    --include "*.yml" \
    --include "*.toml" \
    --include ".gitignore" \
    --include "Makefile" \
    --include "CMakeLists.txt" \
    --include "*.patch" \
    --include "*.diff" \
    --exclude "*"

echo "Synced ${SRC_DIR} -> ${DST_REMOTE}"
