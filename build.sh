#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# onedir: the module runs from its unpacked package folder, so starts skip onefile's per-start extraction to a temp dir.
# huggingface_hub imports its submodules lazily, so PyInstaller misses them without --collect-all.
# Weights are not bundled; the module downloads them at first start.
.venv/bin/pyinstaller --onedir --noconfirm --name main --paths src \
  --collect-all onnxruntime --collect-all tokenizers --collect-all huggingface_hub \
  src/main.py
tar -czf dist/archive.tar.gz meta.json dist/main
