#!/usr/bin/env bash
# Start the demo on 127.0.0.1 only. Usage: [PORT=8501] [CUDA_VISIBLE_DEVICES=0] demo/run_demo.sh
set -e
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec conda run --no-capture-output -n eva_demo python -m streamlit run demo/app.py \
  --server.address 127.0.0.1 --server.port "${PORT:-8501}" --server.headless true \
  --browser.gatherUsageStats false --theme.base light --client.toolbarMode minimal
