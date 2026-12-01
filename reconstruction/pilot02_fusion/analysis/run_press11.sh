#!/bin/bash
cd /mnt/afs_engine/linrui && . ./env.sh >/dev/null 2>&1
export HF_HOME=/mnt/afs_engine/linrui/sensor_recon/.cache/huggingface CUDA_VISIBLE_DEVICES=0
cd /mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction
/usr/bin/time -v .venv-mvtracker/bin/python scripts/run_test_session.py \
  --session-dir data/pilot02 --start 258 --end 266 \
  --target-frames 48 --max-frames 96 --width 512 --height 384 \
  --depth-backend da3 --da3-python .venv-da3/bin/python --da3-process-res 504 \
  --da3-confidence-percentile 10 --min-depth-m 0.03 --max-depth-m 2 \
  --query-grid-size 16 --device cuda --output-dir outputs/pilot02_press11
echo EXIT=$?
