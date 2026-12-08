#!/usr/bin/env bash
#SBATCH --job-name=mdot-live-holdout
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=.runtime/live-holdout-detector-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export YOLO_CONFIG_DIR="$SLURM_SUBMIT_DIR/.runtime/detector-settings"
export YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
exec .venv-detector/bin/python traffic_analysis/infer.py \
  --manifest "${MDOT_CAPTURE_DIR:-traffic_analysis/traffic_review_data/live_holdout_v3}/video_index.csv" \
  --output "${MDOT_CAPTURE_DIR:-traffic_analysis/traffic_review_data/live_holdout_v3}/baseline" \
  --weights .models/yolo11s.pt --device 0
