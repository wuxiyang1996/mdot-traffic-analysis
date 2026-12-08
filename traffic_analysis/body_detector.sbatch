#!/usr/bin/env bash
#SBATCH --job-name=mdot-body-detector
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=.runtime/body-detector-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export YOLO_CONFIG_DIR="$SLURM_SUBMIT_DIR/.runtime/detector-settings"
export YOLO_AUTOINSTALL=false
exec .venv-detector/bin/python -m traffic_analysis.traffic_review.body_detector \
  --device 0 --output traffic_analysis/traffic_review_runs/recovery_body_detector_v1
