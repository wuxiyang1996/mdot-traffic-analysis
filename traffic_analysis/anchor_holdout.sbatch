#!/usr/bin/env bash
#SBATCH --job-name=mdot-anchor-holdout
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=.runtime/anchor-holdout-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export YOLO_CONFIG_DIR="$SLURM_SUBMIT_DIR/.runtime/detector-settings"
export YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .venv-detector/bin/python -m traffic_analysis.traffic_review.anchor_tool infer \
 --inputs traffic_analysis/traffic_review_data/anchor_holdout_v6/anchor_inputs/inputs.json \
 --output traffic_analysis/traffic_review_runs/anchor_holdout_segmentation_v6 --device 0
