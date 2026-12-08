#!/usr/bin/env bash
#SBATCH --job-name=mdot-five-live
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=.runtime/multicam-live-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false
exec .venv-gemma/bin/python -u -m traffic_analysis.multicam.live_stream "$@"
