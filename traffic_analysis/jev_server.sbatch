#!/usr/bin/env bash
#SBATCH --job-name=mdot-jev-server
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=.runtime/jev/serve-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test -f .models/JEV-27B-VL/download_complete.json
echo "Serving node: $(hostname); port: ${PORT:-8027}; Slurm job: $SLURM_JOB_ID"
exec bash traffic_analysis/serve_jev.sh
