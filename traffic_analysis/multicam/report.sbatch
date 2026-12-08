#!/usr/bin/env bash
#SBATCH --job-name=mdot-multicam-report
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=.runtime/multicam-report-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec .venv-gemma/bin/python -m traffic_analysis.multicam.report "$@"
