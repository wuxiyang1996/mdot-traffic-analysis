#!/usr/bin/env bash
#SBATCH --job-name=mdot-traffic-review
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=.runtime/jev/traffic-serve-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export TP=4 ENABLE_LORA=1 MAX_NUM_SEQS=1 MAX_MODEL_LEN=4096
# Full-window prefill is the working recovery configuration after two visual
# timeouts with 1024-token chunks. Keep headroom for the larger prefill.
export MAX_BATCHED_TOKENS=4096 GPU_MEMORY_UTILIZATION=0.95
export CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-4}
echo "Traffic review server node: $(hostname); Slurm job: $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec bash traffic_analysis/serve_jev.sh
