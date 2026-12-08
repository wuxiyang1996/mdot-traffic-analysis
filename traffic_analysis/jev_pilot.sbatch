#!/usr/bin/env bash
#SBATCH --job-name=mdot-jev-pilot
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=.runtime/jev/slurm-%j.log
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR}
cd "$ROOT"
export OMP_NUM_THREADS=2
mkdir -p .runtime/jev
# Only one pilot may write the canonical results, even if fallback allocations race.
exec 9>.runtime/jev/pilot.lock
flock -n 9 || exit 0
if [[ -f traffic_analysis/qwen_pilot/qwen_results.summary.json && -f traffic_analysis/qwen_pilot/jev_results.summary.json ]]; then
  exit 0
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Allow the separate download/setup to finish without starting a partial model.
for ((i=0; i<180; i++)); do
  if [[ -f .models/JEV-27B-VL/download_complete.json && -x .venv-jev/bin/python && -f traffic_analysis/run_qwen_pilot.py ]]; then break; fi
  sleep 10
done
test -f .models/JEV-27B-VL/download_complete.json
bash traffic_analysis/serve_jev.sh > ".runtime/jev/server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT
for ((i=0; i<180; i++)); do
  if curl --silent --fail http://127.0.0.1:8027/health >/dev/null; then break; fi
  kill -0 "$SERVER_PID" || { tail -80 ".runtime/jev/server-${SLURM_JOB_ID}.log"; exit 1; }
  sleep 5
done
curl --silent --fail http://127.0.0.1:8027/v1/models > .runtime/jev/models.json
.venv-client/bin/python traffic_analysis/run_qwen_pilot.py --backend qwen
.venv-client/bin/python traffic_analysis/run_qwen_pilot.py --backend jev
