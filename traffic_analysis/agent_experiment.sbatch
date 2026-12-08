#!/usr/bin/env bash
#SBATCH --job-name=mdot-agent-eval
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=.runtime/jev/agent-eval-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export TP=4 ENABLE_LORA=0 MAX_NUM_SEQS=1 MAX_MODEL_LEN=4096
export MAX_BATCHED_TOKENS=1024 GPU_MEMORY_UTILIZATION=0.95 CPU_OFFLOAD_GB=0
MANIFEST=${MANIFEST:-traffic_analysis/agentic_data/development_8_inputs.json}
LABELS=${LABELS:-traffic_analysis/agentic_data/development_labels.json}
RUN_ROOT=${RUN_ROOT:-traffic_analysis/agentic_runs/job_$SLURM_JOB_ID}
mkdir -p "$RUN_ROOT"
bash traffic_analysis/serve_jev.sh > "$RUN_ROOT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
.venv-client/bin/python - <<'PY'
import time, urllib.request
for attempt in range(120):
    try:
        urllib.request.urlopen('http://127.0.0.1:8027/health', timeout=3).read()
        break
    except OSError:
        time.sleep(5)
else:
    raise SystemExit('Server did not become healthy within 10 minutes')
PY
for mode in ${MODES:-baseline fixed_frames video_tools}; do
  .venv-client/bin/python -m traffic_analysis.agentic_review.run \
    --manifest "$MANIFEST" --output "$RUN_ROOT/$mode" --mode "$mode" --max-tools "${MAX_TOOLS:-3}"
  .venv-client/bin/python -m traffic_analysis.agentic_review.evaluate \
    --run "$RUN_ROOT/$mode" --labels "$LABELS"
done
