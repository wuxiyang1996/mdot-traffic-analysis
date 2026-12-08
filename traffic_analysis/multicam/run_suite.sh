#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$PROJECT"
if [[ $# != 1 ]]; then
  echo 'Usage: bash traffic_analysis/multicam/run_suite.sh NEW_OUTPUT_DIRECTORY' >&2
  exit 2
fi
RUN_DIR=$1
if [[ -e "$RUN_DIR" ]]; then echo "Output already exists: $RUN_DIR" >&2; exit 2; fi
mkdir -p "$RUN_DIR" .runtime
.venv-gemma/bin/python - "$RUN_DIR/cameras.json" <<'PY'
import json,sys
from pathlib import Path
config=json.loads(Path('traffic_analysis/multicam/cameras.json').read_text())
config['cameras']=[c for c in config['cameras'] if c.get('live_enabled',True)]
Path(sys.argv[1]).write_text(json.dumps(config,indent=2)+'\n')
PY
.venv-gemma/bin/python -u -m traffic_analysis.multicam.capture --config "$RUN_DIR/cameras.json" --seconds 60 --output "$RUN_DIR/capture"
BF_JOB=$(sbatch --parsable traffic_analysis/multicam/benchmark.sbatch \
  --config "$RUN_DIR/cameras.json" --capture "$RUN_DIR/capture" --output "$RUN_DIR/bf16_pts" --precision bf16 --repeats 2 --end-to-end)
OPT_JOB=$(sbatch --parsable --dependency="afterok:$BF_JOB" traffic_analysis/multicam/benchmark.sbatch \
  --config "$RUN_DIR/cameras.json" --capture "$RUN_DIR/capture" --output "$RUN_DIR/bf16_prefetch" --precision bf16 \
  --events "$RUN_DIR/bf16_pts/detector_batch16_repeat1/events.json" \
  --gemma-batches 8 --pipeline-batch 8 --prefetch --repeats 2 --end-to-end)
LIVE_JOB=$(sbatch --parsable --dependency="afterok:$OPT_JOB" traffic_analysis/multicam/live_stream.sbatch \
  --config "$RUN_DIR/cameras.json" --seconds 60 --prefetch --output "$RUN_DIR/live_bf16_280")
REPORT_JOB=$(sbatch --parsable --dependency="afterok:$LIVE_JOB" traffic_analysis/multicam/report.sbatch \
  --root "$RUN_DIR" --selected-replay bf16_prefetch)
echo "BF16=$BF_JOB OPTIMIZED_BF16=$OPT_JOB LIVE_BF16=$LIVE_JOB REPORT=$REPORT_JOB"
