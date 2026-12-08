#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "$0")/../.." && pwd)
if [[ ! -x "$PROJECT/.venv-gemma/bin/python" ]]; then
  bash "$PROJECT/traffic_analysis/setup_gemma.sh"
fi
GEMMA_SITE=$("$PROJECT/.venv-gemma/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
if [[ -x "$PROJECT/.venv-detector/bin/python" ]]; then
  DETECTOR_SITE=$("$PROJECT/.venv-detector/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$DETECTOR_SITE" > "$GEMMA_SITE/multicam_detector.pth"
else
  "$PROJECT/.venv-gemma/bin/python" -m pip install -r "$PROJECT/traffic_analysis/multicam/requirements.txt"
  # The generic Ultralytics dependency names headful OpenCV. Keep the
  # explicitly installed headless cv2 implementation on GPU servers.
  "$PROJECT/.venv-gemma/bin/python" -m pip install --no-deps 'ultralytics==8.3.200' 'ultralytics-thop==2.0.18'
fi
"$PROJECT/.venv-gemma/bin/python" -m pip install 'lap==0.5.12' 'bitsandbytes==0.49.2' 'nvidia-ml-py==13.610.43'
mkdir -p "$PROJECT/.runtime" "$PROJECT/.models"
"$PROJECT/.venv-gemma/bin/python" "$PROJECT/traffic_analysis/multicam/prepare_detector.py"
