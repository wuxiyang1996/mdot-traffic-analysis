#!/usr/bin/env bash
# Separate environment; optionally reuse an existing compatible runtime read-only.
set -euo pipefail
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
if [[ -z ${GEMMA_PYTHON:-} ]]; then
  if [[ -x "$PROJECT/.venv-jev/bin/python" ]]; then
    GEMMA_PYTHON="$PROJECT/.venv-jev/bin/python"
  else
    GEMMA_PYTHON=$(command -v python3.10 || command -v python3)
  fi
fi
"$GEMMA_PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required; set GEMMA_PYTHON"'
"$GEMMA_PYTHON" -m venv "$PROJECT/.venv-gemma"
if [[ -n ${GEMMA_SHARED_SITE:-} ]]; then
  test -d "$GEMMA_SHARED_SITE"
  GEMMA_SITE=$("$PROJECT/.venv-gemma/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$GEMMA_SHARED_SITE" > "$GEMMA_SITE/gemma_shared_runtime.pth"
else
  "$PROJECT/.venv-gemma/bin/python" -m pip install -r "$PROJECT/traffic_analysis/requirements-gemma.txt"
fi
"$PROJECT/.venv-gemma/bin/python" -m pip install 'av==16.1.0' 'accelerate==1.12.0' 'nvidia-ml-py==13.610.43'
mkdir -p "$PROJECT/.runtime" "$PROJECT/.models"
"$PROJECT/.venv-gemma/bin/python" - <<'PY'
import importlib.metadata as m
from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration
print({p: m.version(p) for p in ('torch', 'transformers', 'av', 'accelerate')})
PY
