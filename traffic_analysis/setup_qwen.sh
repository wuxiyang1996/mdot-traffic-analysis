#!/usr/bin/env bash
# With SERVER_SITE_PACKAGES, reuse an existing pinned runtime read-only via .pth.
# Without it, install a standalone serving environment from PyPI.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python3.10}
"$PYTHON" -m venv "$ROOT/.venv-client"
"$ROOT/.venv-client/bin/python" -m pip install -r "$ROOT/traffic_analysis/requirements-qwen-client.txt"
"$PYTHON" -m venv "$ROOT/.venv-jev"
if [[ -n ${SERVER_SITE_PACKAGES:-} ]]; then
  SITE=$("$ROOT/.venv-jev/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$SERVER_SITE_PACKAGES" > "$SITE/jev_shared_runtime.pth"
else
  "$ROOT/.venv-jev/bin/python" -m pip install 'vllm==0.25.1' 'transformers==5.14.1'
fi
"$ROOT/.venv-jev/bin/python" "$ROOT/traffic_analysis/jev_vllm_plugin.py"
"$ROOT/.venv-jev/bin/python" -c 'import importlib.metadata as m; print({x:m.version(x) for x in ("torch","vllm","transformers")})'
