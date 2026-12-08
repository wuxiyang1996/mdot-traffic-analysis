"""Fetch a pinned multimodal backbone, decision adapter, and upstream server."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = 'autotrust/AutoTrust-Decider-Pro-Vision-27B'
REVISION = '9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a'
ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    directory = snapshot_download(MODEL_ID, revision=REVISION,
        local_dir=ROOT / '.models/JEV-27B-VL', max_workers=4,
        allow_patterns=['*.json', '*.jinja', '*.txt', '*.safetensors', 'adapter_vllm/*',
                        'serve.sh', 'serve_decide.py', 'LICENSE', 'README.md'])
    (Path(directory) / 'download_complete.json').write_text(json.dumps({
        'model_id': MODEL_ID, 'revision': REVISION}, indent=2) + '\n')
    print(directory)
