"""Download the official Gemma 4 12B checkpoint at a pinned revision."""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REVISIONS = {
    'google/gemma-4-12B': '1a2c7729392586f5ecddae8807ee2ef741eabb9a',
    'google/gemma-4-12B-it': '43c9d014b231474fa7212dbb48a762566c2b255d',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', choices=REVISIONS, default='google/gemma-4-12B')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    model, revision = a.model_id, REVISIONS[a.model_id]
    if a.output is None:
        a.output = Path(__file__).resolve().parents[1]/'.models'/model.split('/')[1].replace('gemma', 'Gemma', 1)
    a.output.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(model, revision=revision, files_metadata=True)
    needed = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith('.safetensors'))
    present = sum(f.stat().st_size for f in a.output.glob('*.safetensors'))
    if shutil.disk_usage(a.output).free < max(0, needed-present) + 3*1024**3:
        raise RuntimeError('Insufficient free disk for weights plus 3 GiB headroom')
    hf_hub_download(model, 'config.json', revision=revision, local_dir=a.output)
    print(f'Downloading {model}@{revision}: {needed/1e9:.2f} GB weights', flush=True)
    snapshot_download(model, revision=revision, local_dir=a.output, max_workers=3,
                      allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt', 'README.md'])
    weights = [f for f in info.siblings if f.rfilename.endswith('.safetensors')]
    for f in weights:
        local = a.output/f.rfilename
        if not local.is_file() or local.stat().st_size != f.size:
            raise RuntimeError(f'Missing or incomplete weight file: {f.rfilename}')
    receipt = dict(model=model, revision=revision, downloaded_utc=datetime.now(timezone.utc).isoformat(),
                   weight_bytes=needed, path=str(a.output.resolve()))
    (a.output/'download_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
