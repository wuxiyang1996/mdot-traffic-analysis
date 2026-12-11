"""Compare the two Cerra 12B models on identical vehicle crops, one request at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

from .remote import GemmaClient, ModelSettings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemma-bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New JSONL receipt path')
    parser.add_argument('crops', type=Path, nargs='+', help='Distinct, reviewed JPEG crops in pass order')
    args = parser.parse_args()
    samples = []
    sources = set()
    for path in args.crops:
        data = path.read_bytes()
        if not data.startswith(b'\xff\xd8\xff') or len(data) > 4 * 1024 * 1024:
            parser.error(f'Expected a JPEG crop up to 4 MiB: {path}')
        digest = hashlib.sha256(data).hexdigest()
        if digest in sources:
            parser.error(f'Duplicate crop contents: {path}')
        sources.add(digest)
        samples.append((path.name, digest, data))

    with ZipFile(args.gemma_bundle) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == 'access.json']
        if len(matches) != 1:
            parser.error('Expected one access.json inside the Gemma bundle')
        access = json.loads(archive.read(matches[0]))
    if access['base_url'].rstrip('/') != 'https://gemma.cerra.cloud/v1':
        parser.error('Unsupported endpoint in Gemma bundle')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as receipt:
        for model in ('gemma4-12b-bf16', 'gemma4-12b'):
            settings = ModelSettings(gemma_key=access['api_key'], gemma_model=model)
            client = GemmaClient(settings)
            for index, (name, digest, data) in enumerate(samples, 1):
                start = time.perf_counter()
                result = client.classify(data)
                row = {'index': index, 'crop': name, 'sha256': digest, 'model': model,
                       'label': result['gemma_class'], 'seconds': time.perf_counter() - start}
                print(json.dumps(row, allow_nan=False), file=receipt, flush=True)
                print(f"{model} {index}/{len(samples)} {name} {row['label']} {row['seconds']:.3f}s", flush=True)


if __name__ == '__main__':
    main()
