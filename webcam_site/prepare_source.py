"""Assemble a credential-free Cerra source patch from canonical repository files."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .refresh_catalog import pilot_rows
else:
    from refresh_catalog import pilot_rows

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
RUNTIME_FILES = ('app.py', 'backend.py', 'camera_snapshots.py', 'Dockerfile', '.dockerignore', 'requirements.txt', 'cerra.json')
PIPELINE_FILES = ('chart_stream.py', 'measure.py', 'multicam/__init__.py',
                  'multicam/common.py', 'multicam/engine.py', 'multicam/remote.py',
                  'multicam/remote_worker.py', 'multicam/live_source.py', 'multicam/live_worker.py',
                  'multicam/cameras.json')


def source_files():
    files = {name: SITE / name for name in RUNTIME_FILES}
    catalog = SITE / 'public/data/chart-cameras.json'
    if not catalog.is_file() or catalog.is_symlink():
        raise ValueError('Build the pilot catalog with python webcam_site/refresh_catalog.py before publishing')
    for name in PIPELINE_FILES:
        files['traffic_analysis/' + name] = REPO / 'traffic_analysis' / name
    for path in (SITE / 'public').rglob('*'):
        if path.is_file() and not path.is_symlink():
            files[path.relative_to(SITE).as_posix()] = path
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--message', default='Deploy CPU traffic orchestration and external model clients')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())['data']
    remote = {file['path']: file['sha256'] for file in manifest['files']}
    changes = []
    for name, path in source_files().items():
        data = path.read_bytes()
        if name == 'public/data/chart-cameras.json':
            rows = json.loads(data)['cameras']
            if pilot_rows(rows) != rows:
                raise ValueError('Pilot catalog differs from enabled cameras. Run python webcam_site/refresh_catalog.py')
        if hashlib.sha256(data).hexdigest() == remote.get(name):
            continue
        try:
            text = data.decode('utf-8')
        except UnicodeError:
            raise ValueError(f'Binary asset differs from remote; review separately: {name}') from None
        changes.append({'path': name, 'encoding': 'utf8', 'content': text})
    patch = {'baseRevision': manifest['revision'], 'message': args.message, 'changes': changes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(patch))
    print(json.dumps({'baseRevision': manifest['revision'], 'files': [f['path'] for f in changes],
                      'patch_bytes': args.output.stat().st_size}, indent=2))


if __name__ == '__main__':
    main()
