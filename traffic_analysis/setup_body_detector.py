"""Install detector dependencies only inside the explicitly selected virtualenv.

Run with .venv-detector/bin/python traffic_analysis/setup_body_detector.py.
The virtualenv and its read-only shared Torch .pth must already exist. Never
resolve sys.executable: resolving its symlink can select the base interpreter.
"""
import json
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    expected = root / '.venv-detector'
    if Path(sys.prefix).absolute() != expected or sys.prefix == sys.base_prefix:
        raise SystemExit(f'Refusing installation outside {expected}')
    executable = str(expected / 'bin/python')  # Deliberately preserve symlink.
    check = subprocess.check_output(
        [executable, '-c', 'import sys; print(sys.prefix)'], text=True).strip()
    if Path(check) != expected:
        raise SystemExit('Child interpreter did not retain the virtualenv')
    # Keep the existing headless cv2 module; Ultralytics names the headful
    # distribution in its metadata but both provide the same import here.
    subprocess.run([executable, '-m', 'pip', 'install', '--no-deps',
                    'ultralytics==8.3.200', 'ultralytics-thop==2.0.18'], check=True)
    subprocess.run([executable, '-m', 'pip', 'install', 'matplotlib==3.10.7',
                    'pandas==2.3.3', 'polars==1.35.2', 'scipy==1.15.3',
                    'av==16.1.0'], check=True)
    print(json.dumps({'prefix': sys.prefix, 'executable': executable}))


if __name__ == '__main__':
    main()
