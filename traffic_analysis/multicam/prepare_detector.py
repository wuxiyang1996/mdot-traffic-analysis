"""Fetch the tested public YOLO11s checkpoint and verify its exact checksum."""
import hashlib
from pathlib import Path
import subprocess

URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt'
SHA256='85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'


def main():
    target=Path(__file__).resolve().parents[2]/'.models/yolo11s.pt'
    target.parent.mkdir(parents=True,exist_ok=True)
    candidate=target
    if not target.exists():
        candidate=target.with_suffix('.pt.part')
        subprocess.run(['curl','--fail','--location','--retry','2','--connect-timeout','10',
                        '--max-time','120','--output',str(candidate),URL],check=True)
    if hashlib.sha256(candidate.read_bytes()).hexdigest()!=SHA256:
        raise ValueError(f'Unexpected detector checksum: {candidate}; existing files were not overwritten')
    if candidate!=target:candidate.replace(target)
    print(f'YOLO11s verified: {target}')


if __name__=='__main__':main()
