"""Restore existing public site assets without adding binaries or CSVs to Git."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / "assets-manifest.json").read_text())
    for asset in manifest["files"]:
        path = (ROOT / asset["path"]).resolve()
        if not path.is_relative_to(ROOT / "public"):
            raise ValueError("Asset destination must be inside public/")
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]:
            continue
        relative = path.relative_to(ROOT / "public").as_posix()
        data = subprocess.check_output([
            "curl", "--fail", "--silent", "--show-error", "--max-time", "60",
            manifest["baseUrl"].rstrip("/") + "/" + relative,
        ], timeout=65)
        if len(data) != asset["sizeBytes"] or hashlib.sha256(data).hexdigest() != asset["sha256"]:
            raise ValueError(f"Asset no longer matches the original site: {relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"Restored {relative}")


if __name__ == "__main__":
    main()
