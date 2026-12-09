"""Fetch a public CHART directory snapshot; no credentials or video downloads."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess

SOURCE = "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do"
OUTPUT = Path(__file__).parent / "public/data/chart-cameras.json"


def normalize(payload):
    cameras, seen = [], set()
    for row in payload["data"]:
        camera_id = row["id"]
        if not re.fullmatch(r"[a-fA-F0-9]+", camera_id) or camera_id in seen:
            raise ValueError("Invalid or duplicate CHART camera ID")
        latitude, longitude = float(row["lat"]), float(row["lon"])
        if not (math.isfinite(latitude) and math.isfinite(longitude)
                and 37 < latitude < 41 and -81 < longitude < -74):
            raise ValueError(f"Unexpected Maryland coordinates for {camera_id}")
        prefix = {"IS": "I"}.get(row.get("routePrefix"), row.get("routePrefix", ""))
        number = row.get("routeNumber")
        route = f"{prefix}-{number}{row.get('routeSuffix', '')}" if prefix and number else "Other roads"
        cameras.append({
            "id": camera_id,
            "name": row.get("description") or row["name"],
            "route": route,
            "regions": row.get("cameraCategories", []),
            "latitude": latitude, "longitude": longitude,
            "directoryStatus": row.get("opStatus", "UNKNOWN"),
            "sourceUpdatedAt": row.get("lastCachedDataUpdateTime"),
            "url": f"https://chart.maryland.gov/Video/GetVideo/{camera_id}",
        })
        seen.add(camera_id)
    if not cameras:
        raise ValueError("Refusing to replace the catalog with an empty directory")
    return {
        "source": SOURCE,
        "fetchedAt": datetime.now(timezone.utc).isoformat(),
        "cameras": sorted(cameras, key=lambda camera: (camera["route"], camera["name"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Normalize a previously downloaded CHART JSON file")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = args.input.read_bytes() if args.input else subprocess.check_output(
        ["curl", "--fail", "--silent", "--show-error", "--max-time", "45", SOURCE], timeout=50
    )
    catalog = normalize(json.loads(raw))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(catalog, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    print(f"Wrote {len(catalog['cameras'])} cameras to {args.output}")


if __name__ == "__main__":
    main()
