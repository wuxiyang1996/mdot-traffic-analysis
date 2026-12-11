"""Build the active pilot camera directory from CHART locations."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess

SOURCE = "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do"
OUTPUT = Path(__file__).parent / "public/data/chart-cameras.json"
PILOT_CONFIG = Path(__file__).resolve().parent.parent / "traffic_analysis/multicam/cameras.json"


def pilot_rows(rows):
    """Join CHART rows to enabled pilot cameras in configuration order."""
    config = json.loads(PILOT_CONFIG.read_text())["cameras"]
    active = [camera for camera in config if camera.get("live_enabled", True)]
    kinds = {camera["id"]: camera["kind"] for camera in active}
    if len(kinds) != len(active):
        raise ValueError("Duplicate enabled ID in the pilot configuration")
    matches = {}
    for row in rows:
        camera_id = row["id"]
        if camera_id in kinds:
            if camera_id in matches:
                raise ValueError(f"Duplicate active camera ID in the CHART directory: {camera_id}")
            matches[camera_id] = {**row, "kind": kinds[camera_id]}
    missing = kinds.keys() - matches.keys()
    if missing:
        raise ValueError(f"Enabled camera IDs missing from CHART: {', '.join(sorted(missing))}")
    return [matches[camera_id] for camera_id in kinds]


def normalize(payload):
    cameras = []
    for row in pilot_rows(payload["data"]):
        camera_id = row["id"]
        if not re.fullmatch(r"[a-fA-F0-9]+", camera_id):
            raise ValueError("Invalid CHART camera ID")
        latitude, longitude = float(row["lat"]), float(row["lon"])
        if not (math.isfinite(latitude) and math.isfinite(longitude)
                and 37 < latitude < 41 and -81 < longitude < -74):
            raise ValueError(f"Unexpected Maryland coordinates for {camera_id}")
        prefix = {"IS": "I"}.get(row.get("routePrefix"), row.get("routePrefix", ""))
        number = row.get("routeNumber")
        route = f"{prefix}-{number}{row.get('routeSuffix', '')}" if prefix and number else "Other roads"
        cameras.append({
            "id": camera_id,
            "kind": row["kind"],
            "name": row.get("description") or row["name"],
            "route": route,
            "regions": row.get("cameraCategories", []),
            "latitude": latitude, "longitude": longitude,
            "directoryStatus": row.get("opStatus", "UNKNOWN"),
            "sourceUpdatedAt": row.get("lastCachedDataUpdateTime"),
            "url": f"https://chart.maryland.gov/Video/GetVideo/{camera_id}",
        })
    return {
        "source": SOURCE,
        "fetchedAt": datetime.now(timezone.utc).isoformat(),
        "cameras": cameras,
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
