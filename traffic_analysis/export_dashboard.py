"""Build the dashboard data export from the audited pilot results."""

import json
from statistics import median

from measure import CAMERA, ROOT, read_rows
from speed import to_mph


def number_fields(row, ints, decimals):
    out = {k: row[k] for k in row if k not in ints and k not in decimals}
    out.update({k: int(row[k]) for k in ints})
    out.update({k: float(row[k]) for k in decimals})
    return out


def main():
    result = ROOT / "results"
    source = ROOT.parent / "MDOT_CHART"
    manifest = read_rows(source / "video_index.csv")
    pilots = [r for r in manifest if r["camera_id"] == CAMERA]
    camera = pilots[0]
    cal = json.loads(
        (ROOT / "camera_403028" / "calibration.json").read_text(encoding="utf-8-sig")
    )
    crossings = read_rows(result / "crossings.csv")
    speed_rows = read_rows(result / "speeds.csv")
    speeds = {r["track_id"]: r for r in speed_rows}
    if len(speeds) != len(crossings):
        raise ValueError("Speed records and crossing IDs must match one-to-one.")
    events = []
    for e in crossings:
        s = speeds[e["track_id"]]
        if (s["clip_id"], s["lane"]) != (e["clip_id"], e["lane"]):
            raise ValueError("Stale speed records.")
        events.append(
            dict(
                clip_id=e["clip_id"],
                session=e["session"],
                track_id=int(e["track_id"]),
                t_s=float(e["clip_t_s"]),
                x_px=float(e["gate_x"]),
                lane=e["lane"],
                vehicle_class=e["vehicle_class"],
                evidence=e["evidence"],
                provisional_mph=float(s["provisional_mph"])
                if s["provisional_mph"]
                else None,
                provisional_kmh=float(s["provisional_kmh"])
                if s["provisional_kmh"]
                else None,
                speed_status=s["eligibility_reason"],
            )
        )
    ints = ["vehicles", "car", "truck", "bus", "motorcycle", "uncertain"]
    clocks = ["seconds", "flow_veh_h_lane"]
    lanes = [
        number_fields(r, ints, clocks) for r in read_rows(result / "lane_summary.csv")
    ]
    parts = [
        number_fields(r, ints, clocks)
        for r in read_rows(result / "clip_lane_counts.csv")
    ]
    for r in lanes:
        estimates = [
            e["provisional_kmh"]
            for e in events
            if e["lane"] == r["lane"] and e["provisional_kmh"] is not None
        ]
        lane_median = round(median(estimates), 2) if estimates else None
        r.update(
            speed_n=len(estimates),
            median_provisional_mph=to_mph(lane_median),
            median_provisional_kmh=lane_median,
        )
    validation = {}
    for k in ("001", "018"):
        file = ROOT / "validation" / f"metrics_{k}.json"
        validation[k] = json.loads(file.read_text(encoding="utf-8-sig"))
    acquisition = [
        dict(
            clip_id=r["clip_id"],
            relative_file=r["relative_file"],
            first_segment_received_et=r["received_et"],
            seconds=float(r["duration_s"]),
        )
        for r in pilots
    ]
    payload = dict(
        schema_version=1,
        speed_unit="mph",
        camera=dict(
            id=CAMERA,
            name="403028",
            location=camera["location"],
            official_url=camera["official_url"],
            latitude=float(camera["latitude"]),
            longitude=float(camera["longitude"]),
            native_size_px=[640, 480],
            gate_direction="near carriageway, toward camera; image y increases",
            gate_y_px=300,
            lane_order="L1 auxiliary, L2-L5 mainline, L5 median-side",
        ),
        collection=dict(
            video_count=len(manifest),
            camera_count=len({r["camera_id"] for r in manifest}),
            video_bytes=sum(int(r["bytes"]) for r in manifest),
            camera_minutes=round(sum(float(r["duration_s"]) for r in manifest) / 60, 3),
        ),
        pilot=dict(
            clip_count=len(pilots),
            observed_seconds=round(sum(float(r["duration_s"]) for r in pilots), 3),
            crossing_count=len(events),
            speed_status=cal["status"],
            applicable_speed_lanes=cal["applicable_lanes"],
        ),
        clips=acquisition,
        per_lane=lanes,
        per_clip_lane=parts,
        events=events,
        validation=validation,
    )
    if sum(r["vehicles"] for r in lanes) != len(events) or sum(
        r["vehicles"] for r in parts
    ) != len(events):
        raise ValueError("Aggregate totals disagree with event table.")
    for r in lanes + parts:
        if sum(r[k] for k in ints if k != "vehicles") != r["vehicles"]:
            raise ValueError("Class totals disagree.")
    output = result / "dashboard.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp.replace(output)
    print(output, len(events), "events")


if __name__ == "__main__":
    main()
