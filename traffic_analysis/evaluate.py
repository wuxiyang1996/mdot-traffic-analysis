"""One-to-one crossing validation against an independent manual ledger."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from measure import ROOT, read_rows, write_rows

TIME_TOL = 0.50
X_TOL = 35.0


def evaluate(manual_file, predicted, target):
    manual = read_rows(manual_file)
    ids = {r["clip_id"] for r in manual}
    if len(ids) != 1:
        raise ValueError("One complete manually reviewed clip is required per ledger")
    clip = next(iter(ids))
    truth = [r for r in manual if str(r["strict_gate"]) == "1"]
    pred = [r for r in predicted if r["clip_id"] == clip]
    cost = np.full((len(truth), len(pred)), 1e5)
    for i, m in enumerate(truth):
        for j, p in enumerate(pred):
            dt = abs(float(m["t_sec"]) - float(p["clip_t_s"]))
            dx = abs(float(m["x"]) - float(p["gate_x"]))
            if dt <= TIME_TOL and dx <= X_TOL:
                cost[i, j] = dt / TIME_TOL + dx / X_TOL
    ia, ja = linear_sum_assignment(cost)
    pairs = {int(i): int(j) for i, j in zip(ia, ja) if cost[i, j] < 1e5}
    records = []
    for i, m in enumerate(truth):
        p = pred[pairs[i]] if i in pairs else {}
        records.append(
            dict(
                clip_id=clip,
                status="matched" if p else "missed",
                manual_id=m["event_id"],
                track_id=p.get("track_id", ""),
                manual_t_s=m["t_sec"],
                detected_t_s=p.get("clip_t_s", ""),
                manual_x=m["x"],
                detected_x=p.get("gate_x", ""),
                manual_lane=m["lane"],
                detected_lane=p.get("lane", ""),
                manual_class=m["vehicle_class"],
                detected_class=p.get("vehicle_class", ""),
                method=p.get("evidence", "track") if p else "",
            )
        )
    for j, p in enumerate(pred):
        if j not in pairs.values():
            records.append(
                dict(
                    clip_id=clip,
                    status="unmatched_detection",
                    manual_id="",
                    track_id=p["track_id"],
                    manual_t_s="",
                    detected_t_s=p["clip_t_s"],
                    manual_x="",
                    detected_x=p["gate_x"],
                    manual_lane="",
                    detected_lane=p["lane"],
                    manual_class="",
                    detected_class=p["vehicle_class"],
                    method=p.get("evidence", "track"),
                )
            )
    write_rows(target / f"matches_{clip}.csv", records, list(records[0]))
    matched = [r for r in records if r["status"] == "matched"]
    ref_classes = [r for r in matched if r["manual_class"] != "uncertain"]
    stats = dict(
        clip_id=clip,
        strict_manual=len(truth),
        detected=len(pred),
        matched=len(matched),
        missed=len(truth) - len(matched),
        unmatched_detections=len(pred) - len(matched),
        precision=len(matched) / len(pred) if pred else None,
        recall=len(matched) / len(truth) if truth else None,
        lane_correct=sum(r["manual_lane"] == r["detected_lane"] for r in matched),
        lane_denominator=len(matched),
        class_correct=sum(
            r["manual_class"] == r["detected_class"] for r in ref_classes
        ),
        class_denominator=len(ref_classes),
        boundary_candidates=len(manual) - len(truth),
        tolerance_time_s=TIME_TOL,
        tolerance_x_px=X_TOL,
        confusion={
            str(a) + " -> " + str(b): n
            for (a, b), n in Counter(
                (r["manual_class"], r["detected_class"]) for r in matched
            ).items()
        },
    )
    (target / f"metrics_{clip}.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", type=Path, required=True)
    parser.add_argument(
        "--crossings", type=Path, default=ROOT / "results" / "crossings.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "validation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args.manual, read_rows(args.crossings), args.output)
