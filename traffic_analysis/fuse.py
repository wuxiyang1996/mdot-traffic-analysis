"""Fuse independent observations of the same road gate; preserve both sources."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from measure import ROOT, CAMERA, describe, session, read_rows, write_rows


def pair_events(boxes, lights, *, partial=False):
    cost = np.full((len(boxes), len(lights)), 1e6)
    for i, b in enumerate(boxes):
        for j, m in enumerate(lights):
            if b["session"] != m["session"]:
                continue
            dt = abs(float(b["session_t_s"]) - float(m["session_t_s"]))
            time_limit = 0.32 if partial else 0.55
            if dt > time_limit:
                continue
            dx = float(m["gate_x"]) - float(b["gate_x"])
            # Long trucks approach down and right. Their bbox midpoint often
            # lies behind the bumper that the headlight observation localizes.
            truck = "truck" in (b["vehicle_class"], b.get("top_class"))
            left, right = (
                (-25, 50 if truck else 25) if partial else (-35, 72 if truck else 35)
            )
            if not left <= dx <= right:
                continue
            gap = abs(dx - 15) / 65 if truck else abs(dx) / 35
            cost[i, j] = dt / time_limit + 0.7 * gap
    ib, il = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(ib, il) if cost[i, j] < 1e5}


def build(boxes, lights, clips, support=()):
    lookup = {c["clip_id"]: c for c in clips}
    offsets = {}
    clocks = defaultdict(float)
    for c in clips:
        key = session(c)
        offsets[c["clip_id"]] = clocks[key]
        clocks[key] += float(c["duration_s"])
    for m in lights:
        c = lookup[m["clip_id"]]
        m["session"] = session(c)
        m["session_t_s"] = round(offsets[c["clip_id"]] + float(m["clip_t_s"]), 3)
    matches = pair_events(boxes, lights)
    matched_motion = set(matches.values())
    remaining = [j for j in range(len(lights)) if j not in matched_motion]
    partial_matches = pair_events(support, [lights[j] for j in remaining], partial=True)
    appearances = {remaining[j]: support[i] for i, j in partial_matches.items()}
    events = []
    for i, b in enumerate(boxes):
        e = dict(
            b,
            evidence="track",
            track_gate_x=b["gate_x"],
            track_gate_t_s=b["clip_t_s"],
            track_clip_id=b["clip_id"],
            motion_score="",
            appearance_track_id=b["track_id"],
        )
        if i in matches:
            m = lights[matches[i]]
            e.update(
                {
                    k: m[k]
                    for k in (
                        "clip_id",
                        "session_t_s",
                        "clip_t_s",
                        "gate_x",
                        "lane",
                        "motion_score",
                    )
                }
            )
            e["evidence"] = "track+motion"
        events.append(e)
    for j, m in enumerate(lights):
        if j in matched_motion:
            continue
        appearance = appearances.get(j)
        if appearance is None and m["evidence_tier"] != "strong":
            continue
        events.append(
            dict(
                clip_id=m["clip_id"],
                session=m["session"],
                track_id=-(j + 1),
                clip_t_s=m["clip_t_s"],
                session_t_s=m["session_t_s"],
                gate_x=m["gate_x"],
                gate_y=m["gate_y"],
                lane=m["lane"],
                vehicle_class=appearance["vehicle_class"]
                if appearance
                else "uncertain",
                top_class=appearance["vehicle_class"] if appearance else "",
                vote_share=appearance["vote_share"] if appearance else "",
                hits_near_gate="",
                evidence="motion+partial_track" if appearance else "motion",
                track_gate_x="",
                track_gate_t_s="",
                track_clip_id="",
                motion_score=m["motion_score"],
                appearance_track_id=appearance["track_id"] if appearance else "",
            )
        )
    # One vehicle can produce a body track and a separate overlapping fragment.
    # Resolve only coincident same-lane events, preferring two-sensor evidence.
    events.sort(
        key=lambda e: (
            e["evidence"] != "track+motion",
            -int(e["hits_near_gate"] or 0),
            -float(e["motion_score"] or 0),
        )
    )
    kept = []
    for e in events:
        duplicate = any(
            other["session"] == e["session"]
            and other["lane"] == e["lane"]
            and abs(float(other["session_t_s"]) - float(e["session_t_s"])) < 0.18
            and abs(float(other["gate_x"]) - float(e["gate_x"])) < 18
            for other in kept
        )
        if not duplicate:
            kept.append(e)
    return sorted(kept, key=lambda e: (e["clip_id"], float(e["clip_t_s"])))


def publish(events, clips, destination):
    write_rows(
        destination / "crossings.csv",
        events,
        "clip_id session track_id clip_t_s session_t_s gate_x gate_y lane vehicle_class top_class vote_share hits_near_gate evidence track_gate_x track_gate_t_s track_clip_id motion_score appearance_track_id".split(),
    )
    counts = defaultdict(Counter)
    for e in events:
        counts[e["clip_id"], e["lane"]][e["vehicle_class"]] += 1
    labels = ["L1", "L2", "L3", "L4", "L5"]
    clipstats = [
        dict(
            clip_id=c["clip_id"],
            lane=lane,
            **describe(counts[c["clip_id"], lane], float(c["duration_s"])),
        )
        for c in clips
        for lane in labels
    ]
    write_rows(destination / "clip_lane_counts.csv", clipstats, list(clipstats[0]))
    total = sum(float(c["duration_s"]) for c in clips)
    lane_totals = [
        dict(
            lane=lane,
            **describe(
                sum((counts[c["clip_id"], lane] for c in clips), Counter()), total
            ),
        )
        for lane in labels
    ]
    write_rows(destination / "lane_summary.csv", lane_totals, list(lane_totals[0]))
    print("Crossings by evidence:", dict(Counter(e["evidence"] for e in events)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tracks", type=Path, default=ROOT / "results" / "track_crossings.csv"
    )
    p.add_argument(
        "--motion", type=Path, default=ROOT / "motion" / "motion_crossings.csv"
    )
    p.add_argument(
        "--manifest", type=Path, default=ROOT.parent / "MDOT_CHART" / "video_index.csv"
    )
    p.add_argument("--clip", help="Optional clip ID, e.g. 001")
    p.add_argument(
        "--partial-tracks",
        type=Path,
        default=ROOT / "results" / "partial_track_classes.csv",
    )
    p.add_argument("--output", type=Path, default=ROOT / "results")
    a = p.parse_args()
    clips = [c for c in read_rows(a.manifest) if c["camera_id"] == CAMERA]
    all_events = build(
        read_rows(a.tracks), read_rows(a.motion), clips, read_rows(a.partial_tracks)
    )
    if a.clip:
        clips = [c for c in clips if c["clip_id"] == a.clip]
        all_events = [e for e in all_events if e["clip_id"] == a.clip]
    publish(all_events, clips, a.output)
