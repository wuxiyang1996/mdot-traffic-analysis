"""Track 403028 video detections and count directional crossings in source pixels.

Run from any directory: python measure.py
The two acquisition sessions come from the sample index and acquisition notes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
CAMERA = "9d010b5800f700d700437a45351f0214"
CLASSES = ("car", "truck", "bus", "motorcycle", "uncertain")
MAX_GAP = 0.55


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    tmp = path.with_name(path.name + ".tmp")
    with opener(tmp, "wt", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@dataclass
class Hit:
    box: np.ndarray
    label: str
    score: float
    t: float
    frame: int
    clip: str
    local: float

    @property
    def x(self):
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def y(self):
        return self.box[3]


@dataclass
class Track:
    ident: int
    hits: list[Hit] = field(default_factory=list)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def add(self, hit):
        if self.hits:
            previous = self.hits[-1]
            dt = hit.t - previous.t
            if dt <= 0:
                raise ValueError("Samples must have increasing timestamps")
            motion = (hit.box - previous.box) / dt
            self.velocity = (
                motion if len(self.hits) == 1 else 0.55 * motion + 0.45 * self.velocity
            )
        self.hits.append(hit)


def match_frame(active, observations, t):
    """Hungarian assignment using predicted box overlap and foot position."""
    if not active or not observations:
        return []
    boxes = np.stack([v.box for v in observations])
    foot = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
    costs = np.full((len(active), len(boxes)), 100.0)
    for i, track in enumerate(active):
        last = track.hits[-1]
        dt = t - last.t
        pred = last.box + track.velocity * dt
        size = np.maximum(pred[2:] - pred[:2], 1)
        inter = np.maximum(
            0, np.minimum(boxes[:, 2:], pred[2:]) - np.maximum(boxes[:, :2], pred[:2])
        ).prod(axis=1)
        iou = inter / np.maximum(1, sizes.prod(axis=1) + size.prod() - inter)
        predicted_foot = [(pred[0] + pred[2]) / 2, pred[3]]
        delta = (foot - predicted_foot) / np.maximum(0.5 * (size + sizes), [18, 12])
        distance = np.linalg.norm(delta, axis=1)
        ratio = np.abs(np.log(sizes / size)).mean(axis=1)
        # Permit short motion gaps and moderately changing size on the approach.
        allowed = ((iou > 0.03) | (distance < 0.65 + min(dt, 0.4))) & (ratio < 1.0)
        costs[i, allowed] = (0.52 * (1 - iou) + 0.40 * distance + 0.08 * ratio)[allowed]
    a, b = linear_sum_assignment(costs)
    return [(i, j) for i, j in zip(a, b) if costs[i, j] < 0.94]


def session(clip):
    # The initial 3 files and the 24 later files each form a continuous run.
    return (
        "A"
        if Path(clip["relative_file"]).parent.name.startswith("I-95_S-of-I-195_")
        else "B"
    )


def track_session(clips, detection_dir, frame_dir, first_id):
    tracks, active, clock, next_id = [], [], 0.0, first_id
    for clip in clips:
        cid, stem = clip["clip_id"], Path(clip["relative_file"]).stem
        detections = read_rows(detection_dir / (stem + ".csv.gz"))
        frames = read_rows(frame_dir / (stem + ".csv.gz"))
        if not frames:
            raise ValueError("Empty source frame ledger for " + stem)
        grouped = defaultdict(list)
        for det in detections:
            box = np.array([float(det[v]) for v in ("x1", "y1", "x2", "y2")])
            conf = float(det["score"])
            if det["class_name"] not in CLASSES or conf < 0.1 or box[3] < 125:
                continue
            if min(box[2:] - box[:2]) <= 1:
                continue
            f = int(det["frame_index"])
            local = float(det["t_sec"])
            grouped[f].append(
                Hit(box, det["class_name"], conf, clock + local, f, cid, local)
            )
        for frame in frames:
            t = clock + float(frame["t_sec"])
            obs = grouped.get(int(frame["frame_index"]), [])
            active = [tr for tr in active if t - tr.hits[-1].t <= MAX_GAP]
            assigned = set()
            for i, j in match_frame(active, obs, t):
                active[i].add(obs[j])
                assigned.add(j)
            for j, hit in enumerate(obs):
                if j not in assigned and hit.score >= 0.23:
                    tr = Track(next_id)
                    next_id += 1
                    tr.add(hit)
                    active.append(tr)
                    tracks.append(tr)
        clock += float(clip["duration_s"])
    return tracks, next_id


def event_for(track, gate, edges, labels, session_name, clips, offsets):
    hits = track.hits
    if len(hits) < 3:
        return None
    feet = np.array([h.y for h in hits])
    for k in np.flatnonzero((feet[:-1] < gate) & (feet[1:] >= gate)):
        before, after = hits[k], hits[k + 1]
        near = [h for h in hits if before.t - 0.9 <= h.t <= after.t + 0.9]
        if (
            len(near) < 3
            or min(h.y for h in near) > gate - 3
            or max(h.y for h in near) < gate + 3
        ):
            continue
        frac = (gate - before.y) / (after.y - before.y)
        x = before.x + frac * (after.x - before.x)
        lane = len(labels) - 1 if x == edges[-1] else bisect_right(edges, x) - 1
        if not 0 <= lane < len(labels):
            continue
        crossing_t = before.t + frac * (after.t - before.t)
        clip_idx = min(bisect_right(offsets, crossing_t) - 1, len(clips) - 1)
        clip = clips[clip_idx]
        votes = Counter()
        for h in hits:
            if abs(h.t - crossing_t) > 1.2:
                continue
            clipped = h.box[0] < 2 or h.box[2] > 637
            votes[h.label] += h.score**2 * (0.45 if clipped else 1.0)
        label = max(votes, key=votes.get)
        class_share = votes[label] / sum(votes.values())
        return dict(
            clip_id=clip["clip_id"],
            session=session_name,
            track_id=track.ident,
            clip_t_s=round(crossing_t - offsets[clip_idx], 3),
            session_t_s=round(crossing_t, 3),
            gate_x=round(x, 1),
            gate_y=gate,
            lane=labels[lane],
            vehicle_class=label if class_share >= 0.55 else "uncertain",
            top_class=label,
            vote_share=round(class_share, 3),
            hits_near_gate=len(near),
        )
    return None


def describe(counts, secs):
    n = sum(counts.values())
    return dict(
        seconds=round(secs, 3),
        vehicles=n,
        **{label: counts[label] for label in CLASSES},
        flow_veh_h_lane=round(3600 * n / secs, 2),
    )


def near_gate_class(track, gate, session_name):
    """Use a short track for appearance evidence only, never as a crossing."""
    if len(track.hits) < 3:
        return None
    nearest = min(track.hits, key=lambda h: abs(h.y - gate))
    if abs(nearest.y - gate) > 28:
        return None
    hits = [h for h in track.hits if abs(h.t - nearest.t) <= 0.45]
    if len(hits) < 3 or hits[-1].t - hits[0].t < 0.17:
        return None
    t = np.array([h.t - nearest.t for h in hits])
    x = np.array([h.x for h in hits])
    y = np.array([h.y for h in hits])
    velocity, intercept = np.polyfit(t, y, 1)
    if velocity <= 18 or np.median(np.abs(y - velocity * t - intercept)) > 4.0:
        return None
    crossing = (gate - intercept) / velocity
    if crossing < t[0] - 0.25 or crossing > t[-1] + 0.25:
        return None
    votes = Counter()
    for h in hits:
        votes[h.label] += h.score**2
    label, weight = votes.most_common(1)[0]
    share = weight / sum(votes.values())
    if share < 0.72 or max(h.score for h in hits if h.label == label) < 0.32:
        return None
    return dict(
        session=session_name,
        track_id=track.ident,
        session_t_s=round(nearest.t + crossing, 3),
        gate_x=round(float(np.polyval(np.polyfit(t, x, 1), crossing)), 2),
        vehicle_class=label,
        vote_share=round(share, 3),
        hits=len(hits),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest", type=Path, default=ROOT.parent / "MDOT_CHART" / "video_index.csv"
    )
    p.add_argument(
        "--geometry", type=Path, default=ROOT / "camera_403028" / "geometry.json"
    )
    p.add_argument("--detection-dir", type=Path, default=ROOT / "detections")
    p.add_argument("--frame-dir", type=Path, default=ROOT / "frames")
    p.add_argument("--output", type=Path, default=ROOT / "results")
    p.add_argument(
        "--clips", type=int, help="Use the first N pilot clips for a smoke test."
    )
    args = p.parse_args()
    clips = [r for r in read_rows(args.manifest) if r["camera_id"] == CAMERA]
    clips.sort(key=lambda r: (session(r), r["received_et"]))
    if args.clips:
        clips = clips[: args.clips]
    geom = json.loads(args.geometry.read_text(encoding="utf-8-sig"))
    edges = list(map(float, geom["gate_edges_x"]))
    lanes = geom["lanes"]
    labels = [v if isinstance(v, str) else v["id"] for v in lanes]
    gate = float(geom["gate_y"])
    if len(edges) != len(labels) + 1 or edges != sorted(set(edges)):
        raise ValueError("Check gate lane boundary order")
    events, trajectories, class_support, next_id = [], [], [], 1
    for sess in sorted({session(r) for r in clips}):
        block = [r for r in clips if session(r) == sess]
        offsets = np.cumsum([0.0] + [float(r["duration_s"]) for r in block[:-1]])
        tracks, next_id = track_session(
            block, args.detection_dir, args.frame_dir, next_id
        )
        for track in tracks:
            event = event_for(track, gate, edges, labels, sess, block, offsets)
            if event is None:
                appearance = near_gate_class(track, gate, sess)
                if appearance:
                    class_support.append(appearance)
                continue
            events.append(event)
            for h in track.hits:
                trajectories.append(
                    dict(
                        clip_id=h.clip,
                        session=sess,
                        track_id=track.ident,
                        frame_index=h.frame,
                        clip_t_s=round(h.local, 4),
                        session_t_s=round(h.t, 4),
                        x1=round(h.box[0], 2),
                        y1=round(h.box[1], 2),
                        x2=round(h.box[2], 2),
                        y2=round(h.box[3], 2),
                        class_name=h.label,
                        score=round(h.score, 3),
                    )
                )
    events.sort(key=lambda e: (e["clip_id"], e["clip_t_s"]))
    events_fields = "clip_id session track_id clip_t_s session_t_s gate_x gate_y lane vehicle_class top_class vote_share hits_near_gate".split()
    write_rows(args.output / "track_crossings.csv", events, events_fields)
    write_rows(
        args.output / "partial_track_classes.csv",
        class_support,
        "session track_id session_t_s gate_x vehicle_class vote_share hits".split(),
    )
    write_rows(
        args.output / "crossing_tracks.csv.gz",
        trajectories,
        "clip_id session track_id frame_index clip_t_s session_t_s x1 y1 x2 y2 class_name score".split(),
    )
    per_lane = defaultdict(Counter)
    for e in events:
        per_lane[e["clip_id"], e["lane"]][e["vehicle_class"]] += 1
    clipstats = [
        dict(
            clip_id=c["clip_id"],
            lane=lane,
            **describe(per_lane[c["clip_id"], lane], float(c["duration_s"])),
        )
        for c in clips
        for lane in labels
    ]
    write_rows(
        args.output / "track_clip_lane_counts.csv", clipstats, list(clipstats[0])
    )
    total_duration = sum(float(c["duration_s"]) for c in clips)
    lane_totals = []
    for lane in labels:
        grouped = sum((per_lane[c["clip_id"], lane] for c in clips), Counter())
        lane_totals.append(dict(lane=lane, **describe(grouped, total_duration)))
    write_rows(
        args.output / "track_lane_summary.csv", lane_totals, list(lane_totals[0])
    )
    print(f"{len(clips)} clips, {total_duration:.3f}s, {len(events)} crossings")
    print(lane_totals)


if __name__ == "__main__":
    main()
