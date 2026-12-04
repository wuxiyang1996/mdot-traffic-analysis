"""Night-time motion candidates at a fixed road gate. Reads pixels, geometry and source PTS."""
import argparse
import csv
import json
import os
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

ROOT = Path(__file__).resolve().parent
FIELDS = (
    "clip_id motion_id clip_t_s frame_index pts time_base_num time_base_den "
    "gate_x gate_y lane vehicle_class evidence_tier motion_score lamp_row "
    "up_t_s up_x down_t_s down_x spot_up spot_gate spot_down "
    "body_up body_gate body_down edge_distance_px"
).split()


def load_window(path, geometry, part):
    """Read central crop. Neighbor files provide at most 0.6 s at a continuous clip join."""
    gate = int(geometry["gate_y"])
    rows = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if (stream.width, stream.height) != (geometry["width"], geometry["height"]):
            raise ValueError(f"Camera reference geometry does not match {path}")
        first_pts = stream.start_time or 0
        if stream.duration is None:
            raise ValueError(f"Missing video stream duration: {path}")
        duration = float(stream.duration * stream.time_base)
        if part == "previous":
            lookback = max(0.0, duration - 0.8)
            container.seek(first_pts + int(lookback / stream.time_base), stream=stream, backward=True)
        for i, f in enumerate(container.decode(stream)):
            if f.pts is None:
                raise ValueError(f"Missing timestamp in {path}")
            local = float(f.pts * f.time_base - first_pts * stream.time_base)
            if part == "previous" and local < duration - 0.6:
                continue
            if part == "following" and local > 0.6:
                break
            gray = f.to_ndarray(format="gray")[gate - 65:gate + 55].copy()
            rows.append((local, i, f.pts, f.time_base, gray))
    return rows, duration


def lamp_profiles(rows):
    """Isolate small bright features and score left/right headlight pairs."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    profiles = []
    for _, _, _, _, gray in rows:
        background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        y = gray.astype(np.float32)
        bright = np.clip(y - background - 15, 0, 110) * np.clip((y - 115) / 85, 0, 1) / 110
        profiles.append([bright[cy - 4:cy + 5].max(axis=0) for cy in (35, 59, 83)])
    profiles = np.array(profiles)
    changes = np.maximum(profiles - np.median(profiles, axis=0), 0)
    peaks = gaussian_filter(changes, (.65, 0, 2.2))
    paired = np.zeros_like(peaks)
    for radius in range(5, 18):
        both = np.minimum(np.roll(peaks, radius, axis=2), np.roll(peaks, -radius, axis=2))
        np.maximum(paired, both, out=paired)
    return gaussian_filter(.8 * paired + .2 * gaussian_filter(peaks, (.7, 0, 9)), (.6, 0, 1.8))


def flank(scores, seconds, fi, x, side):
    """Find motion support on either side of the counting band."""
    t = seconds[fi]
    if side == 0:
        lo, hi, left, right = t - .48, t - .065, x - 55, x - 8
    else:
        lo, hi, left, right = t + .065, t + .48, x + 8, x + 55
    ids = np.flatnonzero((seconds >= lo) & (seconds <= hi))
    left, right = max(0, left), min(scores.shape[2], right)
    if not ids.size or left >= right:
        return None
    patch = scores[ids, side, left:right]
    k, j = np.unravel_index(patch.argmax(), patch.shape)
    return int(ids[k]), left + int(j), float(patch[k, j])


def body_fraction(frame, background, y, x):
    """Fraction of a patch behind the lamps that occludes brighter static pavement."""
    rect = np.s_[y - 18:y, x - 31:x + 14]
    return float(np.mean(frame[rect].astype(np.float32) < background[rect] - 22))


def candidates_for_file(path, geometry, clip_id="", previous=None, following=None):
    """Find approaching crossing candidates, optionally supplying continuous neighboring MP4s."""
    current, duration = load_window(path, geometry, "current")
    if not current:
        return []
    rows = []
    if previous is not None:
        prior, prior_duration = load_window(previous, geometry, "previous")
        rows.extend((t - prior_duration, i, pts, tb, im) for t, i, pts, tb, im in prior)
    offset = len(rows)
    rows.extend(current)
    if following is not None:
        future, _ = load_window(following, geometry, "following")
        rows.extend((t + duration, i, pts, tb, im) for t, i, pts, tb, im in future)
    ts = np.array([r[0] for r in rows])
    if np.any(np.diff(ts) <= 0):
        raise ValueError(f"Non-increasing presentation timestamps or invalid clip join: {path}")
    bg = np.median(np.stack([r[4] for r in current[::15]]), axis=0)
    scores = lamp_profiles(rows)
    mid = scores[:, 1]
    frame_period = float(np.median(np.diff(ts)))
    neighborhood = max(3, round(.267 / frame_period) * 2 + 1)
    maxima = (mid >= maximum_filter(mid, size=(neighborhood, 53)) - 1e-7) & (mid > .055)
    edges, lanes, gate = geometry["gate_edges_x"], geometry["lanes"], int(geometry["gate_y"])
    grouped = []
    for fi, x in np.argwhere(maxima):
        if not offset <= fi < offset + len(current) or not edges[0] <= x <= edges[-1]:
            continue
        x = int(x)
        up = flank(scores, ts, fi, x, 0)
        down = flank(scores, ts, fi, x, 2)
        if not up or not down or min(up[2], down[2]) < .045:
            continue
        strength = float(np.sqrt(float(mid[fi, x]) * min(up[2], down[2])))
        if strength < .22:
            continue
        dark = [
            body_fraction(rows[f][4], bg, y, cx)
            for f, y, cx in [(fi, 59, x), (up[0], 35, up[1]), (down[0], 83, down[1])]
        ]
        med = float(np.median(dark))
        edge = min(abs(x - e) for e in edges)
        if dark[0] < .025 or med < .045 or max(dark) < .10 or (edge < 8 and med < .20):
            continue
        strong = strength >= .30 and dark[0] >= .045 and med >= .13 and (edge >= 9 or med >= .30)
        local, index, pts, tb, _ = rows[fi]
        grouped.append(dict(
            clip_id=clip_id, clip_t_s=round(local, 4), frame_index=index, pts=int(pts),
            time_base_num=tb.numerator, time_base_den=tb.denominator, gate_x=x, gate_y=gate,
            lane=lanes[min(bisect_right(edges, x) - 1, len(lanes) - 1)], vehicle_class="uncertain",
            evidence_tier="strong" if strong else "review", motion_score=round(strength, 4),
            lamp_row=gate - 6, up_t_s=round(ts[up[0]], 4), up_x=up[1],
            down_t_s=round(ts[down[0]], 4), down_x=down[1], spot_up=round(up[2], 4),
            spot_gate=round(float(mid[fi, x]), 4), spot_down=round(down[2], 4),
            body_up=round(dark[1], 4), body_gate=round(dark[0], 4),
            body_down=round(dark[2], 4), edge_distance_px=edge,
        ))
    # Flat response maxima can contain multiple pixels for one lamp pair.
    kept = []
    for event in sorted(grouped, key=lambda e: -e["motion_score"]):
        if not any(abs(event["clip_t_s"] - other["clip_t_s"]) <= .267 and abs(event["gate_x"] - other["gate_x"]) <= 26 for other in kept):
            kept.append(event)
    kept.sort(key=lambda e: (e["clip_t_s"], e["gate_x"]))
    for i, event in enumerate(kept, 1):
        event["motion_id"] = f"{clip_id}-M{i:03}"
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT.parent / "MDOT_CHART" / "video_index.csv")
    p.add_argument("--geometry", type=Path, default=ROOT / "camera_403028" / "geometry.json")
    p.add_argument("--clip", help="Manifest clip_id, e.g. 001")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    geometry = json.loads(args.geometry.read_text(encoding="utf-8-sig"))
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        clips = [r for r in csv.DictReader(f) if r["camera_id"] == geometry["camera_id"] and r["role"] == "pilot"]
    paths = [args.manifest.parent / r["relative_file"] for r in clips]
    jobs = []
    for i, (clip, path) in enumerate(zip(clips, paths)):
        if args.clip and args.clip != clip["clip_id"]:
            continue
        # The two 403028 source folders are separate acquisitions. Within each, numeric file order is continuous.
        before = paths[i - 1] if i and paths[i - 1].parent == path.parent else None
        after = paths[i + 1] if i + 1 < len(paths) and paths[i + 1].parent == path.parent else None
        jobs.append((path, geometry, clip["clip_id"], before, after))
    if not jobs:
        raise ValueError("No matching pilot clips.")
    output = args.output or ROOT / "motion" / ("motion_crossings_" + args.clip + ".csv" if args.clip else "motion_crossings.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(lambda job: candidates_for_file(*job), jobs))
    with NamedTemporaryFile(mode="w", dir=output.parent, suffix=".tmp", newline="", encoding="utf-8-sig", delete=False) as temp:
        writer = csv.DictWriter(temp, fieldnames=FIELDS)
        writer.writeheader()
        for events in results:
            writer.writerows(events)
        temporary = temp.name
    os.replace(temporary, output)
    print(f"{len(jobs)} clips, {sum(map(len, results))} motion candidates -> {output}", flush=True)


if __name__ == "__main__":
    main()
