"""Export a 10 fps visual review of an original pilot clip with the count gate."""

import argparse
import bisect
import json
from collections import defaultdict
from pathlib import Path

import av
import cv2

from measure import ROOT, read_rows


def caption(image, text, corner, color, size=0.45):
    x, y = corner
    (w, h), tail = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    x = max(0, min(x, image.shape[1] - w - 4))
    y = max(h + 3, min(y, image.shape[0] - tail - 2))
    cv2.rectangle(image, (x, y - h - 3), (x + w + 4, y + tail + 1), (20, 23, 25), -1)
    cv2.putText(
        image, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clip-id", default="001")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--geometry", type=Path, default=ROOT / "camera_403028" / "geometry.json"
    )
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    base = ROOT.parent / "MDOT_CHART"
    lookup = {r["clip_id"]: r for r in read_rows(base / "video_index.csv")}
    src = base / lookup[a.clip_id]["relative_file"]
    cfg = json.loads(a.geometry.read_text(encoding="utf-8-sig"))
    gate = int(cfg["gate_y"])
    edges = [int(v) for v in cfg["gate_edges_x"]]
    labels = [v if isinstance(v, str) else v["id"] for v in cfg["lanes"]]
    crossings = read_rows(a.results / "crossings.csv")
    events = sorted(
        [e for e in crossings if e["clip_id"] == a.clip_id],
        key=lambda e: float(e["clip_t_s"]),
    )
    classes = {e["track_id"]: e["vehicle_class"] for e in crossings}
    event_times = [float(e["clip_t_s"]) for e in events]
    records = defaultdict(list)
    for h in read_rows(a.results / "crossing_tracks.csv.gz"):
        if h["clip_id"] == a.clip_id and h["track_id"] in classes:
            records[int(h["frame_index"])].append(h)
    ledger = read_rows(ROOT / "frames" / (src.stem + ".csv.gz"))
    sampled = {int(r["frame_index"]) for r in ledger}
    duration = float(lookup[a.clip_id]["duration_s"])
    step_rate = round(len(ledger) / duration)
    output = a.output or a.results / f"403028_{a.clip_id}_annotated.mp4"
    tmp = output.with_name(output.stem + ".partial.mp4")
    with (
        av.open(str(src)) as source,
        av.open(str(tmp), "w", options={"movflags": "+faststart"}) as dest,
    ):
        st = source.streams.video[0]
        stream = dest.add_stream("libx264", rate=step_rate)
        stream.width = st.width
        stream.height = st.height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "22", "preset": "veryfast"}
        count = 0
        start = None
        for k, f in enumerate(source.decode(st)):
            if start is None:
                start = f.pts
            if k not in sampled:
                continue
            t = float((f.pts - start) * f.time_base)
            im = f.to_ndarray(format="bgr24")
            for j, (left, right) in enumerate(zip(edges, edges[1:])):
                color = (125, 239, 189) if j % 2 == 0 else (234, 206, 115)
                cv2.line(im, (left, gate), (right, gate), color, 2, cv2.LINE_AA)
                cv2.line(im, (left, gate - 4), (left, gate + 4), color, 1, cv2.LINE_AA)
                caption(
                    im, labels[j], ((left + right) // 2 - 7, gate + 15), color, 0.36
                )
            for h in records[k]:
                x1, y1, x2, y2 = [round(float(h[v])) for v in ("x1", "y1", "x2", "y2")]
                label = classes[h["track_id"]]
                color = (75, 200, 246) if label == "truck" else (183, 235, 101)
                cv2.rectangle(im, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
                cv2.circle(im, ((x1 + x2) // 2, y2), 3, color, -1, cv2.LINE_AA)
                caption(im, f"{label} #{h['track_id']}", (x1, y1 - 2), color, 0.39)
            eidx = bisect.bisect_right(event_times, t)
            caption(
                im,
                f"Camera 403028    clip {a.clip_id}    {t:04.1f}s    crossings {eidx}",
                (8, 466),
                (250, 250, 250),
                0.49,
            )
            if eidx and t - float(events[eidx - 1]["clip_t_s"]) < 1.0:
                e = events[eidx - 1]
                for latest in events[bisect.bisect_left(event_times, t - 0.6) : eidx]:
                    cv2.circle(
                        im,
                        (round(float(latest["gate_x"])), gate),
                        8,
                        (10, 199, 255),
                        2,
                        cv2.LINE_AA,
                    )
                caption(
                    im,
                    f"Passed: {e['lane']}  {e['vehicle_class']}",
                    (8, 442),
                    (10, 199, 255),
                    0.47,
                )
            frame = av.VideoFrame.from_ndarray(im, format="bgr24")
            for packet in stream.encode(frame):
                dest.mux(packet)
            count += 1
        for packet in stream.encode():
            dest.mux(packet)
    if count != len(ledger):
        raise RuntimeError("Preview did not include each sampled frame")
    tmp.replace(output)
    print(output, count, step_rate)


if __name__ == "__main__":
    main()
