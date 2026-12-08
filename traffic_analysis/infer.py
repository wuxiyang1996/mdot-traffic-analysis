"""Run the pilot-camera detector and write timestamped frame and box tables."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import torch
import ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
CAMERA = "9d010b5800f700d700437a45351f0214"
WEIGHTS_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
BOX = "frame_index,t_sec,class_name,score,x1,y1,x2,y2,pts,time_base_num,time_base_den".split(",")
FRAME = "frame_index,t_sec,pts,time_base_num,time_base_den".split(",")


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT.parent / "MDOT_CHART" / "video_index.csv")
    parser.add_argument("--output", type=Path, default=ROOT)
    default_weights = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MDOTVision" / "weights" / "yolo11s.pt"
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("MDOT_YOLO_WEIGHTS", default_weights)))
    parser.add_argument("--clip", help="Process one manifest clip_id or source filename stem")
    parser.add_argument("--hz", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.hz, args.imgsz, args.batch) < 1 or not 0 < args.confidence < 1 or not 0 < args.iou < 1:
        parser.error("Require positive Hz, image size and batch, and thresholds strictly between 0 and 1.")
    return args


def write_predictions(model, args, images, keys, writer, tally):
    predictions = model.predict(
        images, imgsz=args.imgsz, conf=args.confidence, iou=args.iou,
        agnostic_nms=True, rect=True, classes=list(CLASSES), device=args.device,
        half=args.device != "cpu", max_det=120, verbose=False, save=False,
    )
    if len(predictions) != len(keys):
        raise RuntimeError("Predictor batch length mismatch")
    for key, result in zip(keys, predictions):
        index, seconds, pts, num, den = key
        for x1, y1, x2, y2, score, category in result.boxes.data.cpu().tolist():
            label = CLASSES[int(category)]
            writer.writerow((index, seconds, label, f"{score:.5f}", *(f"{x:.2f}" for x in (x1, y1, x2, y2)), pts, num, den))
            tally[label] += 1


def detect(model, args, row):
    source = args.manifest.parent / row["relative_file"]
    if sha256(source) != row["sha256"].lower():
        raise ValueError(f"Source hash mismatch: {source}")
    filename = source.stem + ".csv.gz"
    counts = Counter()
    samples = 0
    next_slot = 0
    started = perf_counter()
    images, keys = [], []
    with TemporaryDirectory(dir=args.output, prefix=".inference-") as work:
        boxes_tmp, frames_tmp = Path(work) / "boxes.gz", Path(work) / "frames.gz"
        with av.open(str(source)) as container, gzip.open(boxes_tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as boxes, gzip.open(frames_tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as ledger:
            box_writer, frame_writer = csv.writer(boxes), csv.writer(ledger)
            box_writer.writerow(BOX)
            frame_writer.writerow(FRAME)
            stream = container.streams.video[0]
            start = previous = None
            decoded = 0
            for index, frame in enumerate(container.decode(stream)):
                decoded += 1
                if frame.pts is None:
                    raise ValueError(f"Missing frame PTS at {source.name} {index}")
                base = Fraction(frame.time_base)
                stamp = frame.pts * base
                if start is None:
                    start = stamp
                if previous is not None and previous >= stamp:
                    raise ValueError(f"Non-monotonic PTS at {source.name} {index}")
                previous = stamp
                elapsed = stamp - start
                slot = int(elapsed * args.hz)
                if slot < next_slot:
                    continue
                next_slot = slot + 1
                key = (index, f"{float(elapsed):.6f}", frame.pts, base.numerator, base.denominator)
                frame_writer.writerow(key)
                keys.append(key)
                images.append(frame.to_ndarray(format="bgr24"))
                samples += 1
                if len(images) == args.batch:
                    write_predictions(model, args, images, keys, box_writer, counts)
                    images, keys = [], []
            if images:
                write_predictions(model, args, images, keys, box_writer, counts)
            if decoded != int(row["frames"]) or decoded < 1:
                raise ValueError(f"Unexpected decoded frame count for {source.name}: {decoded}")
        os.replace(frames_tmp, args.output / "frames" / filename)
        os.replace(boxes_tmp, args.output / "detections" / filename)
    return {
        "clip_id": row["clip_id"], "source": row["relative_file"], "source_sha256": row["sha256"],
        "width": int(row["width"]), "height": int(row["height"]), "source_frames": decoded,
        "duration_s": float(row["duration_s"]), "sampled_frames": samples,
        "boxes": sum(counts.values()), **{k: counts[k] for k in CLASSES.values()},
        "runtime_s": round(perf_counter() - started, 3),
    }


def main():
    args = parse_args()
    if sha256(args.weights) != WEIGHTS_SHA256:
        raise ValueError("Expected the official Ultralytics YOLO11s v8.3.0 detection checkpoint. See DETECTION.md.")
    with args.manifest.open(encoding="utf-8-sig", newline="") as source:
        clips = [row for row in csv.DictReader(source) if row["camera_id"] == CAMERA and row["role"] == "pilot"]
    if args.clip:
        clips = [row for row in clips if args.clip in (row["clip_id"], Path(row["relative_file"]).stem)]
    if not clips:
        raise ValueError("No matching pilot-camera clips in the source manifest.")
    for folder in ("frames", "detections"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights), task="detect")
    if any(model.names[k] != v for k, v in CLASSES.items()):
        raise ValueError("Unexpected class mapping in pretrained weights.")
    summary = []
    for row in clips:
        stats = detect(model, args, row)
        summary.append(stats)
        print(f"{stats['clip_id']} {Path(stats['source']).stem}: {stats['sampled_frames']} samples, {stats['boxes']} boxes, {stats['runtime_s']}s", flush=True)
    report = {
        "camera_id": CAMERA, "model": "Ultralytics YOLO11s COCO", "weights_sha256": WEIGHTS_SHA256,
        "ultralytics": ultralytics.__version__, "torch": str(torch.__version__), "pyav": av.__version__,
        "device": args.device, "gpu": torch.cuda.get_device_name(int(args.device)) if args.device.isdigit() else args.device,
        "imgsz": args.imgsz, "hz": args.hz, "confidence": args.confidence, "iou": args.iou,
        "agnostic_nms": True, "fp16": args.device != "cpu", "batch": args.batch, "clips": summary,
    }
    if not args.clip:
        with TemporaryDirectory(dir=args.output, prefix=".report-") as tmp:
            draft = Path(tmp) / "inference.json"
            draft.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(draft, args.output / "inference.json")


if __name__ == "__main__":
    main()
