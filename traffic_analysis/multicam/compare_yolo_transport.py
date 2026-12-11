"""Submit one PNG and one JPEG-90 batch of the same 16 video frames to Cerra YOLO11s."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import av
import numpy as np
from scipy.optimize import linear_sum_assignment

from webcam_site.configure_container import read_access
from .remote import ModelSettings, RemoteServiceError, YOLO_ENDPOINT, YoloClient, request_json


def sample_frames(video):
    """Take the first decoded frame at or after each source offset 0, 3, …, 45 s."""
    camera = video.parent.name if video.stem == 'window' else video.stem
    frames = []
    first_pts = None
    previous_pts = None
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if frame.pts is None:
                raise ValueError('A video frame has no source timestamp')
            pts = float(frame.pts * frame.time_base)
            if previous_pts is not None and pts <= previous_pts:
                raise ValueError('Source video timestamps must increase')
            previous_pts = pts
            if first_pts is None:
                first_pts = pts
            if pts - first_pts + 1e-6 >= len(frames) * 3:
                frames.append({'camera': camera, 'frame': index, 'pts_s': pts,
                               'image': frame.to_ndarray(format='bgr24')})
                if len(frames) == 16:
                    return frames
    raise ValueError('Need 16 distinct frames spanning at least 45 source seconds')


def detect(frames, key, encoding):
    metrics = {}

    def record_size(size):
        metrics['encoded_image_bytes'] = size

    def timed_request(url, api_key, body):
        # Count the serialized HTTP body separately from the timed request.
        metrics['json_body_bytes'] = len(json.dumps(body, allow_nan=False).encode())
        start = time.perf_counter()
        response = request_json(url, api_key, body, attempts=1)
        metrics['request_seconds'] = time.perf_counter() - start
        return response

    settings = ModelSettings(yolo_key=key, yolo_transport=encoding, yolo_batch=16).validate()
    client = YoloClient(settings, transport=timed_request, record_payload_bytes=record_size)
    boxes = client.predict_frames(frames)
    metrics['detections'] = [item.data.tolist() for item in boxes]
    return metrics


def match_frame(png, jpeg):
    """Maximize same-class matches at IoU >= 0.5, then maximize their total IoU."""
    if not png or not jpeg:
        return []
    left = np.array(png)[:, None, :]
    right = np.array(jpeg)[None, :, :]
    common = np.maximum(0, np.minimum(left[..., 2:4], right[..., 2:4]) -
                        np.maximum(left[..., :2], right[..., :2]))
    intersection = common.prod(axis=-1)
    union = ((left[..., 2:4] - left[..., :2]).prod(axis=-1) +
             (right[..., 2:4] - right[..., :2]).prod(axis=-1) - intersection)
    iou = intersection / union
    allowed = (left[..., 5] == right[..., 5]) & (iou >= .5)
    # Each valid pair must outweigh any gain from rearranging the other pairs.
    reward = np.where(allowed, min(iou.shape) + 1 + iou, 0)
    rows, cols = linear_sum_assignment(-reward)
    return [{'png_index': int(row), 'jpeg90_index': int(col), 'iou': float(iou[row, col])}
            for row, col in zip(rows, cols) if allowed[row, col]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path, help='Source video with at least 45 seconds of frames')
    parser.add_argument('--yolo-access', required=True, type=Path, help='Private Cerra access.json or ZIP')
    parser.add_argument('--output', required=True, type=Path, help='New JSON report path')
    args = parser.parse_args()
    access = read_access(args.yolo_access)
    if access.get('base_url', '').rstrip('/') + '/detect' != YOLO_ENDPOINT:
        parser.error('YOLO credentials must be for the Cerra YOLO endpoint')
    frames = sample_frames(args.video)
    file_hash = hashlib.sha256()
    with args.video.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            file_hash.update(chunk)
    report = {
        'video_sha256': file_hash.hexdigest(),
        'frames': [{'camera': f['camera'], 'frame': f['frame'], 'pts_s': f['pts_s'],
                    'bgr_sha256': hashlib.sha256(f['image'].tobytes()).hexdigest()} for f in frames],
        'box_columns': ['x1', 'y1', 'x2', 'y2', 'confidence', 'coco_class'],
        'timing': 'From JSON serialization through response JSON decoding. Frame encoding is excluded.',
        'encodings': {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        try:
            for encoding in ('png', 'jpeg90'):
                report['encodings'][encoding] = detect(frames, access['api_key'], encoding)
            png = report['encodings']['png']['detections']
            jpeg = report['encodings']['jpeg90']['detections']
            pairs = [match_frame(p, j) for p, j in zip(png, jpeg)]
            report['matches_by_frame'] = pairs
            ious = [pair['iou'] for group in pairs for pair in group]
            n_png, n_jpeg = sum(map(len, png)), sum(map(len, jpeg))
            report['summary'] = {'png_detections': n_png, 'jpeg90_detections': n_jpeg,
                                 'matches': len(ious), 'unmatched_png': n_png - len(ious),
                                 'unmatched_jpeg90': n_jpeg - len(ious),
                                 'matched_iou_median': float(np.median(ious)) if ious else None}
        except RemoteServiceError as exc:
            report['failed_encoding'] = encoding
            report['error'] = str(exc)
            raise
        finally:
            json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
