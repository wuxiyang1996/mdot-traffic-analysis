"""Bounded CHART processing in a CPU-only container using external inference APIs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time

import av

from ..chart_stream import capture, fetch, CATALOG, utc, select_camera
from .common import save_json, timing
from .engine import CameraTracker, quality
from .remote import GemmaClient, YoloClient


class Cancelled(RuntimeError):
    pass


def camera_summary(trackers):
    result = {}
    for key, tracker in trackers.items():
        events = tracker.finalize()
        observed = tracker.rows[-1]['t_sec'] - tracker.rows[0]['t_sec'] if len(tracker.rows) > 1 else 0
        result[key] = {
            'camera_id': tracker.config['id'], 'kind': tracker.config['kind'],
            'sampled_frames': len(tracker.rows), 'count': len(events) if tracker.rows else None,
            'observed_seconds': round(observed, 3),
            'vehicle_types': dict(Counter(e.get('gemma_class', 'pending') for e in events)) if tracker.config['kind'] == 'freeway' else None,
            'speeds_mph': [e['speed_mph'] for e in events if e.get('speed_mph') is not None],
            'speed_status': 'provisional' if tracker.config['kind'] == 'freeway' else 'not_requested',
            'speed_methods': sorted(set(e.get('speed_status', 'pending') for e in events)) if tracker.config['kind'] == 'freeway' else [],
            'scope': tracker.config.get('scope', ''), 'accuracy_evaluated': False,
        }
    return result


def capture_probe(camera, seconds, out, cancel, publish):
    """Verify source access and CPU decoding without invoking either GPU service."""
    out = Path(out)
    catalog = fetch(CATALOG)
    source = select_camera(json.loads(catalog)['data'], camera['id'])
    publish({'phase': 'capturing', 'analysis_performed': False})
    def observe(segment):
        if cancel.is_set():
            raise Cancelled('Capture cancelled')
    capture(source, seconds, out / camera['key'], catalog, observe)
    receipt = json.loads((out / camera['key'] / 'capture.json').read_text())
    health = quality(out / camera['key'] / 'window.mp4')
    metadata = receipt['video_metadata']
    if (metadata['width'], metadata['height']) != (camera['width'], camera['height']):
        raise ValueError('Source dimensions changed; camera geometry must be reviewed')
    if health['status'] != 'usable':
        raise ValueError('Source image is not usable; no vehicle count inferred')
    result = {'phase': 'captured', 'analysis_performed': False, 'camera': camera['key'],
              'video': metadata, 'health': health, 'count': None, 'speed_mph': None}
    save_json(out / 'capture_probe.json', result)
    publish(result)
    return result


def run(cameras, seconds, out, settings, cancel, publish):
    """Use per-camera PTS tracking; remote model calls are serialized application-wide."""
    start = time.perf_counter()
    out = Path(out)
    include_gemma = any(camera['kind'] == 'freeway' for camera in cameras)
    if settings.missing(include_gemma):
        raise ValueError('Required model services are not configured')
    catalog = fetch(CATALOG)
    source_catalog = json.loads(catalog)['data']
    by_id = {camera['id']: camera for camera in cameras}
    trackers = {camera['key']: CameraTracker(camera, 10) for camera in cameras}
    queue = Queue(maxsize=15)
    shutdown = threading.Event()
    detector_payload_bytes = []
    detector = YoloClient(settings, record_payload_bytes=detector_payload_bytes.append)
    reviewer = GemmaClient(settings)
    origins, previous_pts, sequences = {}, {}, {}
    next_slot = {camera['key']: 0 for camera in cameras}
    frames_processed = reviews = 0
    latencies, detector_times, review_times = [], [], []
    batch_sizes = Counter()
    analysis = out / 'analysis'
    capture_root = out / 'capture'
    capture_root.mkdir(parents=True, exist_ok=True)

    def enqueue(segment):
        deadline = time.monotonic() + 20
        while not shutdown.is_set() and not cancel.is_set():
            try:
                queue.put(segment, timeout=.2)
                return
            except Full:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Processing queue full; no silent frame dropping')
        raise Cancelled('Capture stopped')

    def progress(phase):
        elapsed = max(time.perf_counter() - start, .001)
        value = {'phase': phase, 'analysis_performed': True, 'cameras': camera_summary(trackers),
                 'frames': frames_processed, 'reviews': reviews, 'elapsed_seconds': round(elapsed, 3),
                 'gemma_model': settings.gemma_model if include_gemma else None,
                 'yolo_batch_limit': settings.yolo_batch, 'yolo_batch_sizes': dict(batch_sizes),
                 'yolo_transport': settings.yolo_transport,
                 'yolo_image_payload_bytes': sum(detector_payload_bytes) if detector_payload_bytes else None,
                 'yolo_batches_per_minute': len(detector_times) * 60 / elapsed,
                 'frames_per_minute': frames_processed * 60 / elapsed,
                 'reviews_per_minute': reviews * 60 / elapsed,
                 'segment_latency': timing(latencies), 'detector_response': timing(detector_times),
                 'gemma_response': timing(review_times), 'gpu_memory_gib': None,
                 'gpu_memory_note': 'GPU belongs to host services; container cannot measure their VRAM',
                 'latency_definition': 'HLS segment received by this container to completed analysis',
                 'updated_at': utc()}
        save_json(out / 'result.json', value)
        publish(value)
        return value

    pool = ThreadPoolExecutor(max_workers=len(cameras))
    futures = {}
    try:
        futures = {camera['key']: pool.submit(capture, select_camera(source_catalog, camera['id']), seconds,
                   capture_root / camera['key'], catalog, enqueue) for camera in cameras}
        while not all(future.done() for future in futures.values()) or not queue.empty():
            if cancel.is_set():
                raise Cancelled('Analysis cancelled')
            try:
                segment = queue.get(timeout=.2)
            except Empty:
                continue
            camera = by_id[segment['camera_id']]
            key = camera['key']
            tracker = trackers[key]
            if key in sequences and segment['sequence'] != sequences[key] + 1:
                raise ValueError('HLS sequence gap; analysis cannot be treated as continuous')
            sequences[key] = segment['sequence']
            old_events = len(tracker.events)
            batch = []

            def flush():
                nonlocal frames_processed
                if cancel.is_set():
                    raise Cancelled('Analysis cancelled')
                tick = time.perf_counter()
                predictions = detector.predict_frames(batch)
                detector_times.append(time.perf_counter() - tick)
                batch_sizes[len(batch)] += 1
                for item, boxes in zip(batch, predictions):
                    tracker.update(item, boxes, analysis)
                frames_processed += len(batch)
                batch.clear()

            with av.open(io.BytesIO(segment['data']), format='mpegts') as container:
                for index, frame in enumerate(container.decode(video=0)):
                    if frame.pts is None:
                        raise ValueError('Video frame is missing its source timestamp')
                    if (frame.width, frame.height) != (camera['width'], camera['height']):
                        raise ValueError('Camera dimensions changed; counting geometry is invalid')
                    stamp = float(frame.pts * frame.time_base)
                    if key in previous_pts and stamp <= previous_pts[key]:
                        raise ValueError('Source timestamps are not strictly increasing')
                    previous_pts[key] = stamp
                    origins.setdefault(key, stamp)
                    relative = stamp - origins[key]
                    slot = int((relative + 1e-6) * 10)
                    if slot < next_slot[key]:
                        continue
                    next_slot[key] = slot + 1
                    batch.append({'camera': key, 'frame': segment['sequence'] * 10000 + index,
                                  't_sec': relative, 'pts_s': stamp,
                                  'image': frame.to_ndarray(format='bgr24')})
                    if len(batch) >= settings.yolo_batch:
                        flush()
                if batch:
                    flush()
            for event in tracker.events[old_events:]:
                if 'crop' in event:
                    result = reviewer.classify(Path(event['crop']).read_bytes())
                    event['gemma_class'] = result['gemma_class']
                    review_times.append(result['response_s'])
                    reviews += 1
            latencies.append(time.perf_counter() - segment['received_monotonic'])
            progress('analyzing')
            queue.task_done()
        for future in futures.values():
            future.result()
        for camera in cameras:
            if quality(capture_root / camera['key'] / 'window.mp4')['status'] != 'usable':
                raise ValueError('Unusable source image; results must not be treated as valid traffic counts')
        events = [event for tracker in trackers.values() for event in tracker.finalize()]
        save_json(out / 'events.json', events)
        return progress('complete')
    finally:
        shutdown.set()
        pool.shutdown(wait=True, cancel_futures=True)
