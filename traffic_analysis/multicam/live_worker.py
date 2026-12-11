"""Analyze the latest CHART segments with per-camera, source-timestamped tracking."""
from collections import Counter, deque
from functools import partial
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

import av
import cv2
import numpy as np

from ..chart_stream import CATALOG, fetch, select_camera, utc
from .engine import CameraTracker
from .live_source import LiveSource
from .remote import GemmaClient, RemoteServiceError, YoloClient, request_json


SAMPLED_FPS = 4
MAX_FRAME_GAP = 0.55  # CameraTracker expires an association after 0.55 source seconds.
MAX_SAMPLES = 80


class SegmentError(Exception):
    """An input failure with a message suitable for a published snapshot."""


class StopProcessing(Exception):
    pass


def decode_segment(segment, camera):
    """Validate the whole segment before sending any image to the detector."""
    first = last = last_slot = None
    frames = []
    usable = False
    try:
        with av.open(io.BytesIO(segment['data']), format='mpegts') as reader:
            stream = reader.streams.video[0]
            stream.codec_context.thread_count = 1
            for index, frame in enumerate(reader.decode(stream)):
                if (frame.width, frame.height) != (camera['width'], camera['height']):
                    raise SegmentError('Source dimensions changed; check the camera geometry')
                if frame.pts is None or frame.time_base is None:
                    raise SegmentError('Missing source timestamp')
                stamp = float(frame.pts * frame.time_base)
                if not math.isfinite(stamp) or (last is not None and stamp <= last):
                    raise SegmentError('Non-increasing timestamps within the segment')
                last = stamp
                if first is None:
                    first = stamp
                slot = math.floor((stamp + 1e-6) * SAMPLED_FPS)
                if slot == last_slot:
                    continue
                last_slot = slot
                if len(frames) >= MAX_SAMPLES:
                    raise SegmentError('Segment exceeds live processing window')
                image = frame.to_ndarray(format='bgr24')
                gray = cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY)
                usable |= bool(np.mean(gray < 20) <= .85)
                frames.append(dict(camera=camera['key'], frame=segment['sequence'] * 10000 + index,
                                   t_sec=stamp, pts_s=stamp, image=image))
    except SegmentError:
        raise
    except Exception as exc:
        raise SegmentError('Unable to decode this video segment') from exc
    if not frames or not usable:
        raise SegmentError('Empty or black camera feed')
    return frames, first, last


def save_preview(folder, key, image):
    folder.mkdir(exist_ok=True, parents=True)
    h, w = image.shape[:2]
    if w > 480:
        image = cv2.resize(image, (480, max(1, round(h * 480 / w))), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if ok:
        tmp = folder / (key + '.tmp')
        tmp.write_bytes(jpeg.tobytes())
        tmp.replace(folder / (key + '.jpg'))
    return ok


class LiveCamera:
    def __init__(self, config):
        self.config = config
        self.source = None
        self.tracker = CameraTracker(config, SAMPLED_FPS)
        self.sequence = None
        self.digests = deque(maxlen=32)
        self.last_raw = self.last_sample = None
        self.frames = self.reviews = self.count = self.completed = 0
        self.rejected = self.gaps = 0
        self.seconds = 0.
        self.types = Counter()
        self.speed_sum = 0.
        self.speed_n = 0
        self.updated_at = self.preview_at = self.received_at = self.delay = self.error = None
        self.last_failure = self.last_failure_at = None

    def retire(self, events):
        for event in events:
            if event['speed_mph'] is not None:
                self.speed_n += 1
                self.speed_sum += event['speed_mph']

    def reset(self):
        if self.last_raw is not None:
            self.gaps += 1
        self.retire(self.tracker.events)
        self.tracker = CameraTracker(self.config, SAMPLED_FPS)
        self.last_raw = self.last_sample = None

    def compact(self, stamp):
        # The speed estimator can revise a crossing until its +/- 3 s window ends.
        tracker = self.tracker
        remaining = []
        for event in tracker.events:
            if self.config['kind'] == 'freeway' and event['t_sec'] + 3 > stamp:
                remaining.append(event)
            else:
                self.retire([event])
        tracker.events = remaining
        tracker.rows.clear()
        active = {ident for ident, data in tracker.last.items() if stamp - data['t'] <= MAX_FRAME_GAP}
        for ident in tracker.last.keys() - active:
            del tracker.last[ident]
        tracker.counted.intersection_update(active)
        keep = active | {event['track_id'] for event in remaining}
        for ident in list(tracker.histories):
            if ident in keep:
                tracker.histories[ident] = [p for p in tracker.histories[ident] if p['t'] >= stamp - 6]
            else:
                del tracker.histories[ident]
        for track in tracker.tracker.active:
            del track.hits[:-2]

    def snapshot(self):
        source = self.source.status() if self.source else {}
        pending_speeds = [e['speed_mph'] for e in self.tracker.events if e['speed_mph'] is not None]
        samples = self.speed_n + len(pending_speeds)
        freeway = self.config['kind'] == 'freeway'
        return dict(camera_id=self.config['id'], kind=self.config['kind'],
                    count=self.count if self.seconds > 0 else None, completed_segments=self.completed,
                    observed_seconds=round(self.seconds, 3), sampled_frames=self.frames,
                    flow_vehicles_per_minute=round(60 * self.count / self.seconds, 2) if self.seconds else None,
                    vehicle_types=dict(+self.types) if freeway else None,
                    speed_sample_count=samples, mean_speed_mph=round((self.speed_sum + sum(pending_speeds)) / samples, 2)
                    if samples else None, speed_status='provisional' if freeway else 'not_requested',
                    updated_at=self.updated_at, received_at=self.received_at, processing_delay_s=self.delay,
                    preview_updated_at=self.preview_at, gaps=self.gaps, rejected_segments=self.rejected,
                    skipped_segments=source.get('skipped_segments', 0), source_status=source.get('status', 'starting'),
                    last_received_at=source.get('last_received_at'), last_error=self.error,
                    last_failure=self.last_failure, last_failure_at=self.last_failure_at)

    def track_segment(self, frames, predictions, folder):
        """Stage crossings from all continuous stretches; never fit across a missing interval."""
        tracker = self.tracker
        prior_events = [dict(e) for e in tracker.events]
        old_count = len(prior_events)
        new_events, retired = [], []
        gaps, covered = 0, 0.
        previous = self.last_sample
        try:
            for frame, boxes in zip(frames, predictions):
                stamp = frame['pts_s']
                if previous is not None:
                    interval = stamp - previous
                    if interval > MAX_FRAME_GAP:
                        tracker.finalize()
                        new_events.extend(tracker.events[old_count:])
                        retired.extend(tracker.events)
                        tracker = CameraTracker(self.config, SAMPLED_FPS)
                        old_count = 0
                        gaps += 1
                    else:
                        covered += interval
                # Track IDs can restart within one segment; isolate the crop paths.
                tracker.update(frame, boxes, folder / str(gaps))
                previous = stamp
            tracker.finalize()
            new_events.extend(tracker.events[old_count:])
        except Exception as exc:
            # reset() will discard associations and retire only pre-segment speeds.
            self.tracker.events = prior_events
            raise SegmentError('Tracking failed for this segment') from exc
        self.tracker = tracker
        self.retire(retired)
        self.gaps += gaps
        self.seconds += covered
        self.last_sample = previous
        return new_events

    def process(self, segment, out, detector, reviewer, batch_size, stopped, publish):
        identity = (segment['epoch'], segment['sequence'])
        if self.sequence is not None and identity <= self.sequence:
            return
        previous = self.sequence
        self.sequence = identity
        digest = hashlib.blake2b(segment['data'], digest_size=16).digest()
        if digest in self.digests:
            return
        self.digests.append(digest)
        frames, first, last = decode_segment(segment, self.config)
        contiguous = (previous == (identity[0], identity[1] - 1) and not segment['discontinuity']
                      and self.last_raw is not None and 0 < first - self.last_raw <= MAX_FRAME_GAP)
        if not contiguous:
            self.reset()
        if self.last_sample is not None:
            # Adjacent fragments can contain different frames in the same sampling slot.
            previous_slot = math.floor((self.last_sample + 1e-6) * SAMPLED_FPS)
            frames = [f for f in frames if math.floor((f['pts_s'] + 1e-6) * SAMPLED_FPS) > previous_slot]
        if not frames:
            self.last_raw = last
            return
        predictions = []
        for i in range(0, len(frames), batch_size):
            if stopped():
                raise StopProcessing()
            batch = frames[i:i + batch_size]
            try:
                boxes = detector.predict_frames(batch)
                if len(boxes) != len(batch):
                    raise RemoteServiceError('Response was missing one or more frame results')
                predictions.extend(boxes)
            except RemoteServiceError as exc:
                # remote.py limits these messages to known contract, status and transport details.
                raise SegmentError(f'YOLO: {exc}') from exc
            except (cv2.error, ValueError) as exc:
                raise SegmentError('YOLO: invalid frame input or local image encoding failed') from exc
            except MemoryError as exc:
                raise SegmentError('YOLO: container could not allocate memory for this batch') from exc
            except Exception as exc:
                raise SegmentError('YOLO: unexpected detector client failure') from exc

        with TemporaryDirectory(dir=out) as temporary:
            new_events = self.track_segment(frames, predictions, Path(temporary))
            self.last_raw = last
            self.frames += len(frames)
            self.count += len(new_events)
            self.completed += 1
            self.compact(self.last_sample)
            self.updated_at = utc()
            self.received_at = segment['received_utc']
            self.delay = round(max(0., time.monotonic() - segment['received_monotonic']), 3)
            self.error = None
            try:
                if save_preview(out / 'previews', self.config['key'], frames[-1]['image']):
                    self.preview_at = self.updated_at
            except (OSError, cv2.error):
                pass
            if self.config['kind'] != 'freeway':
                publish()
                return
            self.types['pending'] += len(new_events)
            publish()
            service_failed = False
            for event in new_events:
                label = 'unknown'
                if event.get('crop') and not service_failed and not stopped():
                    try:
                        label = reviewer.classify(Path(event['crop']).read_bytes())['gemma_class']
                        self.reviews += 1
                    except Exception:
                        service_failed = True
                        self.error = 'Gemma review unavailable for this segment'
                self.types['pending'] -= 1
                self.types[label] += 1
            if new_events:
                publish()


def run_live(cameras, seconds, out, settings, cancel, publish):
    """Acquire concurrently, infer serially and publish cumulative observed crossings."""
    cameras = [c for c in cameras if c.get('live_enabled', True)]
    if not cameras or settings.missing(include_gemma=False):
        raise ValueError('Live processing requires an enabled camera and a configured YOLO service')
    start = time.monotonic()
    deadline = None if seconds is None else start + seconds
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    states = [LiveCamera(camera) for camera in cameras]

    def request_timeout():
        if cancel.is_set():
            return 0
        return 15 if deadline is None else min(15, deadline - time.monotonic())

    def wait_retry(delay):
        return (deadline is None or time.monotonic() + delay < deadline) and not cancel.wait(delay)

    # Busy/gateway replies get one serial retry, allowing the documented 5 s model-busy delay.
    # A long wait must not consume another camera's observation window.
    detector = YoloClient(settings, transport=partial(request_json, timeout=request_timeout, attempts=2,
                                                     max_retry_wait=5, wait_retry=wait_retry))
    reviewer = GemmaClient(settings, transport=partial(request_json, timeout=request_timeout, attempts=1))
    stop_sources = threading.Event()
    last_publish = None

    def stopped():
        return cancel.is_set() or (deadline is not None and time.monotonic() >= deadline)

    def emit(phase='live'):
        nonlocal last_publish
        last_publish = time.monotonic()
        elapsed = max(last_publish - start, .001)
        frames, reviews = sum(s.frames for s in states), sum(s.reviews for s in states)
        snapshot = dict(phase=phase, analysis_performed=bool(frames), elapsed_seconds=round(elapsed, 3),
                        sampled_fps=SAMPLED_FPS, frames=frames, reviews=reviews,
                        frames_per_minute=round(60 * frames / elapsed, 2),
                        reviews_per_minute=round(60 * reviews / elapsed, 2),
                        gemma_model=settings.gemma_model if any(s.config['kind'] == 'freeway' for s in states) else None,
                        gpu_memory_gib=None, accuracy_evaluated=False, updated_at=utc(),
                        cameras={s.config['key']: s.snapshot() for s in states})
        publish(snapshot)
        return snapshot

    emit('starting')
    retry_catalog = 0.
    try:
        while not stopped():
            if any(s.source is None for s in states) and time.monotonic() >= retry_catalog:
                try:
                    catalog = json.loads(fetch(CATALOG, max_time=5, retry_max_time=2))['data']
                except Exception:
                    catalog = []
                for state in states:
                    if state.source is None:
                        try:
                            row = select_camera(catalog, state.config['id'])
                            state.source = LiveSource(row, stop_sources).start()
                            state.error = None
                        except Exception:
                            state.error = 'Camera unavailable in CHART catalog'
                retry_catalog = time.monotonic() + 30
            worked = False
            for state in states:
                if stopped():
                    break
                segment = state.source.take(timeout=0) if state.source else None
                if segment is None:
                    continue
                worked = True
                try:
                    state.process(segment, out, detector, reviewer, settings.yolo_batch, stopped, emit)
                except StopProcessing:
                    break
                except SegmentError as exc:
                    state.reset()
                    state.rejected += 1
                    state.error = str(exc)
                    state.last_failure, state.last_failure_at = state.error, utc()
                    emit()
            if time.monotonic() - last_publish >= 1.:
                emit()
            if not worked and not stopped():
                cancel.wait(.15)
    finally:
        stop_sources.set()
        for state in states:
            if state.source is not None:
                state.source.close()
    return emit('stopped' if cancel.is_set() else 'complete')
