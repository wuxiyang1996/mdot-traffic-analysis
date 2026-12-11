"""Live segment tests using real CPU video codecs and deterministic model responses."""
from fractions import Fraction
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

import av
import cv2
import numpy as np

from . import live_worker as live
from .remote import DetectionBoxes, ModelSettings, RemoteServiceError


def camera(key='pilot', kind='freeway'):
    return dict(id=key, key=key, name=key, kind=kind, width=320, height=240,
                gate={'x': [60, 260], 'y': 180, 'direction': 1},
                polygon=[[100, 140], [260, 140], [260, 230], [100, 230]],
                speed={'method': 'vehicle_size_proxy', 'valid_y': [135, 230],
                       'assumed_vehicle_length_m': 4.5, 'source': 'test geometry'})


def segment(start, sequence, *, intensity=145, discontinuity=False, key='pilot', ticks=None):
    data = io.BytesIO()
    with av.open(data, mode='w', format='mpegts') as writer:
        stream = writer.add_stream('libx264', rate=8)
        stream.width, stream.height, stream.pix_fmt = 320, 240, 'yuv420p'
        stream.options = {'bf': '0'}
        for tick in range(start * 8, start * 8 + 8) if ticks is None else ticks:
            shade = intensity(tick) if callable(intensity) else intensity
            pixels = np.full((240, 320, 3), shade, np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
            frame.pts = tick
            frame.time_base = Fraction(1, 8)
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    return dict(camera_id=key, epoch=0, sequence=sequence, data=data.getvalue(), duration_s=1.,
                received_monotonic=time.monotonic(), received_utc='2026-12-11T12:00:00+00:00',
                discontinuity=discontinuity)


def predictions(frames):
    result = []
    for frame in frames:
        stamp = frame['pts_s']
        if frame['camera'] == 'junction':
            x, y = 76 + 20 * stamp, 180
        else:
            x, y = 150, 150 + 20 * stamp
        result.append(DetectionBoxes([[x-12, y-24, x+12, y, .98, 2]]))
    return result


class FakeSource:
    def __init__(self, items):
        self.items = iter(items)
        self.closed = False

    def start(self):
        return self

    def close(self):
        self.closed = True

    def status(self):
        return {'status': 'receiving', 'skipped_segments': 0, 'last_received_at': None}

    def take(self, timeout=0):
        return next(self.items, None)


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = segment(0, 10)
        cls.second = segment(1, 11)
        cls.third = segment(2, 12)

    def test_serial_processing_and_staged_count_review(self):
        cameras = [camera(), camera('junction', 'intersection')]
        sources = {c['key']: FakeSource([dict(s, camera_id=c['id']) for s in [self.first, self.second, self.third]])
                   for c in cameras}
        settings = ModelSettings(yolo_key='test', gemma_key='test', yolo_batch=16)
        cancel = threading.Event()
        updates = []
        calls = []

        def detect(batch):
            calls.append(batch[0]['camera'])
            return predictions(batch)

        def observe(snapshot):
            updates.append(snapshot)
            if all(c['completed_segments'] == 3 for c in snapshot['cameras'].values()):
                cancel.set()

        with TemporaryDirectory() as tmp, patch.object(live, 'fetch', return_value=json.dumps({'data': cameras})), \
             patch.object(live, 'LiveSource', side_effect=lambda row, stop: sources[row['id']]), \
             patch.object(live, 'YoloClient') as yolo, patch.object(live, 'GemmaClient') as gemma:
            yolo.return_value.predict_frames.side_effect = detect
            gemma.return_value.classify.return_value = {'gemma_class': 'passenger_vehicle'}
            result = live.run_live(cameras, 6, Path(tmp), settings, cancel, observe)
            self.assertEqual(result['phase'], 'stopped')
            self.assertEqual(calls, ['pilot', 'junction'] * 3)
            self.assertEqual(result['frames'], 24)
            self.assertGreater(result['frames_per_minute'], 0)
            self.assertTrue(all(src.closed for src in sources.values()))
            self.assertIsNone(updates[0]['cameras']['pilot']['count'])
            self.assertTrue(any(u['cameras']['pilot']['vehicle_types'].get('pending') for u in updates))
            freeway = result['cameras']['pilot']
            self.assertEqual(freeway['count'], 1)
            self.assertEqual(freeway['vehicle_types'], {'passenger_vehicle': 1})
            self.assertEqual(freeway['speed_sample_count'], 1)
            self.assertAlmostEqual(freeway['mean_speed_mph'], 20 / 24 * 4.5 * 2.2369362921, places=2)
            self.assertEqual(freeway['gaps'], 0)
            self.assertEqual(freeway['observed_seconds'], 2.75)
            self.assertEqual(result['cameras']['junction']['count'], 1)
            self.assertIsNone(result['cameras']['junction']['vehicle_types'])
            self.assertEqual(result['reviews'], 1)
            self.assertIsNotNone(freeway['preview_updated_at'])
            self.assertIsNotNone(cv2.imread(str(Path(tmp) / 'previews/pilot.jpg')))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['previews'])

    def test_duplicate_and_gap_do_not_bridge_or_double_count(self):
        state = live.LiveCamera(camera())
        yolo = Mock()
        yolo.predict_frames.side_effect = predictions
        with TemporaryDirectory() as tmp:
            def process(seg):
                state.process(seg, Path(tmp), yolo, Mock(), 16, lambda: False, lambda: None)
            process(self.first)
            process(dict(self.first))
            # Jump over a missing media sequence, just before the gate. Only two
            # observations on the new trajectory precede the crossing.
            process(dict(self.third, sequence=12, discontinuity=True))
            result = state.snapshot()
            self.assertEqual(result['gaps'], 1)
            self.assertEqual(result['count'], 0)
            self.assertEqual(result['observed_seconds'], 1.5)
            self.assertEqual(result['completed_segments'], 2)
            self.assertEqual(yolo.predict_frames.call_count, 2)
            # An unmarked backwards source clock resets again. A freshly encoded
            # segment with distinct bytes is used to distinguish it from a replay.
            process(segment(0, 13, intensity=165))
            self.assertEqual(state.snapshot()['gaps'], 2)

    def test_malformed_feed_and_detector_failures_remain_unobserved(self):
        c = camera()
        bad = segment(0, 7, intensity=0)
        settings = ModelSettings(yolo_key='test', yolo_batch=2)
        source = FakeSource([bad, self.first, self.second])
        cancel = threading.Event()
        updates = []

        def observe(snapshot):
            updates.append(snapshot['cameras']['pilot'])
            if updates[-1]['completed_segments'] == 1:
                cancel.set()

        with TemporaryDirectory() as tmp, patch.object(live, 'fetch', return_value=json.dumps({'data': [c]})), \
             patch.object(live, 'LiveSource', return_value=source), patch.object(live, 'YoloClient') as yolo:
            # Second batch of a valid segment fails. No frames/count from its
            # partially successful first batch contribute to subsequent metrics.
            empty = [DetectionBoxes([]), DetectionBoxes([])]
            yolo.return_value.predict_frames.side_effect = [
                empty, RemoteServiceError('Remote service TLS handshake failed'), empty, empty]
            live.run_live([c], 5, Path(tmp), settings, cancel, observe)
            self.assertTrue(any(s['count'] is None and s['rejected_segments'] == 2 for s in updates))
            self.assertEqual(updates[-1]['count'], 0)
            self.assertEqual(updates[-1]['sampled_frames'], 4)
            self.assertEqual(updates[-1]['rejected_segments'], 2)
            self.assertEqual(updates[-1]['completed_segments'], 1)
            self.assertIsNone(updates[-1]['last_error'])
            self.assertEqual(updates[-1]['last_failure'], 'YOLO: Remote service TLS handshake failed')
            self.assertTrue(updates[-1]['last_failure_at'])
        with self.assertRaisesRegex(live.SegmentError, 'dimensions'):
            live.decode_segment(self.first, dict(c, width=999))

    def test_failed_review_preserves_crossing_and_retires_speed_once(self):
        state = live.LiveCamera(camera())
        yolo, reviewer = Mock(), Mock()
        yolo.predict_frames.side_effect = predictions
        reviewer.classify.side_effect = RuntimeError('offline')
        with TemporaryDirectory() as tmp:
            for seg in (self.first, self.second, self.third):
                state.process(seg, Path(tmp), yolo, reviewer, 16, lambda: False, lambda: None)
            self.assertEqual(state.snapshot()['vehicle_types'], {'unknown': 1})
            self.assertEqual(state.snapshot()['speed_sample_count'], 1)
            self.assertFalse(state.tracker.rows)
            self.assertLessEqual(max(len(t.hits) for t in state.tracker.tracker.active), 2)
            state.reset()
            state.reset()
            self.assertEqual(state.snapshot()['speed_sample_count'], 1)
            self.assertEqual(state.snapshot()['count'], 1)

    def test_in_segment_hole_preserves_both_spans_excludes_unseen_crossing(self):
        # Two stretches of 8 sampled frames each. A second vehicle appears to
        # cross only across the unobserved 1.75 s between these stretches.
        ticks = list(range(16)) + list(range(28, 44))
        feed = segment(0, 1, ticks=ticks, intensity=lambda t: 145 if t < 28 else 180)
        state = live.LiveCamera(camera())
        yolo, gemma = Mock(), Mock()
        shades = []

        def detect(frames):
            batch = []
            for frame in frames:
                t = frame['pts_s']
                first_span = t < 3.5
                moving = 150 + 25 * (t if first_span else t - 3.5)
                stationary = 174 if first_span else 186
                batch.append(DetectionBoxes([[88, moving-24, 112, moving, .98, 2],
                                             [218, stationary-24, 242, stationary, .98, 2]]))
            return batch

        def review(jpeg):
            shades.append(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).mean())
            return {'gemma_class': 'passenger_vehicle'}

        yolo.predict_frames.side_effect = detect
        gemma.classify.side_effect = review
        with TemporaryDirectory() as tmp, patch.object(live, 'save_preview', wraps=live.save_preview) as previews:
            state.process(feed, Path(tmp), yolo, gemma, 6, lambda: False, lambda: None)
            previews.assert_called_once()
        result = state.snapshot()
        self.assertEqual(result['gaps'], 1)
        self.assertEqual(result['sampled_frames'], 16)
        self.assertEqual(result['completed_segments'], 1)
        self.assertEqual(result['count'], 2)
        self.assertEqual(result['speed_sample_count'], 2)
        self.assertEqual(result['vehicle_types'], {'passenger_vehicle': 2})
        self.assertEqual(result['observed_seconds'], 3.5)
        self.assertEqual(len(shades), 2)
        self.assertGreater(shades[1] - shades[0], 25)

    def test_isolated_frames_have_no_measurable_count_or_coverage(self):
        state = live.LiveCamera(camera())
        yolo = Mock()
        yolo.predict_frames.side_effect = predictions
        feed = segment(0, 1, ticks=[0, 8, 16])
        with TemporaryDirectory() as tmp:
            state.process(feed, Path(tmp), yolo, Mock(), 16, lambda: False, lambda: None)
        result = state.snapshot()
        self.assertEqual(result['sampled_frames'], 3)
        self.assertEqual(result['gaps'], 2)
        self.assertEqual(result['observed_seconds'], 0)
        self.assertIsNone(result['count'])
        self.assertIsNone(result['flow_vehicles_per_minute'])

    def test_duplicate_or_backward_pts_within_segment_rejected(self):
        for last_tick in (7, 8):
            with self.subTest(last_tick=last_tick):
                frames = [av.VideoFrame.from_ndarray(np.full((240, 320, 3), 125, np.uint8),
                                                     format='rgb24') for _ in range(2)]
                for frame, stamp in zip(frames, (8, last_tick)):
                    frame.time_base = Fraction(1, 8)
                    frame.pts = stamp
                reader = MagicMock()
                reader.__enter__.return_value.decode.return_value = frames
                with patch.object(live.av, 'open', return_value=reader), self.assertRaisesRegex(
                        live.SegmentError, 'Non-increasing'):
                    live.decode_segment(self.first, camera())


if __name__ == '__main__':
    unittest.main()
