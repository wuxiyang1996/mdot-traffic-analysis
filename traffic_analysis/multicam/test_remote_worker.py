"""Exercise CPU decoding, cross-frame counting and remote-review routing together."""
import base64
from fractions import Fraction
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import av
import numpy as np

from .remote import ModelSettings, YoloClient
from .remote_worker import run


class RemoteWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = io.BytesIO()
        with av.open(data, mode='w', format='mpegts') as writer:
            stream = writer.add_stream('libx264', rate=10)
            stream.width = 640; stream.height = 480; stream.pix_fmt = 'yuv420p'
            for index in range(30):
                frame = av.VideoFrame.from_ndarray(np.full((480, 640, 3), 128, np.uint8), format='rgb24')
                frame.pts = index; frame.time_base = Fraction(1, 10)
                for packet in stream.encode(frame): writer.mux(packet)
            for packet in stream.encode(): writer.mux(packet)
        cls.segment = data.getvalue()

    def exercise(self, kind):
        camera = {'key': 'camera', 'id': 'camera-id', 'name': 'camera', 'kind': kind,
                  'width': 640, 'height': 480,
                  'gate': {'x': [100, 400], 'y': 300, 'direction': 1},
                  'polygon': [[100, 200], [300, 200], [300, 400], [100, 400]]}
        settings = ModelSettings(gemma_key='test-key' if kind == 'freeway' else '',
                                 gemma_model='gemma4-12b-bf16',
                                 yolo_transport='jpeg90' if kind == 'freeway' else 'png',
                                 yolo_key='test-key', yolo_url='https://yolo.cerra.cloud/detect',
                                 yolo_protocol='mdot-yolo-v1', yolo_batch=16)
        def capture(camera, seconds, folder, catalog, callback):
            callback({'camera_id': camera['id'], 'sequence': 1, 'data': self.segment,
                      'received_monotonic': time.perf_counter()})
        uploaded_sizes = []
        first_pts = None

        def service(url, key, body):
            nonlocal first_pts
            result = []
            for frame in body['frames']:
                uploaded_sizes.append(len(base64.b64decode(frame['image_base64'])))
                if first_pts is None:
                    first_pts = frame['pts_s']
                t = frame['pts_s'] - first_pts
                x, y = (220, 275 + 20 * t) if kind == 'freeway' else (80 + 20 * t, 250)
                result.append({'frame_id': frame['frame_id'], 'width': 640, 'height': 480,
                               'detections': [{'xyxy': [x - 10, y - 25, x + 10, y],
                                               'confidence': .9, 'class_id': 2}]})
            return {'model': 'yolo11s', 'coordinate_space': 'original_pixels', 'results': result}

        def detector(settings, **kwargs):
            return YoloClient(settings, transport=service, **kwargs)
        updates = []
        with TemporaryDirectory() as tmp, patch('traffic_analysis.multicam.remote_worker.fetch', return_value=json.dumps({'data': [camera]}).encode()), \
             patch('traffic_analysis.multicam.remote_worker.capture', side_effect=capture), \
             patch('traffic_analysis.multicam.remote_worker.quality', return_value={'status': 'usable'}), \
             patch('traffic_analysis.multicam.remote_worker.YoloClient', side_effect=detector), \
             patch('traffic_analysis.multicam.remote_worker.GemmaClient') as gemma:
            gemma.return_value.classify.return_value = {'gemma_class': 'passenger_vehicle', 'response_s': .1}
            result = run([camera], 10, Path(tmp), settings, threading.Event(), updates.append)
            self.assertEqual(result['phase'], 'complete')
            self.assertEqual(result['gemma_model'], 'gemma4-12b-bf16' if kind == 'freeway' else None)
            self.assertEqual(result['cameras']['camera']['count'], 1)
            self.assertGreaterEqual(result['frames'], 25)
            self.assertEqual(result['yolo_batch_limit'], 16)
            self.assertEqual(result['yolo_transport'], settings.yolo_transport)
            self.assertGreater(result['yolo_image_payload_bytes'], 0)
            self.assertEqual(result['yolo_image_payload_bytes'], sum(uploaded_sizes))
            self.assertEqual(result['yolo_batch_sizes'], {16: 1, 14: 1})
            self.assertEqual(result['detector_response']['n'], sum(result['yolo_batch_sizes'].values()))
            self.assertIsNone(result['gpu_memory_gib'])
            self.assertEqual(gemma.return_value.classify.call_count, 1 if kind == 'freeway' else 0)
            self.assertEqual(result['reviews'], 1 if kind == 'freeway' else 0)

    def test_freeway_crossing_is_reviewed_once(self):
        self.exercise('freeway')

    def test_intersection_entry_does_not_invoke_gemma(self):
        self.exercise('intersection')


if __name__ == '__main__':
    unittest.main()
