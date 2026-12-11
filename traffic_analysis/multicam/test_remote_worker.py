"""Exercise CPU decoding, cross-frame counting and remote-review routing together."""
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

from .remote import DetectionBoxes, ModelSettings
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
                                 yolo_key='test-key', yolo_url='https://yolo.cerra.cloud/detect',
                                 yolo_protocol='mdot-yolo-v1', yolo_batch=16)
        def capture(camera, seconds, folder, catalog, callback):
            callback({'camera_id': camera['id'], 'sequence': 1, 'data': self.segment,
                      'received_monotonic': time.perf_counter()})
        def predict(frames):
            result = []
            for frame in frames:
                t = frame['t_sec']
                x, y = (220, 275 + 20 * t) if kind == 'freeway' else (80 + 20 * t, 250)
                result.append(DetectionBoxes([[x - 10, y - 25, x + 10, y, .9, 2]]))
            return result
        updates = []
        with TemporaryDirectory() as tmp, patch('traffic_analysis.multicam.remote_worker.fetch', return_value=json.dumps({'data': [camera]}).encode()), \
             patch('traffic_analysis.multicam.remote_worker.capture', side_effect=capture), \
             patch('traffic_analysis.multicam.remote_worker.quality', return_value={'status': 'usable'}), \
             patch('traffic_analysis.multicam.remote_worker.YoloClient') as detector, \
             patch('traffic_analysis.multicam.remote_worker.GemmaClient') as gemma:
            detector.return_value.predict_frames.side_effect = predict
            gemma.return_value.classify.return_value = {'gemma_class': 'passenger_vehicle', 'response_s': .1}
            result = run([camera], 10, Path(tmp), settings, threading.Event(), updates.append)
            self.assertEqual(result['phase'], 'complete')
            self.assertEqual(result['cameras']['camera']['count'], 1)
            self.assertGreaterEqual(result['frames'], 25)
            self.assertIsNone(result['gpu_memory_gib'])
            self.assertEqual(gemma.return_value.classify.call_count, 1 if kind == 'freeway' else 0)
            self.assertEqual(result['reviews'], 1 if kind == 'freeway' else 0)

    def test_freeway_crossing_is_reviewed_once(self):
        self.exercise('freeway')

    def test_intersection_entry_does_not_invoke_gemma(self):
        self.exercise('intersection')


if __name__ == '__main__':
    unittest.main()
