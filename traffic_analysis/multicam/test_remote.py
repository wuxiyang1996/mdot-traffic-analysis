"""Remote inference contract, throttling and credential-handling regression checks."""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import format_datetime
import io
import json
import socket
import ssl
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import cv2
import numpy as np

from . import remote
from .remote import GemmaClient, ModelSettings, RemoteServiceError, YoloClient


class RemoteTests(unittest.TestCase):
    def settings(self):
        return ModelSettings(gemma_key='test-gemma-key', yolo_key='test-yolo-key',
                             yolo_url='https://yolo.cerra.cloud/detect',
                             yolo_protocol='mdot-yolo-v1', yolo_batch=16).validate()

    def frames(self):
        return [{'camera': 'camera', 'frame': i, 'pts_s': 100 + i * .1,
                 'image': np.full((20, 30, 3), i, dtype=np.uint8)} for i in range(2)]

    def response(self, body):
        results = []
        for frame in reversed(body['frames']):
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(frame['image_base64']), np.uint8), cv2.IMREAD_COLOR)
            results.append({'frame_id': frame['frame_id'], 'width': decoded.shape[1], 'height': decoded.shape[0],
                            'detections': [{'xyxy': [1, 2, 10, 15], 'confidence': .9, 'class_id': 2}]})
        return {'model': 'yolo11s', 'coordinate_space': 'original_pixels', 'results': results}

    def test_yolo_preserves_image_and_frame_mapping(self):
        def transport(url, key, body):
            self.assertEqual(body['parameters']['conf'], .10)
            self.assertEqual(body['parameters']['classes'], [2, 3, 5, 7])
            self.assertEqual(body['frames'][1]['pts_s'], 100.1)
            return self.response(body)
        boxes = YoloClient(self.settings(), transport).predict_frames(self.frames())
        self.assertEqual([len(b) for b in boxes], [1, 1])
        self.assertEqual(boxes[0].data.shape, (1, 6))

    def test_yolo_transport_encodes_original_dimensions_and_preserves_crop_source(self):
        frame = self.frames()[0]
        frame['image'] = np.random.default_rng(11).integers(0, 256, (80, 108, 3), dtype=np.uint8)
        source = frame['image'].copy()
        self.assertEqual(self.settings().yolo_transport, 'png')
        for encoding in ('png', 'jpeg90'):
            with self.subTest(encoding=encoding):
                measured = []
                if encoding == 'jpeg90':
                    _, expected = cv2.imencode('.jpg', source, [cv2.IMWRITE_JPEG_QUALITY, 90])
                else:
                    _, expected = cv2.imencode('.png', source)

                def service(url, key, body):
                    item = body['frames'][0]
                    self.assertEqual(item['mime_type'], 'image/jpeg' if encoding == 'jpeg90' else 'image/png')
                    self.assertEqual(base64.b64decode(item['image_base64']), expected.tobytes())
                    return self.response(body)

                settings = replace(self.settings(), yolo_transport=encoding).validate()
                YoloClient(settings, service, measured.append).predict_frames([frame])
                np.testing.assert_array_equal(frame['image'], source)
                self.assertEqual(measured, [expected.nbytes])

    def test_yolo_rejects_missing_duplicate_and_normalized_results(self):
        for kind in ('missing', 'duplicate', 'normalized', 'wrong_size', 'nan'):
            def transport(url, key, body):
                result = self.response(body)
                if kind == 'missing': result['results'].pop()
                if kind == 'duplicate': result['results'][1] = result['results'][0]
                if kind == 'normalized': result['coordinate_space'] = 'normalized'
                if kind == 'wrong_size': result['results'][0]['width'] = 640
                if kind == 'nan': result['results'][0]['detections'][0]['xyxy'][0] = float('nan')
                return result
            with self.subTest(kind=kind), self.assertRaises(RemoteServiceError):
                YoloClient(self.settings(), transport).predict_frames(self.frames())

    def test_unconfigured_yolo_does_not_call_service(self):
        with self.assertRaises(RemoteServiceError):
            YoloClient(ModelSettings(), lambda *args: self.fail('must not call')).predict_frames(self.frames())

    def test_gemma_one_image_and_valid_json_class(self):
        baseline = self.settings()
        self.assertEqual(baseline.gemma_model, 'gemma4-12b')
        for model in ('gemma4-12b', 'gemma4-12b-bf16'):
            with self.subTest(model=model):
                def transport(url, key, body):
                    self.assertEqual(body['model'], model)
                    self.assertEqual(len(body['messages'][0]['content']), 2)
                    self.assertEqual(body['response_format']['type'], 'json_schema')
                    return {'choices': [{'message': {'content': '{"vehicle":"truck"}'}}]}
                settings = replace(baseline, gemma_model=model).validate()
                result = GemmaClient(settings, transport).classify(b'image')
                self.assertEqual(result['model'], model)
                self.assertEqual(result['gemma_class'], 'truck')
                self.assertFalse(result['accuracy_evaluated'])

    def test_gemma_rejects_invalid_class_without_echoing_content(self):
        def transport(*args):
            return {'choices': [{'message': {'content': '{"vehicle":"private-value"}'}}]}
        with self.assertRaises(RemoteServiceError) as exc:
            GemmaClient(self.settings(), transport).classify(b'image')
        self.assertNotIn('private-value', str(exc.exception))

    def test_gemma_serializes_separate_client_instances(self):
        active = maximum = 0
        guard = threading.Lock()
        def transport(*args):
            nonlocal active, maximum
            with guard: active += 1; maximum = max(maximum, active)
            time.sleep(.01)
            with guard: active -= 1
            return {'choices': [{'message': {'content': '{"vehicle":"uncertain"}'}}]}
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: GemmaClient(self.settings(), transport).classify(b'image'), range(4)))
        self.assertEqual(maximum, 1)

    def test_auth_error_not_retried_or_echoed(self):
        failure = HTTPError('https://gemma.cerra.cloud/v1/usage', 401, 'secret in message', {}, io.BytesIO(b'secret in body'))
        with patch.object(remote.HTTP, 'open', side_effect=failure) as call, self.assertRaises(RemoteServiceError) as exc:
            remote.request_json('https://gemma.cerra.cloud/v1/usage', 'test-key')
        self.assertEqual(call.call_count, 1)
        self.assertEqual(str(exc.exception), 'Remote service returned HTTP 401')

    def test_transport_distinguishes_wrapped_errors_without_leaking_details(self):
        for cause, expected in [(ssl.SSLError('private proxy data'), 'TLS handshake'),
                                (ssl.SSLCertVerificationError('private host'), 'certificate validation'),
                                (socket.gaierror('private DNS lookup'), 'DNS lookup'),
                                (TimeoutError('private request'), 'timed out')]:
            with self.subTest(expected=expected), patch.object(remote.HTTP, 'open', side_effect=URLError(cause)), \
                 self.assertRaises(RemoteServiceError) as caught:
                remote.request_json('https://yolo.cerra.cloud/v1/detect', 'test-key')
            self.assertIn(expected, str(caught.exception))
            self.assertNotIn('private', str(caught.exception))

    def test_live_retry_honors_owner_quota_and_cancelled_retry(self):
        url = 'https://yolo.cerra.cloud/v1/detect'
        for reason, wanted_wait in [('daily_quota_exceeded', []), ('model_busy', [5.0])]:
            with self.subTest(reason=reason):
                payload = json.dumps({'error': {'code': reason, 'message': 'private detail'}}).encode()
                failure = HTTPError(url, 429, 'private upstream reason', {'Retry-After': '5'}, io.BytesIO(payload))
                waited = []
                with patch.object(remote.HTTP, 'open', side_effect=failure) as req, self.assertRaises(RemoteServiceError) as caught:
                    remote.request_json(url, 'test-key', attempts=2, max_retry_wait=5,
                                        wait_retry=lambda delay: waited.append(delay) or False)
                self.assertEqual(req.call_count, 1)
                self.assertEqual(waited, wanted_wait)
                self.assertEqual(str(caught.exception), f'Remote service returned HTTP 429 ({reason})')

    def test_ended_round_does_not_start_another_request(self):
        with patch.object(remote.HTTP, 'open') as req, self.assertRaisesRegex(RemoteServiceError, 'window has ended'):
            remote.request_json('https://yolo.cerra.cloud/v1/detect', 'test-key', timeout=lambda: 0)
        req.assert_not_called()

    def test_retry_after_respected(self):
        headers = Message(); headers['Retry-After'] = '2'
        url = 'https://gemma.cerra.cloud/v1/usage'
        for code in (429, 502, 503, 504):
            with self.subTest(code=code):
                failure = HTTPError(url, code, 'busy', headers, io.BytesIO())
                with patch.object(remote.HTTP, 'open', side_effect=[failure, io.BytesIO(b'{"daily_limit":0}')]), \
                     patch.object(remote.time, 'sleep') as sleep:
                    result = remote.request_json(url, 'test-key')
                sleep.assert_called_once_with(2)
                self.assertEqual(result['daily_limit'], 0)

    def test_persistent_gateway_error_ends_inference_after_three_attempts(self):
        url = 'https://yolo.cerra.cloud/v1/detect'
        errors = [HTTPError(url, 502, 'upstream detail', {}, io.BytesIO()) for _ in range(3)]
        with patch.object(remote.HTTP, 'open', side_effect=errors) as call, \
             patch.object(remote.time, 'sleep') as sleep, self.assertRaises(RemoteServiceError) as caught:
            remote.request_json(url, 'test-key', {'frames': []})
        self.assertEqual(str(caught.exception), 'Remote service returned HTTP 502')
        self.assertEqual(call.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

    def test_long_retry_after_date_does_not_retry_early(self):
        headers = Message(); headers['Retry-After'] = format_datetime(datetime.now(timezone.utc) + timedelta(minutes=5))
        failure = HTTPError('https://gemma.cerra.cloud/v1/usage', 503, 'busy', headers, io.BytesIO())
        with patch.object(remote.HTTP, 'open', side_effect=failure) as call, patch.object(remote.time, 'sleep') as sleep, self.assertRaises(RemoteServiceError):
            remote.request_json('https://gemma.cerra.cloud/v1/usage', 'test-key')
        self.assertEqual(call.call_count, 1); sleep.assert_not_called()

    def test_endpoint_allowlist_and_no_secret_repr(self):
        with self.assertRaises(ValueError):
            replace(self.settings(), yolo_transport='jpeg0').validate()
        with self.assertRaises(ValueError):
            replace(self.settings(), gemma_model='unavailable-model').validate()
        for url in ('http://gemma.cerra.cloud', 'https://example.org', 'https://gemma.cerra.cloud@evil.org', 'https://gemma.cerra.cloud/?key=x', 'https://127.0.0.1'):
            with self.subTest(url=url), self.assertRaises(ValueError): remote.cerra_url(url)
        self.assertNotIn('test-gemma-key', repr(self.settings()))


if __name__ == '__main__':
    unittest.main()
