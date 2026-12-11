"""Check that deployment readiness and privileged controls never fabricate results."""
import json
from pathlib import Path
import sys
import threading
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib import error, request

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import Backend, NotReady, authorize_site_token
from app import SiteHandler, ThreadingHTTPServer


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.backend = Backend(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_unconfigured_run_is_blocked_without_zero_vehicle_result(self):
        with self.assertRaises(NotReady):
            self.backend.start({'mode': 'analysis', 'seconds': 10})
        status = self.backend.status()
        self.assertIsNone(status['job'])
        self.assertEqual(status['analysis_state'], 'waiting_for_services')
        self.assertIsNone(status['gpu_memory_gib'])

    def test_secret_stays_out_of_status_and_persistent_files(self):
        self.backend.configure({'gemma_key': 'test-private-key'})
        self.assertNotIn('test-private-key', json.dumps(self.backend.status()))
        self.assertTrue(self.backend.status()['integrations']['gemma']['configured'])
        self.assertFalse(self.backend.status()['integrations']['gemma']['verified'])
        for file in Path(self.temp.name).rglob('*'):
            if file.is_file(): self.assertNotIn(b'test-private-key', file.read_bytes())

    def test_missing_gemma_does_not_block_intersection_only_run(self):
        self.backend.configure({'yolo_url': 'https://yolo.cerra.cloud/detect', 'yolo_key': 'test-key', 'yolo_protocol': 'mdot-yolo-v1'})
        with patch('backend.run') as run:
            self.backend.start({'mode': 'analysis', 'seconds': 10, 'cameras': ['md193_md586']})
            self.backend.thread.join(2)
            run.assert_called_once()
        self.assertEqual(self.backend.status()['job']['state'], 'completed')

    def test_failed_source_is_reported_without_raw_error(self):
        with patch('backend.capture_probe', side_effect=RuntimeError('sensitive upstream value')):
            self.backend.start({'mode': 'capture_probe', 'seconds': 10, 'cameras': ['i95_403028']})
            self.backend.thread.join(2)
        status = self.backend.status()
        self.assertEqual(status['job']['state'], 'failed')
        self.assertIsNone(status['job']['result'])
        self.assertNotIn('sensitive upstream value', json.dumps(status))

    def test_capture_probe_limits(self):
        for fields in ({'mode': 'capture_probe', 'seconds': 60, 'cameras': ['i95_403028']},
                       {'mode': 'capture_probe', 'seconds': 10},
                       {'mode': 'analysis', 'seconds': 10000},
                       {'mode': 'analysis', 'seconds': 10, 'cameras': ['i495_md97']}):
            with self.subTest(fields=fields), self.assertRaises(ValueError): self.backend.start(fields)

    def test_no_token_and_wrong_site_are_denied(self):
        self.assertFalse(authorize_site_token(None))
        self.assertFalse(authorize_site_token('Bearer fake'))
        class Result:
            returncode = 0
            stdout = '{"data":{"session":{"authenticated":true,"siteId":"other-site","scopes":["deploy"]}}}\n200'
        with patch('backend.subprocess.run', return_value=Result()) as run:
            self.assertFalse(authorize_site_token('Bearer cerra_' + 'a' * 32))
            args, kwargs = run.call_args
            self.assertNotIn('cerra_' + 'a' * 32, ' '.join(args[0]))
            self.assertIn('cerra_' + 'a' * 32, kwargs['input'])

    def test_application_envelope_requires_verified_control_token(self):
        token = 'cerra_' + 'a' * 32
        with ThreadingHTTPServer(('127.0.0.1', 0), SiteHandler) as server:
            server.backend = self.backend
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            url = f'http://127.0.0.1:{server.server_port}/api/admin/configure'
            try:
                with patch('app.authorize_site_token', side_effect=lambda header: header == 'Bearer ' + token):
                    req = request.Request(url, data=b'{"gemma_key":"test-private-key"}', headers={
                        'Content-Type': 'application/json', 'X-Cerra-User-Id': 'owner'})
                    with self.assertRaises(error.HTTPError) as exc:
                        request.urlopen(req)
                    self.assertEqual(exc.exception.code, 403)
                    req = request.Request(url, data=json.dumps({'auth': {'site_token': token},
                        'payload': {'gemma_key': 'test-private-key'}}).encode(),
                        headers={'Content-Type': 'application/json'})
                    with request.urlopen(req) as response:
                        body = response.read().decode()
                    self.assertNotIn('test-private-key', body)
                    self.assertTrue(json.loads(body)['integrations']['gemma']['configured'])
            finally:
                server.shutdown()
                worker.join(2)


if __name__ == '__main__':
    unittest.main()
