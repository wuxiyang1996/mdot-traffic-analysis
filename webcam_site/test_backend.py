"""Check that deployment readiness and privileged controls never fabricate results."""
import io
import json
import os
from pathlib import Path
import sys
import threading
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib import error, request
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import Backend, Busy, NotReady, authorize_site_token
from app import SiteHandler, ThreadingHTTPServer
import configure_container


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
        self.assertIn('yolo_key', status['missing'])
        self.assertNotIn('yolo_endpoint', status['missing'])
        self.assertIsNone(status['gpu_memory_gib'])

    def test_secret_stays_out_of_status_and_persistent_files(self):
        self.backend.configure({'gemma_key': 'test-private-key'})
        self.assertNotIn('test-private-key', json.dumps(self.backend.status()))
        self.assertTrue(self.backend.status()['integrations']['gemma']['configured'])
        self.assertFalse(self.backend.status()['integrations']['gemma']['verified'])
        for file in Path(self.temp.name).rglob('*'):
            if file.is_file(): self.assertNotIn(b'test-private-key', file.read_bytes())

    def test_switch_model_keeps_credentials_and_invalidates_only_its_probe(self):
        with patch.dict(os.environ, {'GEMMA_MODEL': 'gemma4-12b-bf16', 'GEMMA_API_KEY': 'test-key'}):
            backend = Backend(self.temp.name)
        with patch('backend.GemmaClient') as client:
            client.return_value.usage.return_value = {'daily_limit': 0}
            client.return_value.classify.return_value = {'gemma_class': 'truck'}
            backend.probe_gemma('aW1hZ2U=')
        gemma = backend.configure({'yolo_batch': 4})['integrations']['gemma']
        self.assertTrue(gemma['image_verified'])
        self.assertEqual(gemma['model'], 'gemma4-12b-bf16')
        gemma = backend.configure({'gemma_model': 'gemma4-12b'})['integrations']['gemma']
        self.assertTrue(gemma['configured'])
        self.assertEqual(gemma['model'], 'gemma4-12b')
        self.assertFalse(gemma['image_verified'])

    def test_bundle_refresh_preserves_alias_and_cli_can_change_it(self):
        self.backend.configure({'gemma_model': 'gemma4-12b-bf16'})
        bundle_path = Path(self.temp.name) / 'fixture.zip'
        with ZipFile(bundle_path, 'w') as bundle:
            bundle.writestr('access.json', json.dumps({'base_url': 'https://gemma.cerra.cloud/v1',
                            'model': 'gemma4-12b', 'api_key': 'test-key'}))

        def handle_request(req, timeout):
            if req.full_url.endswith('/configure'):
                response = self.backend.configure(json.loads(req.data)['payload'])
            else:
                self.assertTrue(req.full_url.endswith('/probe-gemma'))
                response = {'ok': True}
            return io.BytesIO(json.dumps(response).encode())

        with patch.object(configure_container.getpass, 'getpass', return_value='test-token'), \
             patch.object(configure_container.request, 'build_opener') as opener, \
             patch('sys.stdout', new_callable=io.StringIO):
            opener.return_value.open.side_effect = handle_request
            with patch.object(sys, 'argv', ['configure_container.py', '--gemma-bundle', str(bundle_path)]):
                configure_container.main()
            self.assertEqual(self.backend.settings.gemma_model, 'gemma4-12b-bf16')
            with patch.object(sys, 'argv', ['configure_container.py', '--gemma-model', 'gemma4-12b']):
                configure_container.main()
            self.assertEqual(self.backend.settings.gemma_model, 'gemma4-12b')
            self.assertEqual(self.backend.settings.gemma_key, 'test-key')

    def test_yolo_access_then_change_batch_without_resending_key(self):
        path = Path(self.temp.name) / 'access.json'
        path.write_text(json.dumps({'base_url': 'https://yolo.cerra.cloud/v1', 'api_key': 'test-yolo'}))
        requests = []

        def configure(req, timeout):
            payload = json.loads(req.data)['payload']
            requests.append(payload)
            return io.BytesIO(json.dumps(self.backend.configure(payload)).encode())

        with patch.object(configure_container.getpass, 'getpass', return_value='test-site'), \
             patch.object(configure_container.request, 'build_opener') as opener, \
             patch('sys.stdout', new_callable=io.StringIO):
            opener.return_value.open.side_effect = configure
            for args in (['--yolo-access', str(path)], ['--yolo-batch', '16'], ['--yolo-transport', 'jpeg90']):
                with patch.object(sys, 'argv', ['configure_container.py', *args]):
                    configure_container.main()
        self.assertEqual(requests[1], {'yolo_batch': 16})
        self.assertEqual(requests[2], {'yolo_transport': 'jpeg90'})
        self.assertEqual(self.backend.status()['integrations']['yolo']['transport'], 'jpeg90')
        self.assertEqual(self.backend.settings.yolo_key, 'test-yolo')
        self.assertEqual(self.backend.settings.yolo_batch, 16)
        self.assertEqual(self.backend.settings.yolo_url, 'https://yolo.cerra.cloud/v1/detect')

    def test_missing_gemma_does_not_block_intersection_only_run(self):
        self.backend.configure({'yolo_url': 'https://yolo.cerra.cloud/detect', 'yolo_key': 'test-key', 'yolo_protocol': 'mdot-yolo-v1'})
        with patch('backend.run') as run:
            self.backend.start({'mode': 'analysis', 'seconds': 10, 'cameras': ['md193_md586']})
            self.backend.thread.join(2)
            run.assert_called_once()
        self.assertEqual(self.backend.status()['job']['state'], 'completed')

    def test_status_poll_recovers_without_resubmitting_job(self):
        status = configure_container.BASE + '/api/status'
        for code, connection_error in ((502, error.URLError('temporary DNS failure')),
                                       (503, TimeoutError()), (504, ConnectionResetError())):
            with self.subTest(code=code):
                responses = [io.BytesIO(b'{"id":"job-1","mode":"analysis"}'),
                             error.HTTPError(status, code, 'gateway', {}, io.BytesIO()), connection_error,
                             io.BytesIO(b'{"job":{"id":"job-1","state":"completed"}}')]
                with patch.object(configure_container.getpass, 'getpass', return_value='test-token'), \
                     patch.object(configure_container.request, 'build_opener') as opener, \
                     patch.object(configure_container.time, 'sleep') as sleep, \
                     patch.object(sys, 'argv', ['configure_container.py', '--run', 'i95_403028']), \
                     patch('sys.stdout', new_callable=io.StringIO):
                    http = opener.return_value.open
                    http.side_effect = responses
                    configure_container.main()
                self.assertEqual([c.args[0].get_method() for c in http.call_args_list], ['POST', 'GET', 'GET', 'GET'])
                self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

    def test_persistent_gateway_error_bounds_status_and_never_replays_mutation(self):
        for url, payload, attempts in (('/api/status', None, 3), ('/api/admin/runs', b'{}', 1)):
            with self.subTest(url=url):
                req = request.Request(configure_container.BASE + url, data=payload)
                failures = [error.HTTPError(req.full_url, 502, 'gateway', {}, io.BytesIO()) for _ in range(attempts)]
                with patch.object(configure_container.request, 'build_opener') as opener, \
                     patch.object(configure_container.time, 'sleep') as sleep, self.assertRaises(error.HTTPError) as caught:
                    opener.return_value.open.side_effect = failures
                    configure_container.container_json(req)
                self.assertEqual(caught.exception.code, 502)
                self.assertEqual(opener.return_value.open.call_count, attempts)
                self.assertEqual(sleep.call_count, attempts - 1)

    def test_published_live_counts_preview_and_guarded_stop(self):
        self.backend.configure({'yolo_key': 'test-key'})
        first_result = threading.Event()
        camera = 'md193_md586'

        def live(cameras, seconds, out, settings, cancel, publish):
            self.assertIsNone(seconds)
            (out / 'previews').mkdir()
            (out / 'previews' / (camera + '.jpg')).write_bytes(b'jpeg-fixture')
            result = {'frames': 17, 'cameras': {camera: {'count': 2}}}
            publish({**result, 'phase': 'live'})
            first_result.set()
            cancel.wait(8)
            publish({**result, 'phase': 'stopped'})

        with patch('backend.run_live', side_effect=live):
            job = self.backend.start({'mode': 'live', 'seconds': None, 'cameras': [camera]})
            try:
                self.assertTrue(first_result.wait(3))
                status = self.backend.status()
                self.assertEqual(status['job']['state'], 'running')
                self.assertEqual(status['job']['result']['cameras'][camera]['count'], 2)
                self.assertTrue(status['integrations']['yolo']['verified'])
                self.assertEqual(self.backend.preview(job['id'], camera), b'jpeg-fixture')
                for job_id, key in ((job['id'], 'i495_md97'), (job['id'], 'i95_403028'),
                                    ('different-job', camera), (job['id'], '../state.json')):
                    self.assertIsNone(self.backend.preview(job_id, key))
                with self.assertRaises(Busy):
                    self.backend.stop('another-job')
                self.assertFalse(self.backend.cancel.is_set())
                with self.assertRaises(Busy):
                    self.backend.start({'mode': 'live', 'cameras': [camera]})
            finally:
                self.backend.stop(job['id'])
                self.backend.thread.join(3)
        recovered = Backend(self.temp.name).status()['job']
        self.assertEqual(recovered['state'], 'cancelled')
        self.assertEqual(recovered['result']['cameras'][camera]['count'], 2)

    def test_no_usable_live_segment_is_failed_and_count_is_unknown(self):
        self.backend.configure({'yolo_key': 'test-key'})

        def no_source(cameras, seconds, out, settings, cancel, publish):
            self.assertEqual(seconds, 120)
            publish({'phase': 'complete', 'frames': 0,
                     'cameras': {c['key']: {'count': None} for c in cameras}})

        with patch('backend.run_live', side_effect=no_source):
            self.backend.start({'mode': 'live', 'cameras': ['md193_md586']})
            self.backend.thread.join(2)
        job = self.backend.status()['job']
        self.assertEqual(job['state'], 'failed')
        self.assertIsNone(job['result']['cameras']['md193_md586']['count'])
        for invalid in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                self.backend.start({'mode': 'live', 'seconds': invalid, 'cameras': ['md193_md586']})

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

    def test_snapshot_receipt_and_bytes_travel_together_through_json_gateway(self):
        stamp = '2026-12-11T19:00:00Z'
        ready = {'received_at': stamp, 'age_s': 3.0, 'status': 'ready', 'retry_after_s': 17}
        loading = {'received_at': None, 'age_s': None, 'status': 'loading', 'retry_after_s': 2}
        with ThreadingHTTPServer(('127.0.0.1', 0), SiteHandler) as server:
            server.backend = self.backend
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            url = f'http://127.0.0.1:{server.server_port}/api/camera-snapshot/i95_403028'
            try:
                with patch.object(self.backend.snapshots, 'get', side_effect=[
                        (None, loading), (b'jpeg', dict(ready)), (b'jpeg', dict(ready))]):
                    for suffix, status, content in (('', 'loading', None), ('', 'ready', 'anBlZw=='),
                                                    ('?since=' + stamp, 'ready', None)):
                        with request.urlopen(url + suffix) as response:
                            self.assertEqual(response.headers.get_content_type(), 'application/json')
                            value = json.load(response)
                        self.assertEqual(value['status'], status)
                        self.assertEqual(value['image_base64'], content)
                        if status == 'ready':
                            self.assertEqual(value['received_at'], stamp)
                self.assertIsNone(self.backend.status()['job'])
            finally:
                server.shutdown()
                worker.join(2)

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

    def test_public_continuation_only_routes_an_exact_round_id_from_workspace(self):
        job_id = 'job-00000000-0000-4000-8000-000000000000'
        with ThreadingHTTPServer(('127.0.0.1', 0), SiteHandler) as server:
            server.backend = self.backend
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            origin = f'http://127.0.0.1:{server.server_port}'
            try:
                with patch.object(self.backend, 'continue_live', return_value={'id': 'successor'}) as resume:
                    for posted_origin, payload, expected in (
                            ('https://unrelated.example', {'job_id': job_id}, 403),
                            (origin, {'job_id': job_id, 'seconds': 600}, 400),
                            (origin, {'job_id': 'missing'}, 400),
                            (origin, {'job_id': job_id}, 202)):
                        req = request.Request(origin + '/api/live/continue', data=json.dumps(payload).encode(),
                                              headers={'Content-Type': 'application/json', 'Origin': posted_origin})
                        if expected == 202:
                            with request.urlopen(req) as response:
                                self.assertEqual(response.status, 202)
                                self.assertEqual(json.load(response)['id'], 'successor')
                        else:
                            with self.assertRaises(error.HTTPError) as exc:
                                request.urlopen(req)
                            self.assertEqual(exc.exception.code, expected)
                    resume.assert_called_once_with(job_id)
            finally:
                server.shutdown()
                worker.join(2)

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
