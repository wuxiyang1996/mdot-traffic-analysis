import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from webcam_site import configure_container as cli


class LiveCliTests(unittest.TestCase):
    def invoke(self, args, responses):
        output = io.StringIO()
        with patch.object(sys, 'argv', ['configure_container.py', *args]), \
                patch.object(cli.getpass, 'getpass', return_value='test-site-token'), \
                patch.object(cli, 'container_json', side_effect=responses) as send, \
                redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.send = send
            cli.main()
        return output.getvalue()

    def requests(self):
        result = []
        for call in self.send.call_args_list:
            req = call.args[0]
            body = json.loads(req.data)['payload'] if req.data else None
            result.append((req.get_method(), req.full_url, body))
        return result

    def test_live_starts_once_and_returns_status_url(self):
        cases = [
            (['--live'], {'mode': 'live', 'seconds': 120}),
            (['--live', 'cam1'], {'mode': 'live', 'seconds': 120, 'cameras': ['cam1']}),
            (['--live', 'cam1', 'cam2', '--seconds', '75'],
             {'mode': 'live', 'seconds': 75, 'cameras': ['cam1', 'cam2']}),
            (['--until-stopped', '--live', 'cam1'],
             {'mode': 'live', 'seconds': None, 'cameras': ['cam1']}),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                output = self.invoke(args, [{'id': 'job-test', 'mode': 'live'}])
                self.assertEqual(self.requests(), [('POST', cli.BASE + '/api/admin/runs', expected)])
                self.assertEqual(json.loads(output), {
                    'started_job': 'job-test', 'mode': 'live', 'status_url': cli.BASE + '/api/status'})

    def test_stop_checks_state_and_guards_cancel_with_the_observed_job_id(self):
        status = {'job': {'mode': 'live', 'state': 'running', 'id': 'job-current'}}
        result = self.invoke(['--stop-live'], [status, {'stopping': True}])
        self.assertEqual(self.requests(), [
            ('GET', cli.BASE + '/api/status', None),
            ('POST', cli.BASE + '/api/admin/cancel', {'job_id': 'job-current'}),
        ])
        self.assertTrue(json.loads(result)['stopping'])

    def test_stop_leaves_missing_finished_or_non_live_job_alone(self):
        for job in (None, {'mode': 'live', 'state': 'running'},
                    {'mode': 'analysis', 'state': 'running', 'id': 'job-other'},
                    {'mode': 'live', 'state': 'completed', 'id': 'job-old'}):
            with self.subTest(job=job):
                with self.assertRaisesRegex(SystemExit, 'No active live job'):
                    self.invoke(['--stop-live'], [{'job': job}])
                self.assertEqual(self.requests(), [('GET', cli.BASE + '/api/status', None)])

    def test_rejects_conflicting_operations_and_invalid_live_durations(self):
        cases = [
            ['--until-stopped'], ['--live', '--seconds', '5', '--until-stopped'],
            ['--live', '--seconds', '0'], ['--live', '--stop-live'],
            ['--live', '--capture-smoke', 'cam1'], ['--live', '--run', 'cam1'],
            ['--run', 'cam1', '--until-stopped'],
        ]
        for args in cases:
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as caught:
                    self.invoke(args, [])
                self.assertEqual(caught.exception.code, 2)
                self.send.assert_not_called()

    def test_existing_short_runs_keep_their_duration_and_status_poll(self):
        for args, mode, seconds in [(['--run', 'cam1'], 'analysis', 30),
                                    (['--capture-smoke', 'cam1'], 'capture_probe', 10)]:
            with self.subTest(args=args):
                job = {'id': 'job-short', 'mode': mode}
                self.invoke(args, [job, {'job': dict(job, state='completed')}])
                self.assertEqual(self.requests(), [
                    ('POST', cli.BASE + '/api/admin/runs',
                     {'mode': mode, 'seconds': seconds, 'cameras': ['cam1']}),
                    ('GET', cli.BASE + '/api/status', None),
                ])


if __name__ == '__main__':
    unittest.main()
