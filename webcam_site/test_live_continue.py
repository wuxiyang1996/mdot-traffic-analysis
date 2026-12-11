"""Exercise public round continuation, operator snapshots and persistent recovery."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import Backend, Busy, NotReady

CAMERAS = ['md193_md586', 'md355_cedar']


def result(counts):
    return {'phase': 'complete', 'frames': 4, 'cameras': {
        key: {'count': value} for key, value in zip(CAMERAS, counts)}}


class ContinueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Backend(self.tmp.name)
        self.store.configure({'yolo_key': 'private-first-key', 'yolo_batch': 4, 'yolo_transport': 'jpeg90'})

    def complete(self, counts=(3, None), **options):
        def fake(cameras, seconds, out, settings, cancel, publish):
            publish(result(counts))
        with patch('backend.run_live', side_effect=fake):
            job = self.store.start({'mode': 'live', 'cameras': CAMERAS, **options})
            self.store.thread.join(2)
        return self.store.status()['job']

    def test_concurrent_continue_and_historical_counts_across_three_rounds(self):
        first = self.complete()
        self.assertEqual(first['requested_seconds'], 120)
        self.assertEqual(first['live_session']['prior_counts'], dict.fromkeys(CAMERAS))
        self.store.configure({'yolo_batch': 2, 'yolo_transport': 'png', 'yolo_key': 'private-rotated-key'})
        finish = threading.Event()
        calls = []

        def run(cams, seconds, out, settings, cancel, publish):
            calls.append((seconds, [c['key'] for c in cams], settings.yolo_batch,
                          settings.yolo_transport, settings.yolo_key))
            finish.wait(3)
            publish(result([None, 0]))

        with patch('backend.run_live', side_effect=run):
            try:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    jobs = list(pool.map(self.store.continue_live, [first['id']] * 8))
                self.assertEqual(len(set(j['id'] for j in jobs)), 1)
                second = jobs[0]
                self.assertIsNone(second['result'])
                self.assertEqual(second['live_session'], {'id': first['id'], 'round': 2,
                    'previous_job_id': first['id'], 'prior_counts': dict(zip(CAMERAS, (3, None)))})
                with self.assertRaises(Busy):
                    self.store.continue_live(second['id'])
                with self.assertRaises(Busy):
                    self.store.start({'mode': 'live', 'cameras': CAMERAS})
                self.assertEqual(calls, [(120, CAMERAS, 4, 'jpeg90', 'private-rotated-key')])
            finally:
                finish.set()
                self.store.thread.join(3)
        self.assertEqual(self.store.continue_live(first['id'])['id'], second['id'])

        def run_last(cams, seconds, out, settings, cancel, publish):
            publish(result((2, 1)))
        with patch('backend.run_live', side_effect=run_last):
            third = self.store.continue_live(second['id'])
            self.store.thread.join(2)
        self.assertEqual(third['live_session']['id'], first['id'])
        self.assertEqual(third['live_session']['prior_counts'], dict(zip(CAMERAS, (3, 0))))
        self.assertEqual(third['live_session']['round'], 3)
        self.assertEqual(self.store.status()['job']['result']['cameras'][CAMERAS[0]]['count'], 2)
        with self.assertRaises(Busy):
            self.store.continue_live(first['id'])
        with self.assertRaises(Busy):
            self.store.continue_live('unknown')
        for path in Path(self.tmp.name).rglob('*.json'):
            content = path.read_text()
            self.assertNotIn('private-first-key', content)
            self.assertNotIn('private-rotated-key', content)
            if path.name == 'state.json':
                self.assertEqual(json.loads(content)['id'], path.parent.name)

    def test_restart_restores_completed_round_snapshot_without_storing_secrets(self):
        first = self.complete()
        with patch.dict(os.environ, {'YOLO_API_KEY': ''}):
            recovered = Backend(self.tmp.name)
        with self.assertRaises(NotReady):
            recovered.continue_live(first['id'])
        recovered.configure({'yolo_key': 'restored-model-key', 'yolo_batch': 2})
        calls = []
        def resumed(cams, seconds, out, settings, cancel, publish):
            calls.append((settings.yolo_key, settings.yolo_batch, settings.yolo_transport))
            publish(result((0, 2)))
        with patch('backend.run_live', side_effect=resumed):
            second = recovered.continue_live(first['id'])
            recovered.thread.join(2)
        self.assertEqual(calls, [('restored-model-key', 4, 'jpeg90')])
        self.assertEqual(second['live_session']['prior_counts'], dict(zip(CAMERAS, (3, None))))
        # A late retry after a second restart returns the already-finished successor.
        another = Backend(self.tmp.name)
        self.assertEqual(another.continue_live(first['id'])['id'], second['id'])

    def test_only_completed_two_minute_round_authorizes_continuation(self):
        for seconds in (119, 121, None):
            wrong = self.complete(seconds=seconds)
            self.assertNotIn('live_session', wrong)
            with self.assertRaises(Busy):
                self.store.continue_live(wrong['id'])
        with patch('backend.run'):
            bounded = self.store.start({'mode': 'analysis', 'cameras': CAMERAS, 'seconds': 10})
            self.store.thread.join(2)
        with self.assertRaises(Busy):
            self.store.continue_live(bounded['id'])
        with patch('backend.run_live', side_effect=RuntimeError('sample failure')):
            failed = self.store.start({'mode': 'live', 'cameras': CAMERAS})
            self.store.thread.join(2)
        with self.assertRaises(Busy):
            self.store.continue_live(failed['id'])

        def live(cams, seconds, out, settings, cancel, publish):
            cancel.wait(3)
            publish({'phase': 'stopped', 'frames': 1})
        with patch('backend.run_live', side_effect=live):
            active = self.store.start({'mode': 'live', 'cameras': CAMERAS})
            try:
                with self.assertRaises(Busy):
                    self.store.continue_live(active['id'])
            finally:
                self.store.stop(active['id'])
                self.store.thread.join(2)
        self.assertEqual(self.store.status()['job']['state'], 'cancelled')
        with self.assertRaises(Busy):
            self.store.continue_live(active['id'])

    def test_restart_interrupts_active_round_and_refuses_stale_id(self):
        running = threading.Event()
        finish = threading.Event()
        def live(cams, seconds, out, settings, cancel, publish):
            publish({'phase': 'live', 'frames': 2})
            running.set()
            finish.wait(3)
        with patch('backend.run_live', side_effect=live):
            job = self.store.start({'mode': 'live', 'cameras': CAMERAS})
            try:
                self.assertTrue(running.wait(2))
                recovered = Backend(self.tmp.name)
                self.assertEqual(recovered.status()['job']['state'], 'interrupted')
                with self.assertRaises(Busy):
                    recovered.continue_live(job['id'])
            finally:
                finish.set()
                self.store.thread.join(2)


if __name__ == '__main__':
    unittest.main()
