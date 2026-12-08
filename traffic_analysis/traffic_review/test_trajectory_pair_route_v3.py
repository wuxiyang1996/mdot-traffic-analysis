"""Regression tests against real archive/live source frames, without model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from .evidence import SourceStore
from .prepare import digest
from .trajectory_pair_route import evidence as legacy_evidence
from .trajectory_pair_route_v3 import evidence, prepare, run


class PairClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = SourceStore('traffic_analysis/traffic_review_data')
        cls.live = SourceStore('traffic_analysis/traffic_review_data/live_holdout_v8/review')

    def assert_motion_pixels(self, store, strip):
        combined = cv2.imread(strip['path'])
        for i, frame in enumerate(strip['source_frames']):
            event = store.events[strip['bound_event_id']]
            original, decoded = store.frame(event['session'], frame['requested_session_time_s'])
            self.assertEqual(decoded['source_id'], frame['source_id'])
            np.testing.assert_array_equal(cv2.imread(frame['path']), original)
            left, top, right, bottom = frame['source_box_pixels']
            np.testing.assert_array_equal(combined[24:, i * 160:(i + 1) * 160], original[top:bottom, left:right])

    def test_nonzero_clip_offset_reaches_model_input_pixels(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = dict(pair_id='archive_clock', event_a='B:005:-125', event_b='B:005:912')
            anchors, strips = evidence(self.archive, pair, Path(temp))
            frames = strips[0]['source_frames']
            self.assertEqual([f['clip_id'] for f in frames], ['005'] * 3)
            target = self.archive.events[pair['event_a']]['session_time_s']
            self.assertTrue(all(abs(f['session_time_s'] - target) < .8 for f in frames))
            self.assertEqual(len(anchors + strips), 4)
            self.assert_motion_pixels(self.archive, strips[0])

    def test_previous_clip_motion_is_preserved_in_native_strip(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = dict(pair_id='boundary_clock', event_a='B:022:-524', event_b='B:022:3847')
            _, strips = evidence(self.archive, pair, Path(temp))
            first = strips[0]['source_frames'][0]
            self.assertEqual(first['clip_id'], '021')
            self.assertGreater(first['clip_time_s'], 44.)
            self.assertLess(first['session_time_s'], self.archive.clips['022']['offset_s'])
            self.assert_motion_pixels(self.archive, strips[0])

    def test_zero_offset_model_images_equal_frozen_engine(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = dict(pair_id='live_clock', event_a='B:live_v8:-18', event_b='B:live_v8:173')
            old_anchors, old_strips = legacy_evidence(self.live, pair, Path(temp) / 'old')
            new_anchors, new_strips = evidence(self.live, pair, Path(temp) / 'new')
            for i, new in enumerate(new_anchors):
                old = np.concatenate([cv2.imread(a['path']) for a in old_anchors[i * 2:i * 2 + 2]], axis=0)
                np.testing.assert_array_equal(cv2.imread(new['path']), old)
            self.assertEqual([f['sha256'] for f in new_strips], [f['sha256'] for f in old_strips])

    def test_prepare_and_run_reject_changed_pair_selection_before_model_call(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            inputs = folder / 'pairs.json'
            spec = dict(dataset_id='clock_regression', source_data=str(self.archive.data_dir),
                        source_manifest_sha256=digest(self.archive.data_dir / 'source_events.json'),
                        pairs=[dict(pair_id='prepared_clock', event_a='B:005:-125', event_b='B:005:912')])
            inputs.write_text(json.dumps(spec))
            prepare(inputs, folder / 'prepared')
            manifest = json.loads((folder / 'prepared/inputs.json').read_text())
            self.assertEqual(len(manifest['cases'][0]['anchors'] + manifest['cases'][0]['trajectory_strips']), 4)
            spec['pairs'][0]['event_b'] = 'B:005:916'
            inputs.write_text(json.dumps(spec))
            with patch('traffic_analysis.traffic_review.trajectory_pair_route_v3.packed.run') as infer:
                with self.assertRaisesRegex(ValueError, 'Pair selection changed'):
                    run(SimpleNamespace(data=folder / 'prepared'))
                infer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
