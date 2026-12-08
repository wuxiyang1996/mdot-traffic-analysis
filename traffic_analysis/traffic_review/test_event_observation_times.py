"""Check real multi-clip evidence clocks and preserve the live frozen trials."""
import json
import unittest
from pathlib import Path

from .evidence import SourceStore
from .event_observation_times import observations
from .event_trajectory_audit import observations as legacy


class ObservationTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = SourceStore(Path('traffic_analysis/traffic_review_data'))

    def test_archive_context_stays_near_its_source_event(self):
        checked = 0
        for event in self.store.events.values():
            if event['track_association']['points'] or not event['motion_observation']:
                continue
            frames = observations(event, self.store.clips[event['clip_id']]['offset_s'])
            self.assertTrue(all(abs(f['session_time_s'] - event['session_time_s']) <= .8 for f in frames), event['event_id'])
            checked += 1
        self.assertGreater(checked, 38)

    def test_before_clip_support_uses_continuous_previous_clip(self):
        event = self.store.events['B:022:-524']
        frame = observations(event, self.store.clips['022']['offset_s'])[0]
        clip, local = self.store.resolve_time(event['session'], frame['session_time_s'])
        self.assertEqual(clip['clip_id'], '021')
        self.assertGreater(local, 44.)

    def test_all_zero_offset_live_samples_keep_the_same_frame_times(self):
        checked = 0
        for name in ('v3', 'v4', 'v5', 'v6', 'v7', 'v8'):
            path = Path(f'traffic_analysis/traffic_review_data/live_holdout_{name}/review/source_events.json')
            for event in json.loads(path.read_text())['events']:
                self.assertEqual([f['session_time_s'] for f in observations(event, 0.)],
                                 [f['session_time_s'] for f in legacy(event)])
                checked += 1
        self.assertEqual(checked, 426)

    def test_inconsistent_clock_is_rejected(self):
        with self.assertRaises(ValueError):
            observations(self.store.events['B:022:-524'], 0.)


if __name__ == '__main__':
    unittest.main()
