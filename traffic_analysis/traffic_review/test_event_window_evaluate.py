"""A known out-of-window crossing must not hide a missing in-window vehicle."""
import unittest

from .astra_identity_evaluate import score_units as legacy
from .event_window_evaluate import score_units


class WindowScopeTests(unittest.TestCase):
    def setUp(self):
        state = {'counted': True, 'lane': 'L1', 'vehicle_class': 'truck', 'canonical_event_id': 'e'}
        self.events = [{'event_id': 'e', 'clip_id': 'c', 'session_time_s': .1, 'baseline': state, 'scenario': state}]
        self.units = {'u': {'reference_id': 'u', 'clip_id': 'c', 'session_time_s': 2., 'lane': 'L1', 'vehicle_class': 'car'}}

    def score(self, status, scorer=score_units):
        return scorer(self.events, self.units, {'e': {'unit_reference_id': None, 'association_status': status}},
                      {'c': {}}, [], 'baseline')

    def test_outside_window_is_not_a_hypothetical_vehicle_match(self):
        known = self.score('outside_reference_window')
        unknown = self.score('unresolved')
        self.assertEqual((known['missed_unit_lower_bound'], known['extra_anchor_lower_bound']), (1, 1))
        self.assertEqual((unknown['missed_unit_lower_bound'], unknown['extra_anchor_lower_bound']), (0, 0))
        self.assertEqual(unknown['unambiguous_unit_matches'], 0)

    def test_legacy_statuses_keep_their_existing_results(self):
        for status in ('unresolved', 'no_physical_vehicle', 'outside_primary_clip'):
            self.assertEqual(self.score(status), self.score(status, legacy))


if __name__ == '__main__':
    unittest.main()
