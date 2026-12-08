"""Check that detector evidence cannot become unsupported identity/count proof."""
import unittest

from .detector_support import body_support


def frame(name, time, distance=0, boundary=False, source=None):
    return {'id': name, 'source_id': source or name, 'session_time_s': time,
            'boxes': [{'distance_to_target_px': distance,
                       'crop_boundary_touch': boundary}]}


class BodySupportTests(unittest.TestCase):
    def test_two_observations_of_body_do_not_verify_identity_or_new_count(self):
        result = body_support([frame('a', 1), frame('b', 1.1)], 1)
        self.assertTrue(result['body_supported'])
        self.assertFalse(result['identity_verified'])
        self.assertFalse(result['new_vehicle_count_authorized'])

    def test_repeated_decoded_source_frame_cannot_supply_second_observation(self):
        result = body_support([frame('a', 1, source='pts:30'),
                               frame('b', 1, source='pts:30')], 1)
        self.assertFalse(result['body_supported'])

    def test_nearby_vehicle_late_vehicle_and_clipped_body_are_not_support(self):
        result = body_support([frame('good', 1), frame('near', 1.1, distance=9),
                               frame('late', 1.3), frame('clipped', .9, boundary=True)], 1)
        self.assertEqual(result['supporting_frame_ids'], ['good'])
        self.assertFalse(result['body_supported'])


if __name__ == '__main__':
    unittest.main()
