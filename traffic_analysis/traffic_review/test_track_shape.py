import unittest

from .track_shape_review import selected_points, support_type


class TrackShapeTests(unittest.TestCase):
    def test_unresolved_or_wrong_target_cannot_authorize_crop_class(self):
        for identity in ('different_target','unresolved'):
            self.assertEqual(support_type({'target_match':identity,'shape':'heavy_truck'}),'unknown')

    def test_van_shape_does_not_establish_passenger_or_cargo_use(self):
        self.assertEqual(support_type({'target_match':'same_target','shape':'enclosed_van'}),'unknown')

    def test_temporal_selection_excludes_late_large_distractor_and_duplicates(self):
        points=[{'session_time_s':t,'detector_score':c} for t,c in ((9.7,.3),(10.,.3),(10.05,.9),(10.3,.3),(11.,.99))]
        selected=selected_points(points,10)
        self.assertEqual([p['session_time_s'] for p in selected],[9.7,10.,10.3])


if __name__=='__main__':unittest.main()
