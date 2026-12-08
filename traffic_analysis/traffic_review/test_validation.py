import json
import tempfile
import unittest
from pathlib import Path

from .validation import evaluate, match


class ValidationTests(unittest.TestCase):
    def reference(self,key,time,lane='L3'):
        return {'manual_vehicle_id':key,'session':'A','session_time_s':time,
                'gate_x_px':280.,'lane':lane,'vehicle_class':'car'}

    def prediction(self,key,time,lane='L3'):
        return {'event_id':key,'session':'A','session_time_s':time,
                'gate_x_px':280.,'lane':lane,'vehicle_class':'car'}

    def test_matching_is_one_to_one_and_exposes_missed_vehicles(self):
        pairs,missed,extra=match([self.reference('r1',1.),self.reference('r2',1.1)],
                                [self.prediction('e1',1.09)])
        self.assertEqual((len(pairs),missed,extra),(1,1,0))
        self.assertEqual(pairs[0]['reference_id'],'r2')

    def test_wrong_lane_still_matches_for_lane_accuracy(self):
        pairs,missed,extra=match([self.reference('r1',1.)],[self.prediction('e1',1.,'L4')])
        self.assertEqual((missed,extra),(0,0))
        self.assertFalse(pairs[0]['lane_agrees'])

    def test_cross_session_or_distant_events_cannot_match(self):
        p=dict(self.prediction('e1',1.),session='B')
        self.assertEqual(match([self.reference('r1',1.)],[p]),([],1,1))
        self.assertEqual(match([self.reference('r1',1.)],[self.prediction('e2',2.)]),([],1,1))

    def test_close_competing_events_require_adjudication(self):
        pairs,_,_=match([self.reference('r1',1.)],
                        [self.prediction('e1',.99),self.prediction('e2',1.01)])
        self.assertTrue(pairs[0]['ambiguous_match'])

    def test_unfilled_blind_reference_cannot_be_scored(self):
        from .prepare import digest
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp)
            (package/'manifest.json').write_text(json.dumps({'clips':[{'clip_id':'005'}]}))
            (package/'annotation_attestation.json').write_text(json.dumps({
                'manifest_sha256':digest(package/'manifest.json'),'annotator':'',
                'independent_of_model_development':False,'blind_to_model_outputs':False,'completed_clip_ids':[]}))
            with self.assertRaisesRegex(ValueError,'Independent blinded annotation'):
                evaluate(package,package/'missing_overlay.json',package/'result.json')


if __name__=='__main__': unittest.main()
