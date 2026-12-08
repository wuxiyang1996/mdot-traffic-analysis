import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .astra_evaluate import metrics, resolved_region
from .astra_identity_evaluate import score_units
from .astra_reference import frames


def reference(key,t,x=275):
    return {'reference_id':key,'manual_vehicle_id':key,'clip_id':'test','session':'B',
            'session_time_s':t,'gate_x_px':x,'lane':'L3','vehicle_class':'car'}


def event(key,t,parent=None):
    return {'event_id':key,'clip_id':'test','session':'B','session_time_s':t,
            'target_xy':[275,300],
            'baseline':{'counted':True,'lane':'L3','vehicle_class':'car'},
            'scenario':{'canonical_event_id':parent or key,'counted':not parent,
                        'lane':'L3','vehicle_class':'car'}}


class AstraValidationTests(unittest.TestCase):
    def test_rounded_endpoint_uses_real_last_frame_without_extrapolation(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'source.mp4'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10.,(32,32))
            self.assertTrue(writer.isOpened())
            for i in range(5):writer.write(np.full((32,32,3),i*20,dtype=np.uint8))
            writer.release()
            sampled=frames(path,[.401])
            self.assertAlmostEqual(sampled[0][1]['clip_time_s'],.4)
            self.assertAlmostEqual(sampled[0][1]['requested_time_s'],.401)
            with self.assertRaises(ValueError):frames(path,[.521])

    def test_count_cancellation_does_not_hide_missed_and_extra_units(self):
        refs=[reference('v1',1.),reference('v2',5.)]
        predictions=[dict(reference('p1',1.),event_id='p1'),dict(reference('p2',1.1),event_id='p2')]
        result=metrics(refs,predictions)
        self.assertEqual(result['signed_count_error'],0)
        self.assertEqual(result['missed_reference_units'],1)
        self.assertEqual(result['extra_predicted_units'],1)

    def test_uncertain_segment_exclusion_is_explicit_and_clip_local(self):
        segment={'clip_id':'test','session_start_s':10.,'session_end_s':10.2}
        self.assertFalse(resolved_region(reference('v1',10.6),[segment]))
        self.assertTrue(resolved_region(reference('v1',10.7),[segment]))
        other=dict(reference('v2',10.1),clip_id='another')
        self.assertTrue(resolved_region(other,[segment]))

    def test_time_position_match_cannot_override_known_physical_identity(self):
        refs={r['reference_id']:r for r in [reference('v1',1.),reference('v2',1.2)]}
        events=[event('e1',1.),event('e2',1.2)]
        associations={key:{'unit_reference_id':'v1','association_status':'matched_reference'} for key in ('e1','e2')}
        result=score_units(events,refs,associations,{'test':{}},[],'baseline')
        self.assertEqual(result['missed_unit_lower_bound'],1)
        self.assertEqual(result['extra_anchor_lower_bound'],1)

    def test_changing_representative_does_not_miss_the_vehicle(self):
        refs={'v1':reference('v1',1.)}
        events=[event('e1',1.,'e2'),event('e2',1.2)]
        associations={key:{'unit_reference_id':'v1','association_status':'matched_reference'} for key in ('e1','e2')}
        result=score_units(events,refs,associations,{'test':{}},[],'scenario')
        self.assertEqual(result['missed_unit_lower_bound'],0)
        self.assertEqual(result['extra_anchor_lower_bound'],0)
        self.assertEqual(result['known_false_merge_components'],{})

    def test_wrong_merge_is_reported_even_if_other_duplicate_compensates_count(self):
        refs={r['reference_id']:r for r in [reference('v1',1.),reference('v2',1.2)]}
        events=[event('e1',1.),event('e2',1.2,'e1'),event('e3',1.3)]
        associations={'e1':{'unit_reference_id':'v1'},'e2':{'unit_reference_id':'v2'},'e3':{'unit_reference_id':'v2'}}
        result=score_units(events,refs,associations,{'test':{}},[],'scenario')
        self.assertEqual(result['missed_unit_lower_bound'],0)
        self.assertIn('e1',result['known_false_merge_components'])
        self.assertEqual(result['unambiguous_unit_matches'],1)

    def test_unresolved_anchor_does_not_receive_type_or_lane_credit(self):
        refs={'v1':reference('v1',1.)}
        result=score_units([event('e1',1.)],refs,{'e1':{'unit_reference_id':None,'association_status':'unresolved'}}, {'test':{}},[],'baseline')
        self.assertEqual(result['optimistic_unit_matches'],1)
        self.assertEqual(result['unambiguous_unit_matches'],0)
        self.assertEqual(result['class_agreements'],0)


if __name__=='__main__':unittest.main()
