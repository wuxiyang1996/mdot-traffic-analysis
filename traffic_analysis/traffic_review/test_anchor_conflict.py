import unittest

from .anchor_conflict import classify,guard_groups


def observation(box,mask):
    return {'conditions':{'full960':{'instances':[{'box_distance_px':box,'mask_distance_px':mask,'crop_boundary_touch':False}]}}}


class AnchorConflictTest(unittest.TestCase):
    def test_lack_of_detection_stays_unresolved_but_footprint_gap_is_conflict(self):
        self.assertEqual(classify(observation(20,21)),'unresolved')
        self.assertEqual(classify(observation(0,2)),'body_supported')
        self.assertEqual(classify(observation(2,7)),'spatial_conflict')
        self.assertEqual(classify({'error':'tool failed'}),'unresolved')

    def test_unresolved_member_is_not_a_false_trigger_or_new_identity_proof(self):
        graph={'components':[{'members':['a','b'],'supporting_pair_ids':['ab']}]}
        rows=[{'pair_id':'ab','prediction':'same_unit','http_requests':2},{'pair_id':'xy','prediction':'different_units'}]
        unchanged,rejected=guard_groups(graph,rows,{'a':'unresolved','b':'body_supported'})
        self.assertFalse(rejected);self.assertEqual(unchanged[0]['prediction'],'same_unit')
        self.assertFalse(unchanged[0]['anchor_contradiction']['identity_verified'])
        changed,rejected=guard_groups(graph,rows,{'a':'spatial_conflict','b':'body_supported'})
        self.assertEqual(changed[0]['prediction'],'unknown');self.assertEqual(changed[0]['http_requests'],2)
        self.assertEqual(changed[1],rows[1]);self.assertEqual(rows[0]['prediction'],'same_unit')
        self.assertEqual(rejected[0]['conflicting_member_ids'],['a'])


if __name__=='__main__':unittest.main()
