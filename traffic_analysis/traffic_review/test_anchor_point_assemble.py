"""Point decisions must not be attributed to a segmentation-mask measurement."""
import unittest

from .anchor_point_assemble import withhold_nonvehicle_groups


class PointGuardTests(unittest.TestCase):
    def test_provenance_and_failed_point_do_not_become_mask_claims(self):
        graph={'components':[{'members':['a','b'],'supporting_pair_ids':['p']}]}
        original=[{'pair_id':'p','prediction':'same_unit'}]
        points=[{'event_id':'a','case_id':'a1','prediction':'nonvehicle'},
                {'event_id':'b','case_id':'b1','prediction':'truck'}]
        result,rejected=withhold_nonvehicle_groups(graph,original,points)
        self.assertEqual(result[0]['prediction'],'unknown')
        self.assertEqual(len(rejected),1)
        self.assertNotIn('anchor_contradiction',result[0])
        self.assertNotIn('mask',result[0]['decision_origin'])
        self.assertEqual(result[0]['point_presence_guard']['member_predictions']['a']['case_id'],'a1')
        self.assertEqual(original[0]['prediction'],'same_unit')
        points[0]['error']='failed tool'
        result,rejected=withhold_nonvehicle_groups(graph,original,points)
        self.assertFalse(rejected)
        self.assertEqual(result[0]['prediction'],'same_unit')


if __name__=='__main__':unittest.main()
