import copy
import unittest

from .anchor_guard import apply_guard


class AnchorGuardTest(unittest.TestCase):
    def test_group_rejection_preserves_other_decisions_and_requests(self):
        graph={'components':[{'members':['a','b','c'],'supporting_pair_ids':['ab','bc']}]}
        original=[{'pair_id':p,'prediction':v,'http_requests':2} for p,v in
                  [('ab','same_unit'),('bc','same_unit'),('de','same_unit'),('df','different_units')]]
        before=copy.deepcopy(original)
        result,rejected=apply_guard(graph,original,{'a':True,'b':False,'c':True})
        self.assertEqual(original,before)
        self.assertEqual([r['prediction'] for r in result],['unknown','unknown','same_unit','different_units'])
        self.assertEqual(result[2:],original[2:])
        self.assertEqual([r['http_requests'] for r in result],[2]*4)
        self.assertEqual(rejected[0]['unsupported_member_ids'],['b'])
        with self.assertRaisesRegex(ValueError,'Every original member'):
            apply_guard(graph,original,{'a':True,'b':True})


if __name__=='__main__':unittest.main()
