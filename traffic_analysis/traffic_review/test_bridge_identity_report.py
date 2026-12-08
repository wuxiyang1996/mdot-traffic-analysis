import copy
import unittest

from .bridge_identity_report import guard_components


class GuardAssemblyTest(unittest.TestCase):
    def test_failed_edge_rejects_whole_original_group_without_activating_controls(self):
        def row(key,prediction,calls=2):
            return dict(pair_id=key,prediction=prediction,calls=[],evidence=[],tool_trace=[],
                        http_attempts=[],model_calls=calls,http_requests=calls,tool_calls=1,latency_s=1.)
        original=[row('ab','same_unit'),row('bc','same_unit'),row('de','same_unit'),row('df','different_units')]
        graph={'components':[{'canonical_event_id':'a','members':['a','b','c'],'supporting_pair_ids':['ab','bc']}]}
        checks={'ab':row('ab','same_unit',1),'bc':row('bc','different_units',1),'de':row('de','same_unit',1)}
        unchanged=copy.deepcopy(original)
        result,rejected=guard_components(graph,original,checks)
        self.assertEqual(original,unchanged)
        self.assertEqual([r['prediction'] for r in result],['unknown','unknown','same_unit','different_units'])
        self.assertEqual(result[2:],original[2:])
        self.assertEqual([r['http_requests'] for r in result],[3,3,2,2])
        self.assertEqual(rejected[0]['failed_supporting_pair_ids'],['bc'])
        with self.assertRaisesRegex(ValueError,'Every applied edge'):
            guard_components(graph,original,{'ab':checks['ab']})


if __name__=='__main__':unittest.main()
