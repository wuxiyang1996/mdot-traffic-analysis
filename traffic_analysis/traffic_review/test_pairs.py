import unittest

from .pair_accounting import components
from .pair_review import ordered_options


class PairTests(unittest.TestCase):
    def events(self):
        return {'A:1':{'session':'A','session_time_s':0.},'A:2':{'session':'A','session_time_s':.5},
                'A:3':{'session':'A','session_time_s':1.},'B:4':{'session':'B','session_time_s':0.}}
    def pair(self,a,b,prediction='same_unit'):
        return {'pair_id':a+'_'+b,'event_a':a,'event_b':b,'prediction':prediction}

    def test_equivalence_triangle_has_one_acyclic_earliest_representative(self):
        r=components(self.events(),[self.pair('A:1','A:2'),self.pair('A:2','A:3'),self.pair('A:3','A:1')])
        self.assertEqual(r['canonical'],{'A:1':'A:1','A:2':'A:1','A:3':'A:1','B:4':'B:4'})
        self.assertEqual(len(r['components']),1)

    def test_negative_relation_rejects_contradictory_transitive_merge(self):
        r=components(self.events(),[self.pair('A:1','A:2'),self.pair('A:2','A:3'),self.pair('A:1','A:3','different_units')])
        self.assertFalse(r['components'])
        self.assertEqual(r['canonical'],{key:key for key in self.events()})
        self.assertEqual(len(r['rejected_components']),1)

    def test_unknown_false_pair_and_cross_session_do_not_remove_events(self):
        r=components(self.events(),[self.pair('A:1','A:2','unknown'),self.pair('A:2','A:3','not_two_vehicles'),self.pair('A:1','B:4')])
        self.assertFalse(r['components'])
        self.assertEqual(r['pair_issues'],{'A:1_B:4':'cross_session_pair'})

    def test_long_transitive_chain_is_outside_the_evidence_window(self):
        e=self.events();e['A:2']['session_time_s']=2.;e['A:3']['session_time_s']=4.
        r=components(e,[self.pair('A:1','A:2'),self.pair('A:2','A:3')])
        self.assertFalse(r['components'])
        self.assertIn('component_exceeds_three_second_review_window',r['rejected_components'][0]['reasons'])

    def test_option_rotation_is_fixed_for_a_case_and_covers_every_first_option(self):
        first=[next(iter(ordered_options(f'pair_000{i}'))) for i in range(4)]
        self.assertEqual(len(set(first)),4)
        self.assertEqual(ordered_options('pair_000a'),ordered_options('pair_000a'))


if __name__=='__main__':unittest.main()
