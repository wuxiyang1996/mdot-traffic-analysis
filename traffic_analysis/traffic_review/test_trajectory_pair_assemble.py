"""Count invariants for adding whole-event links to an existing ledger."""
import unittest

from .pair_accounting import components
from .trajectory_pair_assemble import merge_reviews


def event(time):return {'session':'B','session_time_s':time}


def pair(key,a,b,label):
    return {'pair_id':key,'event_a':a,'event_b':b,'prediction':label,
        'model_calls':1,'tool_calls':0,'http_requests':1,'http_attempts':[],
        'tool_trace':[],'evidence':[],'calls':[],'latency_s':1}


def reviews(key,a,b,anchor,trajectory):
    return ({key:dict(pair(key,a,b,anchor),condition='anchors')},
            {key:dict(pair(key,a,b,trajectory),condition='trajectory')})


class LinkAccountingTests(unittest.TestCase):
    def test_one_view_agreement_cannot_reduce_count(self):
        events={'a':event(0),'b':event(1)};parent=[]
        result,_=merge_reviews(events,components(events,parent),parent,
            *reviews('ab','a','b','same_unit','different_units'),'both')
        self.assertEqual(components(events,result)['canonical'],{'a':'a','b':'b'})

    def test_confirmed_link_keeps_one_traceable_representative(self):
        events={'a':event(0),'b':event(1)};parent=[]
        result,_=merge_reviews(events,components(events,parent),parent,
            *reviews('ab','a','b','same_unit','same_unit'),'both')
        graph=components(events,result)
        self.assertEqual(graph['canonical'],{'a':'a','b':'a'})
        self.assertEqual(graph['components'][0]['supporting_pair_ids'],['ab'])
        self.assertEqual(result[0]['http_requests'],2)

    def test_new_conflict_does_not_dismantle_existing_group(self):
        events={'a':event(0),'b':event(.5),'c':event(1)}
        parent=[pair('ab','a','b','same_unit'),pair('ac','a','c','different_units')]
        result,rejected=merge_reviews(events,components(events,parent),parent,
            *reviews('bc','b','c','same_unit','same_unit'),'both')
        self.assertEqual(components(events,result)['canonical'],{'a':'a','b':'a','c':'c'})
        self.assertEqual(rejected[0]['new_pairs_withheld'],['bc'])

    def test_old_rejected_positive_edges_cannot_reactivate(self):
        events={'a':event(0),'b':event(.5),'c':event(1)}
        parent=[pair('ab','a','b','same_unit'),pair('bc','b','c','same_unit'),pair('ac','a','c','different_units')]
        result,_=merge_reviews(events,components(events,parent),parent,{}, {},'both')
        self.assertEqual(components(events,result)['canonical'],{'a':'a','b':'b','c':'c'})

    def test_new_edge_cannot_extend_group_beyond_review_window(self):
        events={'a':event(0),'b':event(2.9),'c':event(3.1)};parent=[pair('ab','a','b','same_unit')]
        result,rejected=merge_reviews(events,components(events,parent),parent,
            *reviews('bc','b','c','same_unit','same_unit'),'both')
        self.assertEqual(components(events,result)['canonical'],{'a':'a','b':'a','c':'c'})
        self.assertIn('component_exceeds_three_second_review_window',rejected[0]['reasons'])


if __name__=='__main__':unittest.main()
