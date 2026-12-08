import unittest

from .accounting_audit import reference_units,unit_accounting


class UnitAccountingTests(unittest.TestCase):
    refs = {'A:1':{'event_status':'independent_vehicle'},
            'A:2':{'event_status':'duplicate','same_vehicle_event_id':'A:1'},
            'A:3':{'event_status':'independent_vehicle'},'A:4':{'event_status':'false_trigger'}}

    def events(self,parents,excluded=()):
        return [{'event_id':key,'baseline':{'counted':True},'scenario':{'counted':parents[key]==key and key not in excluded,
                'canonical_event_id':parents[key]}} for key in parents]

    def test_changing_the_representative_does_not_lose_a_vehicle(self):
        units,false=reference_units(self.refs)
        events=self.events({'A:1':'A:2','A:2':'A:2','A:3':'A:3','A:4':'A:4'},excluded=['A:4'])
        before=unit_accounting(events,units,false,'baseline')
        after=unit_accounting(events,units,false,'scenario')
        self.assertEqual(before['extra_anchors_lower_bound'],2)
        self.assertEqual(after['optimistic_one_to_one_matches'],2)
        self.assertEqual(after['missed_reference_units_lower_bound'],0)
        self.assertEqual(after['extra_anchors_lower_bound'],0)

    def test_merging_different_units_is_a_real_count_loss(self):
        units,false=reference_units(self.refs)
        events=self.events({'A:1':'A:3','A:2':'A:3','A:3':'A:3','A:4':'A:4'},excluded=['A:4'])
        after=unit_accounting(events,units,false,'scenario')
        self.assertEqual(after['missed_reference_units_lower_bound'],1)
        self.assertEqual(after['false_merge_components'],{'A:3':['A:1','A:3']})

    def test_unreviewed_anchor_cannot_be_treated_as_verified(self):
        units,false=reference_units(self.refs)
        events=self.events({'A:1':'A:5','A:2':'A:5','A:3':'A:3','A:4':'A:4','A:5':'A:5'},excluded=['A:4'])
        after=unit_accounting(events,units,false,'scenario')
        self.assertEqual(after['anchors_without_historical_reference'],['A:5'])


if __name__=='__main__':unittest.main()
