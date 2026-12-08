import json
import tempfile
import unittest
from pathlib import Path

from .evidence import SourceStore
from .export import export, resolve_links
from .geometry import crossing_candidate, gate_lane
from .prepare import digest, read_csv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'traffic_analysis/traffic_review_data'


class GeometryTests(unittest.TestCase):
    geometry = {'gate_y':300,'gate_edges_x':[100,200,300],'lanes':['L1','L2']}
    event = {'session_time_s':1.,'automatic_lane':'L1'}

    def points(self,times,ys):
        return [{'session_time_s':t,'clip_time_s':t,'clip_id':'001','frame_index':i,
                 'box_pixels':[140,250,160,y]} for i,(t,y) in enumerate(zip(times,ys))]

    def test_observed_bracket_and_half_open_lane_edges(self):
        r = crossing_candidate(self.event,self.points([.9,1.1],[290,310]),self.geometry)
        self.assertAlmostEqual(r['session_time_s'],1.)
        self.assertEqual(r['lane'],'L1')
        self.assertFalse(r['identity_verified'])
        self.assertEqual(gate_lane(200,self.geometry),'L2')
        self.assertEqual(gate_lane(300,self.geometry),'L2')
        self.assertIsNone(gate_lane(300.01,self.geometry))

    def test_gaps_multiple_crossings_and_absent_brackets_are_unresolved(self):
        for times,ys,status in [([.5,1.5],[290,310],'crossing_temporal_gap'),
                               ([.8,.9,1.,1.1],[290,310,290,310],'multiple_forward_brackets'),
                               ([.9,1.1],[310,330],'no_forward_bracket')]:
            self.assertEqual(crossing_candidate(self.event,self.points(times,ys),self.geometry)['status'],status)


class AccountingTests(unittest.TestCase):
    def events(self):
        return {key:{'session':key[0],'session_time_s':i*.1} for i,key in enumerate(('A:1','A:2','A:3','B:4'))}

    def duplicate(self,parent):
        return {'prediction':'duplicate','same_vehicle_event_id':parent,'candidate_events':{'E1':parent}}

    def test_cycles_and_upstream_links_do_not_remove_units(self):
        events = self.events()
        canonical, issues = resolve_links(events,{'A:1':self.duplicate('A:2'),
            'A:2':self.duplicate('A:1'),'A:3':self.duplicate('A:1')})
        self.assertEqual(canonical,{key:key for key in events})
        self.assertEqual(set(issues),{'A:1','A:2','A:3'})

    def test_missing_self_cross_session_and_unresolved_parents(self):
        for parent,reason in [(None,'duplicate_has_no_identity_link'),('A:1','self_link'),
                              ('A:missing','missing_parent'),('B:4','cross_session_link')]:
            canonical,issues = resolve_links(self.events(),{'A:1':self.duplicate(parent)})
            self.assertEqual(canonical['A:1'],'A:1')
            self.assertIn(reason,issues['A:1'])
        for status in ('unknown','false_trigger','duplicate'):
            canonical,issues = resolve_links(self.events(),{'A:1':self.duplicate('A:2'),
                'A:2':{'prediction':status}})
            self.assertEqual(canonical['A:1'],'A:1')
            self.assertIn('unresolved_or_invalid_parent',issues['A:1'])

    def test_duplicate_chains_resolve_to_one_candidate_unit(self):
        canonical,issues = resolve_links(self.events(),{'A:3':self.duplicate('A:2'),
            'A:2':self.duplicate('A:1'),'A:1':{'prediction':'independent_vehicle'}})
        self.assertEqual(canonical['A:3'],'A:1')
        self.assertEqual(canonical['A:2'],'A:1')
        self.assertFalse(issues)

    def test_actual_export_keeps_baseline_and_invalidates_merged_speed(self):
        store = SourceStore(DATA)
        baseline_hash = digest(DATA/'baseline_events.json')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'config.json').write_text(json.dumps({'source_manifest_sha256':digest(DATA/'source_events.json'),
                'track_bank_sha256':store.track_bank_sha256,'requested_case_ids':['a','b'],
                'backend':'test','mode':'test'}))
            rows = [{'case_id':'a','event_id':'A:001:-2','task':'event_validity',
                     **self.duplicate('A:001:4')},
                    {'case_id':'b','event_id':'A:001:4','task':'vehicle_class','prediction':'unknown'}]
            (root/'results.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            result = export(root,store,DATA/'geometry_audit.json',root/'overlay.json')
            self.assertEqual(result['baseline_aggregates']['vehicles'],675)
            self.assertEqual(result['scenario_aggregates']['vehicles'],674)
            event = next(e for e in result['events'] if e['event_id']=='A:001:4')
            self.assertEqual(event['scenario']['vehicle_class'],'uncertain')
            self.assertTrue(event['scenario']['counted'])
            self.assertIsNotNone(event['baseline']['provisional_mph'])
            self.assertIsNone(event['scenario']['provisional_mph'])
            self.assertIn('identity_merge',event['scenario']['speed_status'])
            self.assertFalse(result['validated_for_automatic_updates'])
        self.assertEqual(digest(DATA/'baseline_events.json'),baseline_hash)

    def test_reconstructed_tracks_reproduce_existing_139_speed_estimates(self):
        audit = json.loads((DATA/'geometry_audit.json').read_text())
        speeds = read_csv(ROOT/'traffic_analysis/results/speeds.csv')
        checked = 0
        for speed in speeds:
            if speed['eligibility_reason'] != 'estimated': continue
            key = f"{speed['session']}:{speed['clip_id']}:{speed['track_id']}"
            calculated = audit['events'][key]['speed_diagnostics']
            self.assertEqual(calculated['eligibility_reason'],'estimated')
            self.assertAlmostEqual(calculated['provisional_kmh'],float(speed['provisional_kmh']),places=2)
            checked += 1
        self.assertEqual(checked,139)


if __name__ == '__main__': unittest.main()
