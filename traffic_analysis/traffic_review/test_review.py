import json
import re
import tempfile
import unittest
from pathlib import Path

from .evidence import SourceStore, EventEvidence
from .evaluate import evaluate
from .protocol import Reviewer

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'traffic_analysis/traffic_review_data'


class FakeClient:
    model='test'
    def __init__(self,starts):
        self.starts=iter(starts);self.prompts=[]
    def chat(self,prompt,images,max_tokens,schema):
        self.prompts.append(prompt)
        prefix=next(self.starts)
        codes=schema['properties']['choice']['enum']
        choice=next(code for code in codes if any(line.startswith(code+': '+prefix) for line in prompt.splitlines()))
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'choice':choice})}}]}


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=SourceStore(DATA)
        cls.cases=json.loads((DATA/'benchmark_v1/inputs.json').read_text())['cases']

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.output=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def case(self,name):
        return next(c for c in self.cases if c['case_id']==name)

    def test_original_pixels_and_disabled_video_boundary(self):
        case=self.case('event_validity_A_001_-3')
        evidence=EventEvidence(self.store,case['event_id'],self.output,case,allow_video=False)
        self.assertEqual([evidence.items[k]['sha256'] for k in evidence.visible],case['image_sha256'])
        with self.assertRaisesRegex(ValueError,'disabled'):
            evidence.execute('earlier')

    def test_actual_pts_stitching_at_source_file_boundary(self):
        _,a=self.store.frame('A',59.9)
        _,b=self.store.frame('A',60.1)
        self.assertEqual((a['clip_id'],b['clip_id']),('001','002'))
        self.assertLess(abs(a['session_time_s']-59.9),.04)
        self.assertLess(abs(b['session_time_s']-60.1),.04)
        self.assertNotEqual(a['source_id'],b['source_id'])
        with self.assertRaises(ValueError):self.store.frame('A',-0.1)
        with self.assertRaises(ValueError):self.store.frame('A',self.store.session_durations['A']+.01)

    def test_initial_boundary_metadata_keeps_per_frame_clocks(self):
        case=next(c for c in self.cases if len({f['clip_id'] for f in c.get('frame_sources',[])})>1)
        evidence=EventEvidence(self.store,case['event_id'],self.output,case,allow_video=False)
        frames=[evidence.items[k] for k in evidence.visible]
        self.assertEqual([x['session_time_s'] for x in frames],sorted(x['session_time_s'] for x in frames))
        self.assertGreater(len({x['clip_id'] for x in frames}),1)

    def test_model_selects_comparison_then_links_actual_candidate(self):
        case=dict(self.case('event_validity_A_001_-3'),reference_label='SECRET_REFERENCE')
        client=FakeClient(['Inspect source frames around candidate E1',
                           'The target is another part or light of the SAME vehicle as candidate E1;'])
        r=Reviewer(client,'gemma').run(self.store,case,self.output,'agent')
        self.assertEqual(r['same_vehicle_event_id'],'A:001:-2')
        self.assertEqual(r['prediction'],'duplicate')
        self.assertEqual(r['tool_calls'],1)
        self.assertEqual(r['tool_trace'][0]['action'],'compare:E1')
        self.assertNotIn('SECRET_REFERENCE',' '.join(client.prompts))
        self.assertTrue(all('pts' in e for e in r['evidence'][4:]))

    def test_no_track_extrapolation_across_detection_gap(self):
        store=SourceStore.__new__(SourceStore)
        store.tracks={'A:1':[{'session_time_s':0.,'box_pixels':[0,0,30,30],'detector_score':.8},
                             {'session_time_s':1.,'box_pixels':[10,10,40,40],'detector_score':.8}]}
        store.track_times={'A:1':[0.,1.]}
        with self.assertRaisesRegex(ValueError,'extrapolation'):
            store.track_box('A:1',.5)

    def test_required_context_mode_retrieves_source_frames(self):
        case=self.case('vehicle_class_A_001_-5')
        client=FakeClient(['Passenger car, SUV'])
        r=Reviewer(client,'gemma').run(self.store,case,self.output,'context')
        self.assertEqual(r['tool_calls'],1)
        self.assertGreater(len(r['evidence']),4)
        self.assertEqual(r['model_calls'],1)


class EvaluationTests(unittest.TestCase):
    def test_missing_cases_false_suppression_and_duplicate_self_links(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'config.json').write_text(json.dumps({'requested_case_ids':['a','b','c','d'],'dataset_id':'dev',
                'benchmark_kind':'development','backend':'test','mode':'agent'}))
            labels={'a':{'task':'event_validity','event_id':'A:001:1','reference_label':'independent_vehicle'},
                    'b':{'task':'event_validity','event_id':'A:001:2','reference_label':'duplicate',
                         'reference_canonical_id':'A:001:1'},
                    'c':{'task':'vehicle_class','event_id':'A:001:3','reference_label':'unknown'},
                    'd':{'task':'event_validity','event_id':'A:001:4','reference_label':'duplicate',
                         'reference_canonical_id':'A:001:1'}}
            refs={'A:001:1':{'event_status':'independent_vehicle'},
                  'A:001:2':{'event_status':'duplicate','same_vehicle_event_id':'A:001:1'},
                  'A:001:4':{'event_status':'duplicate','same_vehicle_event_id':'A:001:1'}}
            records=[{'case_id':'a','event_id':'A:001:1','task':'event_validity','prediction':'false_trigger','latency_s':1},
                     {'case_id':'b','event_id':'A:001:2','task':'event_validity','prediction':'duplicate',
                      'same_vehicle_event_id':'A:001:2','latency_s':1},
                     {'case_id':'d','event_id':'A:001:4','task':'event_validity','prediction':'duplicate',
                      'same_vehicle_event_id':'A:001:2','latency_s':1}]
            (root/'results.jsonl').write_text('\n'.join(map(json.dumps,records)))
            (root/'labels.json').write_text(json.dumps(labels));(root/'refs.json').write_text(json.dumps(refs))
            report=evaluate(root,root/'labels.json',root/'refs.json')
            self.assertEqual(report['tasks']['event_validity']['mistaken_suppression'],1)
            self.assertEqual(report['tasks']['event_validity']['duplicate_identity_correct'],0)
            self.assertEqual(report['tasks']['vehicle_class']['correct'],0)
            self.assertEqual(report['missing'],['c'])
            self.assertEqual(report['cyclic_proposed_duplicate_events'],['A:001:2'])
            self.assertEqual(report['unresolvable_proposed_duplicate_events'],['A:001:2','A:001:4'])
            self.assertFalse(report['astra_26_of_32_verified'])


if __name__=='__main__':unittest.main()
