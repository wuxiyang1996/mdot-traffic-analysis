import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from .agent import ReviewAgent, evidence_gate, target_context
from .evaluate import evaluate
from .import_benchmark import build
from .tools import EvidenceTools, safe_path


class FakeClient:
    model = 'test-base'

    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []
        self.schemas = []

    def chat(self, prompt, images, max_tokens, schema):
        self.prompts.append(prompt)
        self.schemas.append(schema)
        return {'choices':[{'finish_reason':'stop', 'message':{'content':json.dumps(next(self.answers))}}]}


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.case = {'case_id':'test', 'images':[], 'frame_times_s':[0,1,2,3],
                     'target_time_s':1, 'target_xy':[30,30], 'reference_label':'SECRET_REFERENCE_TRUCK'}
        for i in range(4):
            path = self.root/f'{i}.png'
            pixels = np.zeros((100,100,3),dtype=np.uint8)
            pixels[20:50,30:70] = [10,80,160]
            cv2.imwrite(str(path),pixels)
            self.case['images'].append(path.name)
        self.tools = EvidenceTools(self.case,self.root,self.root/'output')

    def tearDown(self):
        self.temp.cleanup()

    def answer(self, label='truck', ids=None):
        return {'action':'finish','label':label,'identity_clear':True,
                'body_cue':'cargo_body' if label=='truck' else 'passenger_cabin',
                'evidence_ids':ids or ['e1','e2'],'reason':'Visible body structure'}

    def test_crop_mapping_and_duplicate_witness_rejection(self):
        self.tools.crop('e1',[300,200,700,500])
        self.assertEqual(self.tools.items['e4'].source_box,[30,20,70,50])
        self.assertEqual(self.tools.items['e4'].source_id,self.tools.items['e1'].source_id)
        label,reason=evidence_gate(self.answer(ids=['e1','e4']),self.tools,set(self.tools.visible))
        self.assertEqual((label,reason),('unknown','only_one_source_frame'))

    def test_video_and_path_access_boundaries(self):
        with self.assertRaisesRegex(ValueError,'disabled'):
            self.tools.sample_video([-1,0,1,2])
        with self.assertRaises(ValueError):
            safe_path(self.root,'../outside')
        with self.assertRaises(ValueError):
            self.tools.crop('e0',[-1,0,500,500])
        with self.assertRaises(ValueError):
            self.tools.brighten('e0',float('nan'))

    def test_crossing_inspection_preserves_time_and_source_identity(self):
        self.tools.inspect_crossing()
        self.assertEqual(self.tools.visible, ['e4', 'e5', 'e6', 'e7'])
        self.assertEqual(self.tools.items['e5'].source_box, [5,5,55,55])
        self.assertEqual(self.tools.items['e5'].source_id, 'initial_frame_1')
        self.assertEqual(self.tools.items['e5'].time_s, 1)
        self.tools.execute({'action':'show','evidence_id':'e1'})
        self.assertEqual(len(set(self.tools.visible)),len(self.tools.visible))

    def test_pixel_crop_is_not_interpreted_as_normalised_coordinates(self):
        self.tools.execute({'action':'crop','evidence_id':'e1','box_pixels':[30,20,70,50]})
        self.assertEqual(self.tools.items['e4'].source_box,[30,20,70,50])
        with self.assertRaises(ValueError):
            self.tools.execute({'action':'crop','evidence_id':'e1','box_pixels':[30,20,700,50]})

    def test_hidden_label_and_answer_not_sent_to_auditor(self):
        first=self.answer(); first['reason']='FIRST_ANSWER_REASON_MARKER'
        second=self.answer('passenger_car')
        client=FakeClient([first,second])
        result=ReviewAgent(client).run(self.case,self.root,self.root/'run')
        self.assertEqual(result['prediction'],'unknown')
        self.assertNotIn('SECRET_REFERENCE_TRUCK',' '.join(client.prompts))
        self.assertNotIn('FIRST_ANSWER_REASON_MARKER',client.prompts[1])
        self.assertNotIn('reference_label',target_context(self.case))

    def test_model_selects_tool_and_consumes_new_evidence(self):
        client=FakeClient([{'action':'crop','evidence_id':'e2','box_pixels':[30,20,70,50],
                            'reason':'Inspect rear body'},self.answer(ids=['e1','e4'])])
        result=ReviewAgent(client,max_tools=1,verify=False).run(self.case,self.root,self.root/'run')
        self.assertEqual(result['tool_calls'],1)
        self.assertEqual(result['prediction'],'truck')
        self.assertEqual(result['evidence'][-1]['id'],'e4')
        self.assertIn('crop of e2',client.prompts[-1])
        self.assertNotIn('sample_video',json.dumps(client.schemas[0]))

    def test_no_astra_success_claim_for_development_or_incomplete_runs(self):
        run=self.root/'eval';run.mkdir()
        config={'dataset_id':'dev','benchmark_kind':'development','mode':'fixed_frames',
                'policy_sha256':'x','requested_case_ids':['a','b']}
        (run/'config.json').write_text(json.dumps(config))
        (run/'results.jsonl').write_text(json.dumps({'case_id':'a','prediction':'truck',
                                                   'model_calls':1,'latency_s':1})+'\n')
        labels=self.root/'labels.json'
        labels.write_text(json.dumps({'a':{'reference_label':'truck','astra_prediction':'truck'},
                                      'b':{'reference_label':'truck','astra_prediction':'truck'}}))
        report=evaluate(run,labels)
        self.assertEqual(report['reference_agreement'],0.5)
        self.assertEqual(report['missing'],['b'])
        self.assertFalse(report['target_26_of_32']['verified'])

    def test_benchmark_import_separates_labels_and_rejects_wrong_population(self):
        rows=[{'id':'one','image':'0.png','review':'truck','astra':'truck'}]
        metadata={'one':{'target_time_s':1,'reference_label':'SECRET'}}
        args=(rows,self.root,'id','image',None,'review','astra',metadata,{})
        manifest,labels=build(*args,'development','csv_hash')
        self.assertNotIn('reference_label',json.dumps(manifest))
        self.assertNotIn('SECRET',json.dumps(manifest))
        self.assertEqual(labels['one']['astra_prediction'],'truck')
        self.assertEqual(len(manifest['cases'][0]['image_sha256'][0]),64)
        with self.assertRaisesRegex(ValueError,'32 cases'):
            build(*args,'original_astra_32','csv_hash')

    def test_original_benchmark_acceptance_requires_complete_matching_population(self):
        run=self.root/'original';run.mkdir()
        refs=['passenger_car']*12+['truck']*12+['unknown']*8
        ids=[f'case_{i:02}' for i in range(32)]
        config={'dataset_id':'original','benchmark_kind':'original_astra_32','mode':'fixed_frames',
                'policy_sha256':'x','requested_case_ids':ids}
        (run/'config.json').write_text(json.dumps(config))
        labels={x:{'reference_label':label,'astra_prediction':label if i<26 else 'passenger_car'}
                for i,(x,label) in enumerate(zip(ids,refs))}
        records=[{'case_id':x,'prediction':labels[x]['astra_prediction'],'latency_s':1}
                 for x in ids]
        (run/'results.jsonl').write_text('\n'.join(map(json.dumps,records)))
        path=self.root/'original_labels.json';path.write_text(json.dumps(labels))
        report=evaluate(run,path)
        self.assertEqual(report['correct'],26)
        self.assertTrue(report['target_26_of_32']['met'])
        self.assertTrue(report['target_26_of_32']['matches_reported_astra_group_floors'])
        records[-1]['error']='API failure'
        (run/'results.jsonl').write_text('\n'.join(map(json.dumps,records)))
        self.assertFalse(evaluate(run,path)['target_26_of_32']['verified'])


if __name__=='__main__':
    unittest.main()
