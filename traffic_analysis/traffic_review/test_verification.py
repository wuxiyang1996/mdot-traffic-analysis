import json
import tempfile
import unittest
from pathlib import Path

from .evidence import SourceStore
from .verify_pairs import review_pair

ROOT=Path(__file__).resolve().parents[2]


class FakeClient:
    def __init__(self,answers):self.answers=iter(answers);self.http_attempts=[];self.prompts=[]
    def chat(self,prompt,paths,max_tokens,schema):
        self.prompts.append(prompt);self.http_attempts.append({'http_status':200})
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'label':next(self.answers)})}}]}


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=SourceStore(ROOT/'traffic_analysis/traffic_review_data')
        cls.pair={'pair_id':'pair_8ee30b0f833d','event_a':'B:016:-388','event_b':'B:016:-384'}

    def test_definite_merge_gets_new_event_bound_evidence_and_can_be_rejected(self):
        client=FakeClient(['same_unit','different_units'])
        with tempfile.TemporaryDirectory() as temp:
            r=review_pair(self.store,self.pair,Path(temp),client,client,'gemma','gemma')
        self.assertEqual(r['prediction'],'unknown')
        self.assertEqual((r['model_calls'],r['http_requests'],r['tool_calls']),(2,2,2))
        self.assertIn('twelve chronological',client.prompts[0])
        self.assertIn('ANCHOR image',client.prompts[1])
        self.assertNotEqual(r['calls'][0]['visible_ids'],r['calls'][1]['visible_ids'])
        self.assertFalse(r['prediction_is_validated'])

    def test_nonmerge_does_not_trigger_an_extra_model_operation(self):
        client=FakeClient(['different_units'])
        with tempfile.TemporaryDirectory() as temp:
            r=review_pair(self.store,self.pair,Path(temp),client,client,'gemma','gemma')
        self.assertEqual(r['prediction'],'different_units')
        self.assertEqual((r['model_calls'],r['http_requests'],r['tool_calls']),(1,1,1))


if __name__=='__main__':unittest.main()
