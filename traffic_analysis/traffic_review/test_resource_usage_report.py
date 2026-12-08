"""Accounting regressions for normalized responses, retries and reused artifacts."""
import json
import tempfile
import unittest
from pathlib import Path

from .resource_usage_report import report, response_usage, stage_usage
from .recover_pair_quota import merge_records


class UsageAccounting(unittest.TestCase):
    def make_run(self, root, usage=True, retry=False, attempt='ok'):
        root.mkdir()
        config={'requested_case_ids':['vehicle_a']}
        response={'id':'response_a','model':'local-model'}
        if usage:
            response['usage']={'prompt_tokens':10,'completion_tokens':1,'total_tokens':11,'prompt_tokens_details':None}
        attempts=([dict(attempt_id='failed',http_status=429,latency_s=.2)] if retry else [])
        attempts.append(dict(attempt_id=attempt,http_status=200,latency_s=1.))
        row=dict(case_id='vehicle_a',calls=[dict(response=response)],http_attempts=attempts,
            http_requests=len(attempts),model_calls=1,tool_calls=0,latency_s=1.5)
        (root/'config.json').write_text(json.dumps(config))
        (root/'results.jsonl').write_text(json.dumps(row)+'\n')
        (root/'http_journal.jsonl').write_text(''.join(json.dumps(dict(event=e,attempt_id=a['attempt_id']))+'\n'
            for a in attempts for e in ('started','finished')))
        return root

    def test_wrapped_response_is_one_usage_record(self):
        usage=dict(prompt_tokens=10,completion_tokens=1,total_tokens=11)
        self.assertEqual(response_usage(dict(usage=usage,raw_response={'usage':usage}))['total_tokens'],11)
        with self.assertRaises(AssertionError):
            response_usage(dict(usage=usage,raw_response={'usage':dict(usage,total_tokens=12)}))

    def test_absent_cache_and_usage_remain_unknown(self):
        self.assertIsNone(response_usage({'raw_response':None}))
        with tempfile.TemporaryDirectory() as temp:
            run=self.make_run(Path(temp)/'r',usage=False)
            value,_=stage_usage(run)
            self.assertEqual(value['responses_without_usage'],1)
            self.assertIsNone(value['all_attempt_token_totals'])
            self.assertIsNone(value['cached_prompt_tokens'])

    def test_retry_keeps_request_cost_without_inventing_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            run=self.make_run(Path(temp)/'r',retry=True)
            value,_=stage_usage(run)
            self.assertEqual(value['http_requests'],2)
            self.assertEqual(value['total_tokens'],11)
            self.assertEqual(value['http_attempts_without_retained_usage'],1)
            self.assertIsNone(value['all_attempt_token_totals'])
            self.assertIsNone(value['cached_prompt_tokens'])

    def test_original_plus_replayed_attempt_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            a=self.make_run(root/'a');b=self.make_run(root/'b')
            with self.assertRaisesRegex(AssertionError,'reuse an HTTP attempt'):
                report([a,b],root/'report.json')
            self.assertFalse((root/'report.json').exists())

    def test_recovered_pair_keeps_prior_response_and_missing_response_distinct(self):
        pair=dict(pair_id='p',event_a='a',event_b='b')
        def response(identifier,tokens):
            return dict(id=identifier,model='model',usage=dict(prompt_tokens=tokens,completion_tokens=1,total_tokens=tokens+1))
        old=dict(pair,error='quota',model_calls=2,tool_calls=1,http_requests=2,latency_s=2.,
            http_attempts=[dict(attempt_id='proposal',http_status=200),dict(attempt_id='quota',http_status=429)],
            calls=[dict(response=response('old',20)),dict(stage='verification')])
        retry=dict(pair,model_calls=1,tool_calls=1,http_requests=1,latency_s=1.,
            http_attempts=[dict(attempt_id='recovered',http_status=200)],calls=[dict(response=response('new',10))])
        merged=merge_records([pair],[old],[retry])
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)
            (run/'config.json').write_text(json.dumps(dict(requested_pair_ids=['p'])))
            (run/'results.jsonl').write_text(json.dumps(merged[0])+'\n')
            (run/'http_journal.jsonl').write_text(''.join(json.dumps(dict(event=e,attempt_id=a['attempt_id']))+'\n'
                for row in (old,retry) for a in row['http_attempts'] for e in ('started','finished')))
            value,_=stage_usage(run)
            self.assertEqual(value['http_requests'],3)
            self.assertEqual(value['total_tokens'],32)
            self.assertEqual(value['retained_responses'],2)
            self.assertEqual(value['call_entries_without_response'],1)
            self.assertEqual(value['http_attempts_without_retained_usage'],1)
            self.assertEqual(value['historical_execution_errors'],1)
            self.assertEqual(value['case_errors'],0)
            self.assertIsNone(value['all_attempt_token_totals'])


if __name__=='__main__':
    unittest.main()
