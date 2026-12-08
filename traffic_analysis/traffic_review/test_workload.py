import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from .short_review import timeline_prompt

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'traffic_analysis/traffic_review_data'


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads((DATA/'workloads/queue_v1/inputs.json').read_text())
        cls.summary=json.loads((DATA/'workloads/queue_v1/preparation.json').read_text())
        cls.events={e['event_id']:e for e in json.loads((DATA/'source_events.json').read_text())['events']}

    def test_queue_includes_definite_events_and_every_task_has_a_target_frame(self):
        cases=self.manifest['cases']
        self.assertEqual(self.summary['prepared_events'],440)
        self.assertEqual(self.summary['already_definite_events_included'],285)
        self.assertEqual(len(cases),880)
        self.assertEqual(len({c['case_id'] for c in cases}),880)
        for case in cases:
            center=self.events[case['event_id']]['session_time_s']
            self.assertEqual(len(case['images']),4)
            self.assertEqual(len({f['source_id'] for f in case['frame_sources']}),4)
            self.assertLess(min(abs(f['session_time_s']-center) for f in case['frame_sources']),.04)

    def test_operational_inputs_have_no_reference_or_model_answers(self):
        forbidden={'reference_label','reference_parent','reference_canonical_id','correct','prediction','review','same_vehicle_event_id'}
        def check(value):
            if isinstance(value,dict):
                self.assertFalse(forbidden&set(value))
                for nested in value.values():check(nested)
            elif isinstance(value,list):
                for nested in value:check(nested)
        check(self.manifest)
        check(json.loads((DATA/'workloads/queue_v1/pairs/inputs.json').read_text()))
        self.assertFalse(self.summary['reference_labels_loaded'])
        self.assertFalse(self.summary['inference_performed'])

    def test_timeline_question_matches_requested_task(self):
        evidence=SimpleNamespace(event=self.events['A:001:-2'])
        status=timeline_prompt(evidence,{'unknown':'Unclear'},'event_validity')
        classification=timeline_prompt(evidence,{'unknown':'Unclear'},'vehicle_class')
        self.assertIn('new vehicle front crossing',status)
        self.assertIn('Classify the entire target traffic unit',classification)
        self.assertNotIn('new vehicle front crossing',classification)


if __name__=='__main__':unittest.main()
