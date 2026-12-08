import json
import tempfile
import unittest
from pathlib import Path

from .component_overlay import build


class ComponentOverlayTests(unittest.TestCase):
    def test_new_root_without_initial_type_does_not_invent_a_model_call_or_reuse_status(self):
        runs=Path('traffic_analysis/traffic_review_runs')
        source=runs/'live_direct_gemma_v3'
        config=json.loads((source/'config.json').read_text())
        raw=[json.loads(s) for s in (source/'results.jsonl').read_text().splitlines()]
        removed=next(r for r in raw if r['event_id']=='B:live_v3:184')
        subset=[r for r in raw if r is not removed]
        status=dict(removed,case_id='status_control',task='event_validity',prediction='independent_vehicle')
        subset.append(status)
        config['requested_case_ids']=[r['case_id'] for r in subset]
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)/'base';base.mkdir()
            (base/'config.json').write_text(json.dumps(config))
            (base/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in subset))
            output=Path(temp)/'combined'
            payload=build(base,runs/'gemma_component_types_live_development_v3',runs/'live_verified_pairs_v3',
                          runs/'live_pair_accounting_v3',Path('traffic_analysis/traffic_review_data/live_holdout_v3/review'),output)
            assembled=[json.loads(s) for s in (output/'type_stages/results.jsonl').read_text().splitlines()]
            self.assertEqual(len(assembled),20)
            self.assertTrue(all(r['task']=='vehicle_class' for r in assembled))
            target=next(r for r in assembled if r['event_id']=='B:live_v3:184')
            self.assertEqual(target['http_requests'],1)
            self.assertEqual(sum(r['http_requests'] for r in assembled),21)
            self.assertEqual(payload['selected_policy_resource_usage']['http_requests'],54)
            self.assertEqual(payload['scenario_aggregates']['vehicles'],34)


if __name__=='__main__':unittest.main()
