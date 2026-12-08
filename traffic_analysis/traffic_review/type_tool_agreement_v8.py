"""Measure a fixed conservative short/timeline agreement rule without new calls."""
import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .evidence import SourceStore
from .export import export
from .local_type_compare_v8 import DATA as COMPARISON, RUNS, BACKENDS, verify
from .prepare import digest
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, read, save
from .trajectory_pair_holdout_review import rows

DATA = Path('traffic_analysis/traffic_review_data/type_tool_agreement_v8')


def prepare():
    verify()
    assert not DATA.exists()
    progress = {}
    for backend in BACKENDS:
        path = RUNS / f'local_type_{backend}_timeline_v8/results.jsonl'
        progress[backend] = len(path.read_text().splitlines()) if path.exists() else 0
    save(DATA / 'rule.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        rule='Retain the label only if short and timeline labels agree; otherwise output unknown. Errors cannot form an accepted combined record.',
        condition='Same backend for both calls; apply to all 77 cases, without confidence thresholds or reference-label filtering.',
        scope='posthoc_development_rule_after_short_results_known', independent_policy_acceptance=False,
        timeline_progress_at_rule_freeze=progress, comparison_plan_sha256=digest(COMPARISON / 'plan.json'),
        additional_model_operations=0, deployed_policy_model_operations_per_case=2,
        source_code_sha256=digest(Path(__file__)),
        unknown_origin='deterministic cross-view disagreement, not a new model answer',
        new_gemma_requests=0, original_frozen_v8_policy_changed=False))
    (DATA / 'source.py').write_bytes(Path(__file__).read_bytes())


def assemble():
    verify()
    rule = read(DATA / 'rule.json')
    assert digest(Path(__file__)) == digest(DATA / 'source.py') == rule['source_code_sha256']
    identity.load_reference = load_reference
    store = SourceStore(CAPTURE / 'review')
    baseline = read(RUNS / 'trajectory_pair_holdout_partial_report_v8.json')
    results = {}
    for backend in BACKENDS:
        short_run = RUNS / f'local_type_{backend}_short_v8'
        timeline_run = RUNS / f'local_type_{backend}_timeline_v8'
        output = RUNS / f'local_type_{backend}_agreement_v8'
        assert not output.exists()
        config = read(short_run / 'config.json')
        before = {r['case_id']: r for r in rows(short_run / 'results.jsonl')}
        after = {r['case_id']: r for r in rows(timeline_run / 'results.jsonl')}
        assert set(before) == set(after) == set(config['requested_case_ids']) and len(before) == 77
        combined, changes = [], []
        for case_id in config['requested_case_ids']:
            a, b = before[case_id], after[case_id]
            assert not a.get('error') and not b.get('error')
            assert a['event_id'] == b['event_id'] and a['task'] == b['task'] == 'vehicle_class'
            old_frames = {f['id']: f for f in a['evidence']}
            new_frames = {f['id']: f for f in b['evidence']}
            assert all(new_frames[key]['sha256'] == f['sha256'] for key, f in old_frames.items())
            row = copy.deepcopy(b)
            row.update(prediction=a['prediction'] if a['prediction'] == b['prediction'] else 'unknown',
                mode='short_timeline_agreement', decision_origin='deterministic_cross_view_agreement',
                source_predictions={'short': a['prediction'], 'timeline': b['prediction']},
                calls=a['calls'] + b['calls'], model_calls=a['model_calls'] + b['model_calls'],
                http_attempts=a['http_attempts'] + b['http_attempts'],
                http_requests=a['http_requests'] + b['http_requests'],
                latency_s=a['latency_s'] + b['latency_s'],
                latency_note='Sum of two separately measured case durations; not a measured deployed response latency.',
                derived_no_new_inference=True)
            combined.append(row)
            if row['prediction'] != a['prediction']:
                changes.append(row['event_id'])
        cfg = dict(config, mode='short_timeline_agreement', decision_rule_sha256=digest(DATA / 'rule.json'),
            source_runs={str(p): digest(p / 'results.jsonl') for p in (short_run, timeline_run)},
            derivation_code_sha256=digest(Path(__file__)), additional_http_requests=0)
        save(output / 'config.json', cfg)
        (output / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in combined))
        (output / 'http_journal.jsonl').write_bytes((short_run / 'http_journal.jsonl').read_bytes() + (timeline_run / 'http_journal.jsonl').read_bytes())
        payload = export(output, store, CAPTURE / 'review/geometry_audit.json', output / 'dashboard_review.json')
        score = identity.task_scores(PACKAGE, output, output / 'astra_task_evaluation.json')
        count = identity.evaluate(PACKAGE, output / 'dashboard_review.json', output / 'astra_identity_evaluation.json')
        for field in ('counted_anchors', 'missed_unit_lower_bound', 'extra_anchor_lower_bound', 'lane_agreements'):
            assert count['conditions']['scenario'][field] == baseline['automatic_and_types_only_conditions']['scenario'][field]
        results[backend] = dict(type_scores=score['tasks']['vehicle_class'], details=score['details'],
            changed_from_short_event_ids=changes, unknown_origin=rule['unknown_origin'],
            new_http_requests=0, selected_measured_http_requests=sum(r['http_requests'] for r in combined),
            dashboard=str(output / 'dashboard_review.json'), dashboard_sha256=digest(output / 'dashboard_review.json'),
            results_sha256=digest(output / 'results.jsonl'), source_runs=cfg['source_runs'])
    save(RUNS / 'type_tool_agreement_report_v8.json', dict(
        assembled_utc=datetime.now(timezone.utc).isoformat(), rule_sha256=digest(DATA / 'rule.json'),
        scope=rule['scope'], independent_prospective_acceptance=False, new_model_http_requests=0,
        conditions=results, original_32_evaluated=False, absolute_speed_validated=False,
        validated_for_automatic_updates=False, derivation_code_sha256=digest(Path(__file__))))
    print(json.dumps({b: r['type_scores'] for b, r in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'assemble'))
    args = parser.parse_args()
    {'prepare': prepare, 'assemble': assemble}[args.action]()
