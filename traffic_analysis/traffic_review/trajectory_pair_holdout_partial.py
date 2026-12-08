"""Report completed v8 measurements while Gemma quota blocks the frozen policy."""
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .anchor_holdout_report import audit_http
from .evidence import SourceStore
from .export import export
from .prepare import digest
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, CLIP, POLICY, read, save, verify_policy
from .trajectory_pair_holdout_review import RUNS, POINT_RUN, TYPES, rows, verify_wrapper


def main():
    verify_wrapper()
    verify_policy()
    # Local evaluation binding only. The old loader and all old reports remain
    # unchanged; the new loader permits a terminal uncertainty interval.
    identity.load_reference = load_reference
    from .trajectory_pair_reference import merge_associations
    if not (PACKAGE / CLIP / 'astra_associations.json').exists():
        merge_associations()
    _, clips, units, segments, associations, provenance, receipts = identity.references(PACKAGE)
    quota = read(PACKAGE / 'gemma_quota_interruption.json')
    pair_run = RUNS / 'trajectory_holdout_pairs_v8'
    assert digest(pair_run / 'results.jsonl') == quota['results_sha256']
    assert digest(pair_run / 'http_journal.jsonl') == quota['http_journal_sha256']
    policy = read(PACKAGE / 'frozen_policy.json')
    evidence = {}
    resources = {name: audit_http(run, policy, evidence) for name, run in
                 [('gemma_types', TYPES), ('jev_point_routing', POINT_RUN)]}
    partial = rows(pair_run / 'results.jsonl')
    cfg = read(pair_run / 'config.json')
    assert len(partial) == len({r['pair_id'] for r in partial})
    assert {r['pair_id'] for r in partial} < set(cfg['requested_pair_ids'])
    for name, sha in cfg['code_sha256'].items():
        assert digest(pair_run / 'source' / name) == sha
    journal = rows(pair_run / 'http_journal.jsonl')
    starts = [r for r in journal if r['event'] == 'started']
    ends = [r for r in journal if r['event'] == 'finished']
    ids = [a['attempt_id'] for r in partial for a in r['http_attempts']]
    assert len(starts) == len(ends) == len(ids) == len(set(ids))
    assert {r['attempt_id'] for r in starts} == {r['attempt_id'] for r in ends} == set(ids)
    assert all(r['started_utc'] > policy['frozen_utc'] for r in starts)
    for row in partial:
        assert row['http_requests'] == len(row['http_attempts'])
        for frame in row['evidence']:
            assert digest(Path(frame['path'])) == frame['sha256']
            evidence[frame['path']] = frame['sha256']
    latency = sorted(r['latency_s'] for r in partial)
    resources['gemma_partial_pairs'] = {'planned_records': len(cfg['requested_pair_ids']),
        'records': len(partial), 'case_errors': sum(bool(r.get('error')) for r in partial),
        'not_requested': len(cfg['requested_pair_ids']) - len(partial), 'http_requests': len(ids),
        'unfinished_or_unbound_http_attempts': 0, 'median_latency_s': statistics.median(latency),
        'p95_latency_s': latency[math.ceil(.95 * len(latency)) - 1], 'results_sha256': digest(pair_run / 'results.jsonl')}
    store = SourceStore(CAPTURE / 'review')
    dashboard = RUNS / 'trajectory_holdout_types_only_v8.json'
    payload = export(TYPES, store, CAPTURE / 'review/geometry_audit.json', dashboard)
    assert all(e['scenario']['counted'] and e['scenario']['canonical_event_id'] == e['event_id'] for e in payload['events'])
    score = identity.evaluate(PACKAGE, dashboard, RUNS / 'trajectory_holdout_types_only_identity_v8.json')
    types = identity.task_scores(PACKAGE, TYPES, RUNS / 'trajectory_holdout_partial_type_scores_v8.json')
    pair_details = []
    for row in partial:
        a, b = [associations[row[key]]['unit_reference_id'] for key in ('event_a', 'event_b')]
        label = ('same_unit' if a == b else 'different_units') if a and b else None
        pair_details.append({'pair_id': row['pair_id'], 'reference': label, 'prediction': row.get('prediction'),
                             'error': row.get('error'), 'correct': (not row.get('error') and row.get('prediction') == label) if label else None})
    point_details = []
    for row in rows(POINT_RUN / 'results.jsonl'):
        annotation = associations[row['event_id']]
        prediction = row['prediction'] if row['prediction'] in ('nonvehicle', 'unresolved') else 'physical_vehicle'
        if row.get('error'):
            prediction = None
        point_details.append({'event_id': row['event_id'], 'reference_point_occupancy': annotation['point_occupancy'],
            'predicted_point_occupancy': prediction, 'correct': prediction == annotation['point_occupancy'],
            'raw_prediction': row['prediction'], 'event_unit_reference_id': annotation['unit_reference_id'],
            'event_association_status': annotation['association_status'], 'error': row.get('error')})
    terminal_lower = len(units) + sum(s['possible_additional_vehicles_min'] for s in segments)
    terminal_upper = len(units) + sum(s['possible_additional_vehicles_max'] for s in segments)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'partial_independent_validation_full_pair_policy_pending_gemma_daily_quota',
        'reference_kind': 'astra_model_reference_not_human_gold', 'selection_policy_sha256': digest(POLICY),
        'source_video_sha256': read(CAPTURE / 'capture.json')['video_metadata']['sha256'],
        'source_seconds': sum(c['duration_s'] for c in clips.values()), 'source_events': len(store.events),
        'confirmed_reference_units': len(units), 'reference_count_interval': [terminal_lower, terminal_upper],
        'unresolved_reference_segments': segments, 'primary_reference_provenance': provenance,
        'association_provenance': receipts,
        'event_association_statuses': dict(Counter(a['association_status'] for a in associations.values())),
        'point_occupancy_groups': dict(Counter(a['point_occupancy'] for a in associations.values())),
        'primary_reference_concerns': [{'event_id': key, 'concern': a['reference_concern']}
                                      for key, a in associations.items() if a.get('reference_concern')],
        'automatic_and_types_only_conditions': score['conditions'],
        'gemma_type_scores': types['tasks']['vehicle_class'], 'gemma_type_details': types['details'],
        'partial_pair_scores': {'observed_records': len(pair_details),
            'eligible_observed_records': sum(r['reference'] is not None for r in pair_details),
            'correct_observed_records': sum(r['correct'] is True for r in pair_details),
            'details': pair_details, 'is_complete_policy_evaluation': False,
            'limitation': 'Execution prefix, not a random or complete pair sample; remaining pairs and parent graph are unevaluated.'},
        'jev_exact_point_scores': {'records': len(point_details), 'correct': sum(r['correct'] for r in point_details),
            'groups': {label: {'n': sum(r['reference_point_occupancy'] == label for r in point_details),
                               'correct': sum(r['reference_point_occupancy'] == label and r['correct'] for r in point_details)}
                       for label in ('physical_vehicle', 'nonvehicle', 'unresolved')}, 'details': point_details,
            'nonvehicle_answers': [r['event_id'] for r in point_details if r['raw_prediction'] == 'nonvehicle'],
            'point_accuracy_is_not_whole_event_validity': True},
        'quota_interruption': quota, 'resources': resources,
        'actual_new_http_requests': sum(r['http_requests'] for r in resources.values()), 'evidence_hashes': evidence,
        'qwen_guard_requests': 0, 'new_gemma_trajectory_pair_requests': 0,
        'frozen_full_policy_acceptance': 'not_evaluable_incomplete_candidate_run',
        'completed_type_stage_is_not_pair_policy_acceptance': True, 'dashboard': str(dashboard),
        'dashboard_sha256': digest(dashboard),
        'provisional_speed_estimates': sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in payload['events']),
        'new_astra_task_submissions': 6, 'astra_internal_token_usage_exposed': False,
        'reference_interval_loader_sha256': digest(Path(__file__).with_name('astra_reference_intervals.py')),
        'original_32_evaluated': False, 'absolute_speed_validated': False, 'validated_for_automatic_updates': False,
        'uploaded': False, 'pushed': False, 'deployed': False, 'report_code_sha256': digest(Path(__file__))}
    save(RUNS / 'trajectory_pair_holdout_partial_report_v8.json', report)
    print(json.dumps({k: report[k] for k in ('source_events', 'reference_count_interval', 'gemma_type_scores',
        'event_association_statuses', 'actual_new_http_requests', 'frozen_full_policy_acceptance')}, indent=2))


if __name__ == '__main__':
    main()
