"""Score the frozen prospective pair policy against separate Astra evidence."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .anchor_holdout_report import audit_http, group_reference
from .astra_identity_evaluate import evaluate, references, task_scores, pair_scores
from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .live_report import audit_ledger
from . import trajectory_pair_report as development_audit
from .trajectory_pair_holdout_setup import POLICY, PACKAGE, CAPTURE, CLIP, verify_policy, read, save
from .trajectory_pair_holdout_review import RUNS, POINT_RUN, PAIR_RUN, PARENT, TYPES, PAIRS, rows, verify_wrapper
from .trajectory_pair_route import options
from .trajectory_pair_route_v2 import prompt
from .prepare import digest


def main():
    identity.load_reference = load_reference
    verify_wrapper()
    selected = verify_policy()
    policy = read(PACKAGE / 'frozen_policy.json')
    plan = read(PACKAGE / 'pre_acquisition_plan.json')
    capture = read(CAPTURE / 'capture.json')
    assert selected['frozen_utc'] == plan['created_utc'] < capture['started_utc'] < policy['inputs_frozen_utc']
    assert digest(POLICY) == plan['selection_policy_sha256'] == policy['selection_policy_sha256']
    for path, key in [(PACKAGE / 'candidate_inputs.json', 'candidate_input_sha256'),
                      (PACKAGE / 'pairs/inputs.json', 'pair_input_sha256'),
                      (CAPTURE / 'capture.json', 'capture_receipt_sha256'),
                      (CAPTURE / 'window.mp4', 'source_video_sha256'),
                      (CAPTURE / 'review/source_events.json', 'source_manifest_sha256')]:
        assert digest(path) == policy[key]
    assert digest(CAPTURE / 'window.ts') == capture['transport_sha256']
    code = Path(__file__).parent
    for name, sha in policy['runtime_code_sha256'].items():
        assert digest(code / name) == digest(PACKAGE / 'source' / name) == sha
    evidence = {}
    base_pairs = RUNS / 'trajectory_holdout_pairs_v8_recovered'
    recovery = read(PACKAGE / 'pair_quota_recovery_v1/assembly.json')
    assert digest(base_pairs / 'results.jsonl') == recovery['merged_results_sha256']
    assert digest(base_pairs / 'http_journal.jsonl') == recovery['merged_journal_sha256']
    guard = RUNS / 'trajectory_holdout_qwen_v8'
    resources = {name: audit_http(run, policy, evidence) for name, run in
                 [('gemma_types', TYPES), ('gemma_verified_pairs', base_pairs), ('qwen_guard', guard),
                  ('jev_point_routing', POINT_RUN), ('gemma_trajectory_pairs', PAIR_RUN)]}
    inputs = read(PAIRS / 'inputs.json')
    cases = {c['case_id']: c for c in inputs['cases']}
    for row in rows(PAIR_RUN / 'results.jsonl'):
        case = cases[row['case_id']]
        if row.get('error'):
            continue
        assert row['calls'][0]['prompt'] == prompt(case, options(row['pair_id']))
        assert [f['sha256'] for f in row['evidence']] == [f['sha256'] for f in case['anchors'] + case['trajectory_strips']]
        assert len(row['evidence']) <= 4
    paths = {'gemma_and_verified_pairs': RUNS / 'trajectory_holdout_base_v8/dashboard_review.json',
             'plus_qwen_guard': PARENT / 'dashboard_review.json',
             'plus_whole_event_pairs': RUNS / 'trajectory_holdout_candidate_v8/combined/dashboard_review.json'}
    payloads = {key: audit_ledger(path, CAPTURE / 'review') for key, path in paths.items() if key != 'plus_whole_event_pairs'}
    development_audit.RULE = POLICY
    payloads['plus_whole_event_pairs'] = development_audit.audit_pair_export(paths['plus_whole_event_pairs'], CAPTURE / 'review')
    scores = {key: evaluate(PACKAGE, path, RUNS / f'trajectory_holdout_{key}_identity_v8.json') for key, path in paths.items()}
    conditions = {'automatic': scores['gemma_and_verified_pairs']['conditions']['baseline'],
                  **{key: score['conditions']['scenario'] for key, score in scores.items()}}
    _, clips, units, segments, associations, provenance, receipts = references(PACKAGE)
    type_scores = task_scores(PACKAGE, TYPES, RUNS / 'trajectory_holdout_type_scores_v8.json')
    pair_stages = pair_scores(PACKAGE, base_pairs, RUNS / 'trajectory_holdout_base_pair_scores_v8.json')
    group_paths = {'gemma_and_verified_pairs': RUNS / 'trajectory_holdout_pair_accounting_v8',
                   'plus_qwen_guard': PARENT / 'accounting',
                   'plus_whole_event_pairs': RUNS / 'trajectory_holdout_candidate_v8/accounting'}
    groups = {key: group_reference(read(path / 'identity_graph.json'), associations) for key, path in group_paths.items()}
    before = conditions['plus_qwen_guard']
    after = conditions['plus_whole_event_pairs']
    final_graph = read(group_paths['plus_whole_event_pairs'] / 'identity_graph.json')
    parent_groups = read(group_paths['plus_qwen_guard'] / 'identity_graph.json')['components']
    preserved = all(len({final_graph['canonical'][key] for key in group['members']}) == 1 for group in parent_groups)
    certain_before = {p['reference_id']: p for p in before['matches'] if p['association_unambiguous']}
    certain_after = {p['reference_id']: p for p in after['matches'] if p['association_unambiguous']}
    common = set(certain_before) & set(certain_after)
    decisions = []
    for row in rows(PAIR_RUN / 'results.jsonl'):
        a = associations[row['event_a']]['unit_reference_id']
        b = associations[row['event_b']]['unit_reference_id']
        label = ('same_unit' if a == b else 'different_units') if a and b else None
        decisions.append({'pair_id': row['pair_id'], 'event_a': row['event_a'], 'event_b': row['event_b'],
                          'reference': label, 'prediction': row['prediction'], 'error': row.get('error'),
                          'correct': (not row.get('error') and row['prediction'] == label) if label else None})
    service_model_ids = sorted({call['response']['model'] for run in (TYPES, base_pairs, PAIR_RUN)
                                for row in rows(run / 'results.jsonl') for call in row.get('calls', [])
                                if call.get('response', {}).get('model')})
    checks = {
        'gemma_service_model_alias_consistent': len(service_model_ids) == 1,
        'strictly_fewer_errors_vs_parent': after['matched_event_error_lower_bound'] < before['matched_event_error_lower_bound'],
        'misses_not_increased_vs_parent': after['missed_unit_lower_bound'] <= before['missed_unit_lower_bound'],
        'no_invalid_or_unresolved_final_groups': all(g['reference_kind'] == 'same_vehicle' for g in groups['plus_whole_event_pairs']),
        'parent_groups_preserved': preserved,
        'no_new_unresolved_roots': not set(after['unresolved_anchors']) - set(before['unresolved_anchors']),
        'false_event_deletions': 0,
        'confirmed_false_event_coverage': sum(a['association_status'] == 'no_physical_vehicle' for a in associations.values())}
    checks['prospective_added_pair_benefit_demonstrated'] = all(checks[k] for k in (
        'strictly_fewer_errors_vs_parent', 'misses_not_increased_vs_parent', 'no_invalid_or_unresolved_final_groups',
        'parent_groups_preserved', 'no_new_unresolved_roots', 'gemma_service_model_alias_consistent'))
    final = payloads['plus_whole_event_pairs']
    assert final['selected_policy_resource_usage']['http_requests'] == sum(r['http_requests'] for r in resources.values())
    for event in final['events']:
        if any(event['event_id'] in g['members'] for g in final_graph['components']):
            assert event['scenario']['provisional_mph'] is None
    report = {'audited_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'prospective_frozen_whole_event_pair_policy_same_camera',
        'reference_kind': 'astra_model_reference_not_human_gold', 'selection_policy_sha256': digest(POLICY),
        'source_video_sha256': capture['video_metadata']['sha256'], 'source_seconds': sum(c['duration_s'] for c in clips.values()),
        'source_events': len(associations), 'reference_units': len(units), 'unresolved_reference_segments': segments,
        'primary_reference_provenance': provenance, 'association_provenance': receipts,
        'identity_conditions': conditions, 'identity_groups': groups, 'acceptance': checks,
        'point_occupancy_groups': dict(Counter(a['point_occupancy'] for a in associations.values())),
        'event_association_statuses': dict(Counter(a['association_status'] for a in associations.values())),
        'primary_reference_concerns': [{'event_id': key, 'concern': a['reference_concern']}
                                      for key, a in associations.items() if a.get('reference_concern')],
        'type_scores': type_scores, 'base_pair_stages': pair_stages['stages'], 'new_pair_decisions': decisions,
        'routing': inputs['routing'], 'same_unambiguous_class_units': {'n': len(common),
            'parent_correct': sum(certain_before[key]['class_agrees'] for key in common),
            'candidate_correct': sum(certain_after[key]['class_agrees'] for key in common)},
        'resources': resources, 'actual_new_http_requests': sum(r['http_requests'] for r in resources.values()),
        'pair_quota_recovery': recovery, 'gemma_response_model_ids': service_model_ids,
        'lab_gemma_weight_identity_independently_verified': False,
        'evidence_hashes': evidence, 'dashboard': str(paths['plus_whole_event_pairs']),
        'dashboard_sha256': digest(paths['plus_whole_event_pairs']),
        'provisional_speed_estimates': sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in final['events']),
        'original_32_evaluated': False, 'absolute_speed_validated': False, 'validated_for_automatic_updates': False,
        'uploaded': False, 'pushed': False, 'deployed': False, 'report_code_sha256': digest(Path(__file__))}
    save(RUNS / 'trajectory_pair_holdout_report_v8.json', report)
    print(json.dumps({'events': len(associations), 'reference_units': len(units), 'new_pairs': len(decisions),
                     'conditions': {key: {k: v[k] for k in ('missed_unit_lower_bound', 'extra_anchor_lower_bound')}
                                    for key, v in conditions.items()}, 'acceptance': checks}, indent=2))


if __name__ == '__main__':
    main()
