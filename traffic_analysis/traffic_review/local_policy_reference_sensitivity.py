"""Supplement primary evaluation with reference and unresolved-member sensitivity."""
import argparse
from collections import defaultdict
from pathlib import Path

from .local_policy_evaluate import score
from .local_review_pipeline import utc, verify
from .prepare import digest
from .reference_counter_sensitivity_v10 import variants
from .trajectory_pair_route import read, save


def membership_audit(payload, associations, condition, scored):
    members = defaultdict(list)
    events = {e['event_id']: e for e in payload['events']}
    for key, event in events.items():
        root = key if condition == 'baseline' else event[condition]['canonical_event_id']
        members[root].append(key)
    groups = []
    supported = set()
    for root, keys in members.items():
        if not events[root][condition]['counted']:
            continue
        unresolved = [k for k in keys if associations.get(k, {}).get('unit_reference_id') is None]
        refs = sorted({associations[k]['unit_reference_id'] for k in keys if k not in unresolved})
        valid = not unresolved and len(refs) == 1
        if valid:
            supported.add(root)
        groups.append(dict(root=root, members=keys, reference_ids=refs,
            unresolved_members=unresolved, all_members_supported_as_one_unit=valid))
    merged = [g for g in groups if len(g['members']) > 1]
    strict = [r for r in scored['time_details'] if r['association_unambiguous'] and r['event_id'] in supported]
    return dict(accepted_merge_groups=merged,
        merge_groups_with_unresolved_members=[g['root'] for g in merged if g['unresolved_members']],
        merge_groups_with_multiple_known_units=[g['root'] for g in merged if len(g['reference_ids']) > 1],
        all_counted_groups_with_unresolved_members=[g['root'] for g in groups if g['unresolved_members']],
        strict_matched_units=len(strict), strict_lane_agreements=sum(r['lane_agrees'] for r in strict),
        strict_time_evaluable_units=sum(r['time_error_s'] is not None for r in strict),
        strict_timing_details=strict,
        meaning='Strict lane/time subset requires every group member to bind to the same known unit, including suppressed children.')


def evaluate(package, run, output, baseline_only=False):
    assert not output.exists()
    policy = Path(read(package / 'pre_acquisition_plan.json')['selection_policy'])
    verify(policy)
    refs = variants(package)
    if baseline_only:
        source = Path(read(package / 'candidate_inputs.json')['source_data'])
        ledger = read(source / 'source_events.json')
        baseline = read(source / 'baseline_events.json')
        assert digest(source / 'source_events.json') == read(package / 'frozen_inputs.json')['source_manifest_sha256']
        payload = dict(events=[dict(e, baseline=dict(baseline[e['event_id']], counted=True)) for e in ledger['events']])
        conditions = {'automatic_source': (payload, 'baseline')}
        input_hashes = {str(source / name): digest(source / name) for name in ('source_events.json', 'baseline_events.json')}
    else:
        receipt = read(run / 'pipeline_receipt.json')
        assert receipt['status'] == 'completed' and receipt['policy_sha256'] == digest(policy)
        assert digest(run / 'dashboard_review.json') == receipt['dashboard_sha256']
        # The frozen evaluator must finish first; its primary results are retained.
        primary = run / 'evaluation_primary_v1'
        assert read(primary / 'report.json')['dashboard_sha256'] == receipt['dashboard_sha256']
        paths = {'automatic_source': run / 'dashboard_review.json',
            'jev_types_qwen_pairs': primary / 'base_type_pair/combined/dashboard_review.json',
            'plus_jev_synchronized_guard': run / 'guarded/combined/dashboard_review.json',
            'plus_qwen_front_crossings': run / 'dashboard_review.json'}
        conditions = {key: (read(path), 'baseline' if key == 'automatic_source' else 'scenario') for key, path in paths.items()}
        input_hashes = {str(path): digest(path) for path in set(paths.values())}
    results = {}
    for name, reference in refs.items():
        _, clips, units, segments, associations, _, _ = reference
        results[name] = {}
        for key, (payload, condition) in conditions.items():
            result = score(payload, units, associations, clips, segments, condition)
            result['membership_audit'] = membership_audit(payload, associations, condition, result)
            result['signed_count_difference'] = result['counted_anchors'] - result['reference_units']
            results[name][key] = result
    if not baseline_only:
        frozen = read(run / 'evaluation_primary_v1/report.json')['conditions']
        for name, original in frozen.items():
            actual = results['primary_471'][name]
            assert all(actual[k] == v for k, v in original.items()), name
    report = dict(completed_utc=utc(), baseline_only=baseline_only, reference_variants=results,
        evaluation='Post-hoc reference and membership sensitivity; frozen primary scoring remains unchanged.',
        inputs_sha256=input_hashes, code_sha256=digest(Path(__file__)),
        reference_sidecar_sha256=digest(package / 'count_reference_countercheck/sensitivity_sidecar.json'),
        count_metric='Optimistic missed/extra lower bounds, not fully resolved error rates.',
        new_model_requests=0, original_32_evaluated=False, absolute_speed_validated=False,
        automatic_updates_allowed=False)
    save(output, report)
    print({v: {c: {k: r[k] for k in ('reference_units', 'counted_anchors', 'missed_unit_lower_bound',
        'extra_anchor_lower_bound', 'unambiguous_unit_matches')} for c, r in conditions.items()} for v, conditions in results.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--baseline-only', action='store_true')
    a = p.parse_args()
    evaluate(a.package, a.run, a.output, a.baseline_only)
