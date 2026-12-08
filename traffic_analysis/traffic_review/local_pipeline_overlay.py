"""Reusable, source-bound accounting for the selected local review policy."""
import copy
import json
from pathlib import Path

from .evidence import SourceStore
from .export import export, aggregate
from .pair_accounting import build, components
from .prepare import digest
from .trajectory_pair_route import read, rows, save


def accepted_pairs(graph):
    return {key for group in graph['components'] for key in group['supporting_pair_ids']}


def veto(events, parent_graph, parent_rows, reviews):
    """Only split existing components; never reactivate previously rejected edges."""
    selected = accepted_pairs(parent_graph)
    indexed = {row['pair_id']: row for row in reviews}
    assert len(indexed) == len(reviews) and set(indexed) == selected
    output = []
    for original in parent_rows:
        row = copy.deepcopy(original)
        key = row['pair_id']
        if key not in selected:
            if row['prediction'] == 'same_unit':
                row['prior_pair_prediction'] = 'same_unit'
                row['prediction'] = 'unknown'
                row['guard_reason'] = 'previously_rejected_parent_positive_cannot_reactivate'
            output.append(row)
            continue
        review = indexed[key]
        assert row['prediction'] == 'same_unit'
        assert all(row[k] == review[k] for k in ('event_a', 'event_b'))
        assert review.get('error') or review['prediction'] in ('same_unit', 'different_units', 'unknown')
        row['prior_pair_prediction'] = row['prediction']
        row['prediction'] = 'same_unit' if not review.get('error') and review['prediction'] == 'same_unit' else 'unknown'
        row['guard_reason'] = 'native_trajectory_confirmed' if row['prediction'] == 'same_unit' else 'native_trajectory_veto'
        row['decision_origin'] = 'derived_parent_positive_and_native_trajectory_confirmation'
        row['native_guard_review'] = copy.deepcopy(review)
        row['prediction_is_validated'] = False
        row['evidence'].extend(dict(f, id='guard_' + f['id']) for f in review['evidence'])
        row['calls'].extend(dict(c, stage='native_trajectory_guard', visible_ids=['guard_' + k for k in c['visible_ids']]) for c in review['calls'])
        row['http_attempts'].extend(review['http_attempts'])
        row['tool_trace'].extend(review['tool_trace'])
        for key in ('model_calls', 'tool_calls', 'http_requests', 'latency_s'):
            row[key] += review[key]
        row['latency_note'] = 'Sum of separately measured retained source operations; not a new end-to-end timing.'
        output.append(row)
    graph = components(events, output)
    assert accepted_pairs(graph) <= selected
    for group in graph['components']:
        assert len({parent_graph['canonical'][key] for key in group['members']}) == 1
    assert sum(k == v for k, v in graph['canonical'].items()) >= sum(k == v for k, v in parent_graph['canonical'].items())
    return output, graph


def combine(source, type_run, pair_run, output, policy_sha256, replay=False):
    """Preserve source records and expose only experimental type/count changes."""
    assert not output.exists()
    store = SourceStore(source)
    ledger = output / 'accounting'
    pair_payload = build(pair_run, store, ledger)
    typed, derived = rows(type_run / 'results.jsonl'), rows(ledger / 'results.jsonl')
    config = read(type_run / 'config.json')
    combined = output / 'combined'
    save(combined / 'config.json', dict(dataset_id=config['dataset_id'], benchmark_kind='frozen_local_policy_candidate',
        backend='jev_types_qwen_pairs_jev_synchronized_guard', mode='combined_local_policy',
        source_manifest_sha256=config['source_manifest_sha256'], track_bank_sha256=config['track_bank_sha256'],
        type_labels=config['type_labels'], requested_case_ids=[r['case_id'] for r in typed + derived],
        selected_policy_sha256=policy_sha256, assembly_code_sha256=digest(Path(__file__)),
        source_runs={str(p):digest(p/'results.jsonl') for p in (type_run,pair_run,ledger)}))
    (combined/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in typed+derived))
    payload = export(combined,store,source/'geometry_audit.json',combined/'dashboard_review.json')
    paired = {e['event_id']:e for e in pair_payload['events']}
    assert len(payload['events']) == len(paired) == len(store.events)
    for event in payload['events']:
        state = paired[event['event_id']]['scenario']
        for key in ('counted','canonical_event_id','lane','session_time_s','provisional_mph','speed_status'):
            assert event['scenario'][key] == state[key]
        for key in ('class_identity_binding','crossing_time_status'):
            if key in state:
                event['scenario'][key] = state[key]
                assert event['scenario']['provisional_mph'] is None
    pair_rows = rows(pair_run/'results.jsonl')
    total = sum(r.get('http_requests',0) for r in typed+pair_rows)
    payload['pair_review'] = pair_payload['pair_review']
    payload['selected_policy_resource_usage'] = dict(
        type_model_operations=sum(r['model_calls'] for r in typed),
        pair_and_guard_model_operations=sum(r['model_calls'] for r in pair_rows),
        http_requests=total, actual_new_http_requests=0 if replay else total,
        saved_answer_replay=replay, note='Each source HTTP attempt is counted once; derived identity rows add no calls.')
    (combined/'dashboard_review.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    return payload


def apply_crossings(parent, decisions, unit_manifest, run_path, results_sha256, policy_sha256, replay=False):
    """Override canonical lane/time only; unresolved units keep their counts."""
    expected = {c['case_id']:c for c in unit_manifest['cases']}
    indexed = {r['case_id']:r for r in decisions}
    assert len(expected) == len(indexed) == len(decisions) and set(expected) == set(indexed)
    assert not any(r.get('error') for r in decisions), 'Do not publish a partially failed stage'
    payload = copy.deepcopy(parent)
    by_id = {e['event_id']:e for e in payload['events']}
    roots = set()
    for row in decisions:
        case = expected[row['case_id']]
        root = row['canonical_event_id']
        assert root == case['canonical_event_id'] and row['members'] == case['members'] and root not in roots
        roots.add(root)
        assert all(by_id[key]['scenario']['canonical_event_id'] == root for key in case['members'])
        state = by_id[root]['scenario']
        assert state['counted'] and state['provisional_mph'] is None
        resolved = row['status'] == 'model_proposed_crossing'
        if resolved:
            assert row['lane'] in ('L1','L2','L3','L4','L5')
            assert row['crossing_interval_s'][0] <= row['crossing_time_s'] <= row['crossing_interval_s'][1]
        else:
            assert row['status'] == 'unknown'
        state.update(lane=row['lane'] if resolved else 'unknown',
            session_time_s=row['crossing_time_s'] if resolved else None,
            crossing_interval_s=row['crossing_interval_s'] if resolved else None,
            crossing_time_status='model_front_crossing_interval_unvalidated' if resolved else 'unit_front_crossing_unresolved',
            lane_status='model_front_proposal_unvalidated' if resolved else 'unit_front_lane_unresolved',
            unit_crossing_review=dict(run=str(run_path),case_id=row['case_id'],results_sha256=results_sha256,
                selected_alias=row['selected_alias'],selected_track_id=row.get('selected_candidate',{}).get('track_id')))
    before = {e['event_id']:e for e in parent['events']}
    for event in payload['events']:
        old = before[event['event_id']]
        assert event['baseline'] == old['baseline'] and event['session_time_s'] == old['session_time_s']
        for field in ('counted','canonical_event_id','vehicle_class','provisional_mph','speed_status'):
            assert event['scenario'][field] == old['scenario'][field]
    counted = [e['scenario'] for e in payload['events'] if e['scenario']['counted']]
    lanes = ['L1','L2','L3','L4','L5'] + (['unknown'] if any(e['lane']=='unknown' for e in counted) else [])
    payload['scenario_aggregates'] = aggregate(counted,parent['scenario_aggregates']['observed_seconds'],lanes)
    assert payload['scenario_aggregates']['vehicles'] == parent['scenario_aggregates']['vehicles']
    assert payload['scenario_aggregates']['classes'] == parent['scenario_aggregates']['classes']
    total = sum(r['http_requests'] for r in decisions)
    usage = dict(parent['selected_policy_resource_usage'])
    usage.update(parent_http_requests=parent['selected_policy_resource_usage']['http_requests'],
        unit_crossing_http_requests=total,unit_crossing_model_operations=sum(r['model_calls'] for r in decisions),
        http_requests=parent['selected_policy_resource_usage']['http_requests']+total,
        actual_new_http_requests=0 if replay else parent['selected_policy_resource_usage']['actual_new_http_requests']+total,
        saved_answer_replay=replay,note='All selected stage attempts are counted once; source replay is explicitly distinguished from new inference.')
    payload['selected_policy_resource_usage'] = usage
    payload['unit_front_crossing_review'] = dict(selected_policy_sha256=policy_sha256,backend='qwen',
        semantics='Explicit scenario lane/time overrides; source timestamps remain intact.',
        selected_units=len(decisions),resolved_units=sum(r['status']=='model_proposed_crossing' for r in decisions),
        original_count_graph_preserved=True)
    return payload
