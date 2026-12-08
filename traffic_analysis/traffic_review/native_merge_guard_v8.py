"""Test native-trajectory vetoes of accepted Qwen merges on reused v8 data."""
import argparse
import copy
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .anchor_holdout_report import audit_http, group_reference
from .astra_reference_intervals import load_reference
from .evidence import SourceStore
from .export import export
from .local_pair_qwen_v8 import PAIR_RUN, LEDGER, verify as verify_parent
from .local_pair_qwen_report_v8 import audit_local_export
from .pair_accounting import build, components
from .prepare import digest
from .trajectory_pair_holdout_setup import CAPTURE, PACKAGE, read, save
from .trajectory_pair_holdout_review import RUNS, rows
from .trajectory_pair_route_v3 import prepare as prepare_evidence

DATA = Path('traffic_analysis/traffic_review_data/native_merge_guard_v8')
TYPES = RUNS / 'local_type_jev_short_v8'
REPORT = RUNS / 'native_merge_guard_report_v8.json'
BACKENDS = ('qwen', 'jev')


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


def prepare():
    verify_parent()
    assert not DATA.exists(), 'Preserve an existing experiment'
    store = SourceStore(CAPTURE / 'review')
    original = rows(PAIR_RUN / 'results.jsonl')
    graph = read(LEDGER / 'identity_graph.json')
    assert graph == components(store.events, original)
    selected = accepted_pairs(graph)
    pairs = [{k: row[k] for k in ('pair_id', 'event_a', 'event_b')} for row in original if row['pair_id'] in selected]
    assert len(pairs) == 18
    # Exercise the actual parent graph at both endpoints and for each single veto.
    stubs = [dict(p, prediction='same_unit', evidence=[], calls=[], http_attempts=[], tool_trace=[],
                  model_calls=0, tool_calls=0, http_requests=0, latency_s=0) for p in pairs]
    assert veto(store.events, graph, original, stubs)[1]['canonical'] == graph['canonical']
    rejected = [dict(r, prediction='unknown') for r in stubs]
    assert all(k == v for k, v in veto(store.events, graph, original, rejected)[1]['canonical'].items())
    for key in selected:
        veto(store.events, graph, original, [dict(r, prediction='unknown') if r['pair_id'] == key else r for r in stubs])
    save(DATA / 'pairs.json', dict(dataset_id='native_merge_guard_development_v8', source_data=str(CAPTURE / 'review'),
        source_manifest_sha256=digest(CAPTURE / 'review/source_events.json'), pairs=pairs))
    prepare_evidence(DATA / 'pairs.json', DATA / 'prepared')
    files = [Path(__file__), Path(__file__).with_name('pair_accounting.py'), Path(__file__).with_name('export.py'),
             Path(__file__).with_name('local_pair_qwen_report_v8.py')]
    protected = [PAIR_RUN / 'results.jsonl', PAIR_RUN / 'http_journal.jsonl', LEDGER / 'identity_graph.json',
        TYPES / 'results.jsonl', RUNS / 'local_pair_qwen_report_v8.json', RUNS / 'local_pair_qwen_integrity_v8.json',
        RUNS / 'local_jev_qwen_report_v8.json', PACKAGE / 'live_v8/astra_reference.json', PACKAGE / 'live_v8/astra_associations.json']
    save(DATA / 'plan.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='posthoc_development_native_trajectory_veto_of_existing_qwen_merges',
        selection='All positive edges supporting structurally accepted parent components; no reference-label filtering.',
        pairs=len(pairs), backends=list(BACKENDS), planned_new_http_operations=len(pairs) * len(BACKENDS),
        rule='Keep a selected parent same_unit edge only when the guard returns same_unit without error. All other guard decisions veto the edge to unknown. Suppress all previously rejected parent positives. Rebuild with unchanged contradiction and three-second checks. Never add edges, delete standalone events, or change source times/lanes.',
        primary_type_backend='existing_JEV_short', conditions=['qwen_guard', 'jev_guard'],
        acceptance='Fewer identity-based misses plus extras than baseline, no more misses than baseline, and no known false merge components. Report type, lane, crossing time, and speed eligibility separately.',
        source_manifest_sha256=digest(CAPTURE / 'review/source_events.json'),
        prepared_sha256=digest(DATA / 'prepared/inputs.json'), pair_manifest_sha256=digest(DATA / 'pairs.json'),
        prior_parent_and_reference_results_known=True, guard_answers_seen_before_freeze=False,
        candidate_receives_reference_labels=False, independent_prospective_acceptance=False,
        endpoint_and_single_veto_graph_checks_passed=2 + len(selected),
        new_gemma_http_requests_planned=0, new_astra_tasks_planned=0,
        code_sha256={p.name: digest(p) for p in files}, protected_sha256={str(p): digest(p) for p in protected}))
    for path in files:
        target = DATA / 'source' / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    print(json.dumps({'pairs': len(pairs), 'planned_local_operations': 2 * len(pairs), 'graph_checks': 2 + len(selected)}))


def verify():
    verify_parent()
    plan = read(DATA / 'plan.json')
    for name, sha in plan['code_sha256'].items():
        assert digest(Path(__file__).with_name(name)) == digest(DATA / 'source' / name) == sha
    for name, sha in plan['protected_sha256'].items():
        assert digest(Path(name)) == sha, name
    assert digest(DATA / 'prepared/inputs.json') == plan['prepared_sha256']
    assert digest(DATA / 'pairs.json') == plan['pair_manifest_sha256']
    return plan


def run(backend):
    verify()
    output = RUNS / f'native_merge_guard_{backend}_v8'
    assert not output.exists(), 'Preserve an existing request history'
    subprocess.run(['.venv-client/bin/python', '-m', 'traffic_analysis.traffic_review.trajectory_pair_route_v3',
        'run', '--data', str(DATA / 'prepared'), '--backend', backend, '--condition', 'trajectory', '--output', str(output)], check=True)


def assemble(backend, plan, store, resources):
    root = RUNS / f'native_merge_guard_{backend}_scenario_v8'
    assert not root.exists()
    parent, graph = rows(PAIR_RUN / 'results.jsonl'), read(LEDGER / 'identity_graph.json')
    guard_run = RUNS / f'native_merge_guard_{backend}_v8'
    reviews = rows(guard_run / 'results.jsonl')
    merged, expected = veto(store.events, graph, parent, reviews)
    pair = root / 'pairs'
    config = dict(read(PAIR_RUN / 'config.json'), backend='qwen_parent_with_' + backend + '_native_guard',
        benchmark_kind=plan['scope'], guard_plan_sha256=digest(DATA / 'plan.json'),
        source_runs={str(p): digest(p / 'results.jsonl') for p in (PAIR_RUN, guard_run)},
        assembly_code_sha256=digest(Path(__file__)), raw_responses_preserved=True,
        source_operations_reused=True, assembly_additional_http_requests=0)
    save(pair / 'config.json', config)
    (pair / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in merged))
    accounting = root / 'accounting'
    ledger = build(pair, store, accounting)
    assert read(accounting / 'identity_graph.json') == expected
    audit_local_export(accounting / 'dashboard_review.json', store.data_dir)
    typed, derived = rows(TYPES / 'results.jsonl'), rows(accounting / 'results.jsonl')
    combined = root / 'combined'
    cfg = read(TYPES / 'config.json')
    save(combined / 'config.json', dict(dataset_id='native_merge_guard_' + backend + '_v8',
        benchmark_kind=plan['scope'], backend='jev_short_types_and_' + backend + '_guarded_qwen_pairs',
        source_manifest_sha256=cfg['source_manifest_sha256'], track_bank_sha256=cfg['track_bank_sha256'],
        type_labels=cfg['type_labels'], requested_case_ids=[r['case_id'] for r in typed + derived],
        guard_plan_sha256=digest(DATA / 'plan.json'), assembly_code_sha256=digest(Path(__file__)),
        source_runs={str(p): digest(p / 'results.jsonl') for p in (TYPES, pair, accounting)}))
    (combined / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in typed + derived))
    payload = export(combined, store, store.data_dir / 'geometry_audit.json', combined / 'dashboard_review.json')
    by_id = {e['event_id']: e for e in ledger['events']}
    assert len(payload['events']) == len(by_id) == len(store.events)
    for event in payload['events']:
        prior = by_id[event['event_id']]
        assert event['baseline'] == prior['baseline']
        for key in ('counted', 'canonical_event_id', 'lane', 'session_time_s', 'provisional_mph', 'speed_status'):
            assert event['scenario'][key] == prior['scenario'][key]
        for key in ('class_identity_binding', 'crossing_time_status'):
            if key in prior['scenario']:
                event['scenario'][key] = prior['scenario'][key]
                assert event['scenario']['provisional_mph'] is None
    for mode in ('baseline', 'scenario'):
        aggregate = payload[mode + '_aggregates']
        counted = [e for e in payload['events'] if e[mode]['counted']]
        assert aggregate['vehicles'] == len(counted) == sum(aggregate['classes'].values()) == sum(l['vehicles'] for l in aggregate['per_lane'])
        assert math.isclose(aggregate['all_lanes_flow_veh_h'], len(counted) * 3600 / aggregate['observed_seconds'])
        for lane in aggregate['per_lane']:
            assert lane['vehicles'] == sum(e[mode]['lane'] == lane['lane'] for e in counted)
            assert math.isclose(lane['flow_veh_h_lane'], lane['vehicles'] * 3600 / lane['observed_seconds'])
    payload['pair_review'] = ledger['pair_review']
    payload['native_merge_guard'] = dict(backend=backend, plan_sha256=digest(DATA / 'plan.json'),
        retained_edges=sum(r['prediction'] == 'same_unit' for r in merged),
        reviewed_edges=len(reviews), only_existing_parent_connections=True)
    payload['selected_policy_resource_usage'] = dict(type_model_operations=sum(r['model_calls'] for r in typed),
        parent_pair_model_operations=sum(r['model_calls'] for r in parent), guard_model_operations=resources['model_operations'],
        http_requests=sum(r['http_requests'] for r in typed + merged),
        actual_new_http_requests=resources['http_requests'],
        note='Existing type and parent pair requests are reused; only guard calls are new. Replay is not a newly timed deployed service.')
    (combined / 'dashboard_review.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    evaluation = identity.evaluate(PACKAGE, combined / 'dashboard_review.json', combined / 'astra_identity_evaluation.json')
    _, _, _, _, associations, _, _ = identity.references(PACKAGE)
    groups = group_reference(expected, associations)
    details = []
    for row in reviews:
        a, b = [associations[row[k]]['unit_reference_id'] for k in ('event_a', 'event_b')]
        reference = ('same_unit' if a == b else 'different_units') if a and b else None
        details.append(dict(pair_id=row['pair_id'], reference=reference, prediction=row['prediction'],
            correct=row['prediction'] == reference if reference else None, retained=row['prediction'] == 'same_unit'))
    return dict(resources=resources, conditions=evaluation['conditions'], model_reference_checks=evaluation['model_reference_checks'],
        accepted_groups=groups, guard_decisions=details, guard_correct=sum(r['correct'] is True for r in details),
        guard_eligible=sum(r['correct'] is not None for r in details),
        passed_development_count_checks=all(evaluation['model_reference_checks'].values()),
        selected_policy_resource_usage=payload['selected_policy_resource_usage'],
        summed_selected_case_latency_s=sum(r['latency_s'] for r in typed + merged),
        provisional_speed_estimates=sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in payload['events']),
        dashboard=str(combined / 'dashboard_review.json'), dashboard_sha256=digest(combined / 'dashboard_review.json'))


def report():
    plan = verify()
    assert not REPORT.exists()
    identity.load_reference = load_reference
    store = SourceStore(CAPTURE / 'review')
    evidence, conditions = {}, {}
    for backend in BACKENDS:
        run_path = RUNS / f'native_merge_guard_{backend}_v8'
        resources = audit_http(run_path, plan, evidence)
        assert resources['records'] == plan['pairs'] and resources['case_errors'] == 0
        conditions[backend] = assemble(backend, plan, store, resources)
    result = dict(completed_utc=datetime.now(timezone.utc).isoformat(), scope=plan['scope'],
        plan_sha256=digest(DATA / 'plan.json'), code_sha256=digest(Path(__file__)),
        reference_kind='Astra model reference, not human truth',
        parent_graph=read(RUNS / 'local_jev_qwen_report_v8.json')['conditions']['scenario'],
        conditions=conditions, evidence_sha256=evidence,
        actual_new_http_requests=sum(v['resources']['http_requests'] for v in conditions.values()),
        new_gemma_http_requests=0, new_astra_tasks=0, independent_prospective_acceptance=False,
        original_32_evaluated=False, absolute_speed_validated=False, validated_for_automatic_updates=False)
    save(REPORT, result)
    print(json.dumps({name: dict(passed=value['passed_development_count_checks'],
        correct=value['guard_correct'], eligible=value['guard_eligible'],
        count_errors={k: value['conditions']['scenario'][k] for k in ('counted_anchors', 'missed_unit_lower_bound', 'extra_anchor_lower_bound')})
        for name, value in conditions.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'report'))
    parser.add_argument('--backend', choices=BACKENDS)
    args = parser.parse_args()
    if args.action == 'run':
        if not args.backend:
            parser.error('Select a local backend')
        run(args.backend)
    else:
        {'prepare': prepare, 'report': report}[args.action]()
