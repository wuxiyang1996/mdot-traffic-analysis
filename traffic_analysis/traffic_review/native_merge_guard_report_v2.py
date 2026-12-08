"""Report unchanged guard decisions with the required export-mode metadata.

The first assembler stopped at export before any scores were produced. Its
partial files remain untouched; this version uses fresh scenario directories.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from .native_merge_guard_v8 import (
    DATA, REPORT, BACKENDS, TYPES, PAIR_RUN, LEDGER, RUNS, CAPTURE, PACKAGE,
    verify, veto, read, save, rows, digest, identity, load_reference, SourceStore,
    audit_http, group_reference, build, audit_local_export, export, math,
)


def verify_reporting():
    plan = verify()
    receipt = read(DATA / 'reporting_compatibility_v2.json')
    assert digest(Path(__file__)) == receipt['reporting_code_sha256']
    assert digest(DATA / 'reporting_source_v2.py') == receipt['reporting_code_sha256']
    assert digest(DATA / 'plan.json') == receipt['plan_sha256']
    for name, sha in receipt['preserved_partial_artifacts_sha256'].items():
        assert digest(Path(name)) == sha
    return plan


def assemble(backend, plan, store, resources):
    root = RUNS / f'native_merge_guard_{backend}_scenario_v8_reporting_v2'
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
        benchmark_kind=plan['scope'], mode='native_merge_guard_replay',
        backend='jev_short_types_and_' + backend + '_guarded_qwen_pairs',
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
    plan = verify_reporting()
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
        compatibility_sha256=digest(DATA / 'reporting_compatibility_v2.json'),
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
    report()
