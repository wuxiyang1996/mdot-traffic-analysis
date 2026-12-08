"""Compare JEV types on the complete unchanged local Qwen identity graph."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .evidence import SourceStore
from .export import export
from .local_pair_qwen_v8 import DATA as PAIR_DATA, PAIR_RUN, LEDGER, COMBINED, REPORT as PAIR_REPORT, verify as verify_pairs
from .prepare import digest
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, read, save
from .trajectory_pair_holdout_review import RUNS, rows

DATA = Path('traffic_analysis/traffic_review_data/local_jev_qwen_overlay_v8')
TYPES = RUNS / 'local_type_jev_short_v8'
OUTPUT = RUNS / 'local_jev_qwen_combined_v8'
REPORT = RUNS / 'local_jev_qwen_report_v8.json'


def prepare():
    verify_pairs()
    assert not DATA.exists()
    typed = rows(TYPES / 'results.jsonl')
    assert len(typed) == 77 and not any(r.get('error') for r in typed)
    save(DATA / 'plan.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='posthoc_type_backend_overlay_on_local_qwen_pair_graph',
        type_selection='JEV short, selected after the complete type comparison; no new type prediction or reference-label filtering.',
        pair_selection='The complete unchanged Qwen graph; no changes to pair decisions or graph rules.',
        qwen_pair_run_in_progress=(PAIR_RUN / 'results.jsonl').exists() and not PAIR_REPORT.exists(),
        type_results_sha256=digest(TYPES / 'results.jsonl'),
        type_comparison_report_sha256=digest(RUNS / 'local_type_compare_report_v8.json'),
        pair_plan_sha256=digest(PAIR_DATA / 'plan.json'),
        new_model_requests=0, independent_prospective_acceptance=False,
        original_frozen_v8_gemma_policy_changed=False, code_sha256=digest(Path(__file__))))
    (DATA / 'source.py').write_bytes(Path(__file__).read_bytes())


def assemble():
    verify_pairs()
    plan = read(DATA / 'plan.json')
    assert digest(Path(__file__)) == digest(DATA / 'source.py') == plan['code_sha256']
    assert digest(TYPES / 'results.jsonl') == plan['type_results_sha256']
    assert digest(PAIR_DATA / 'plan.json') == plan['pair_plan_sha256']
    assert not OUTPUT.exists() and not REPORT.exists()
    peer_report = read(PAIR_REPORT)
    assert peer_report['dashboard_sha256'] == digest(COMBINED / 'dashboard_review.json')
    assert peer_report['pair_scores']['requested'] == 162
    typed, derived = rows(TYPES / 'results.jsonl'), rows(LEDGER / 'results.jsonl')
    type_cfg = read(TYPES / 'config.json')
    config = dict(dataset_id='local_jev_qwen_combined_v8', benchmark_kind=plan['scope'],
        backend='jev_short_types_qwen_verified_pairs', mode='posthoc_combined_policy',
        source_manifest_sha256=type_cfg['source_manifest_sha256'], track_bank_sha256=type_cfg['track_bank_sha256'],
        type_labels=type_cfg['type_labels'], requested_case_ids=[r['case_id'] for r in typed + derived],
        source_runs={str(p): digest(p / 'results.jsonl') for p in (TYPES, PAIR_RUN, LEDGER)},
        overlay_plan_sha256=digest(DATA / 'plan.json'), assembly_code_sha256=digest(Path(__file__)),
        additional_model_requests=0, independently_selected=False)
    save(OUTPUT / 'config.json', config)
    (OUTPUT / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in typed + derived))
    source = CAPTURE / 'review'
    payload = export(OUTPUT, SourceStore(source), source / 'geometry_audit.json', OUTPUT / 'dashboard_review.json')
    peer = read(COMBINED / 'dashboard_review.json')
    prior = {e['event_id']: e for e in peer['events']}
    assert len(payload['events']) == len(prior) == 154
    for event in payload['events']:
        previous = prior[event['event_id']]
        assert event['baseline'] == previous['baseline']
        for key in ('counted', 'canonical_event_id', 'lane', 'session_time_s', 'provisional_mph', 'speed_status', 'identity_link_issues'):
            assert event['scenario'][key] == previous['scenario'][key]
        for key in ('class_identity_binding', 'crossing_time_status'):
            if key in previous['scenario']:
                event['scenario'][key] = previous['scenario'][key]
                assert event['scenario']['provisional_mph'] is None
    payload['pair_review'] = peer['pair_review']
    payload['selected_policy_resource_usage'] = dict(type_model_operations=sum(r['model_calls'] for r in typed),
        pair_model_operations=peer_report['resources']['model_operations'],
        http_requests=sum(r['http_requests'] for r in typed) + peer_report['resources']['http_requests'],
        actual_new_http_requests_in_this_assembly=0,
        note='Both source runs are reused unchanged; this is the cost of selected measured operations, not new spending.')
    (OUTPUT / 'dashboard_review.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    for mode in ('baseline', 'scenario'):
        a, b = payload[mode + '_aggregates'], peer[mode + '_aggregates']
        assert a['vehicles'] == b['vehicles'] and a['all_lanes_flow_veh_h'] == b['all_lanes_flow_veh_h']
        assert a['vehicles'] == sum(a['classes'].values()) == sum(l['vehicles'] for l in a['per_lane'])
        for x, y in zip(a['per_lane'], b['per_lane']):
            assert (x['lane'], x['vehicles'], x['flow_veh_h_lane']) == (y['lane'], y['vehicles'], y['flow_veh_h_lane'])
            assert math.isclose(x['flow_veh_h_lane'], x['vehicles'] * 3600 / x['observed_seconds'])
    identity.load_reference = load_reference
    evaluated = identity.evaluate(PACKAGE, OUTPUT / 'dashboard_review.json', OUTPUT / 'astra_identity_evaluation.json')
    for key in ('reference_units', 'counted_anchors', 'optimistic_unit_matches', 'missed_unit_lower_bound',
                'extra_anchor_lower_bound', 'unambiguous_unit_matches', 'lane_agreements', 'known_false_merge_components'):
        assert evaluated['conditions']['scenario'][key] == peer_report['conditions']['scenario'][key]
    before = {r['reference_id']: r for r in peer_report['conditions']['scenario']['matches'] if r['association_unambiguous']}
    after = {r['reference_id']: r for r in evaluated['conditions']['scenario']['matches'] if r['association_unambiguous']}
    assert set(before) == set(after)
    changes = [dict(reference_id=k, before=before[k]['class_agrees'], after=after[k]['class_agrees'])
               for k in before if before[k]['class_agrees'] != after[k]['class_agrees']]
    pair_raw = rows(PAIR_RUN / 'results.jsonl')
    result = dict(assembled_utc=datetime.now(timezone.utc).isoformat(), scope=plan['scope'],
        reference_kind='Astra model reference, not human truth', plan_sha256=digest(DATA / 'plan.json'),
        source_runs=config['source_runs'], qwen_pair_report_sha256=digest(PAIR_REPORT),
        conditions=evaluated['conditions'], model_reference_checks=evaluated['model_reference_checks'],
        same_unambiguous_reference_units=len(before),
        class_changes_vs_qwen_types=changes, class_corrections=sum(r['after'] for r in changes),
        class_regressions=sum(r['before'] for r in changes),
        selected_policy_resource_usage=payload['selected_policy_resource_usage'],
        summed_selected_case_latency_s=sum(r['latency_s'] for r in typed + pair_raw),
        latency_note='Sum of separately measured serial case durations; excludes startup, queueing, and idle time between experiments.',
        source_seconds=payload['scenario_aggregates']['observed_seconds'],
        actual_new_http_requests=0, new_astra_tasks=0, independent_prospective_acceptance=False,
        counts_lanes_times_speeds_and_pair_graph_unchanged=True,
        dashboard=str(OUTPUT / 'dashboard_review.json'), dashboard_sha256=digest(OUTPUT / 'dashboard_review.json'),
        results_sha256=digest(OUTPUT / 'results.jsonl'), code_sha256=digest(Path(__file__)),
        original_32_evaluated=False, absolute_speed_validated=False, validated_for_automatic_updates=False)
    save(REPORT, result)
    (OUTPUT / 'source').mkdir()
    (OUTPUT / 'source' / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k: result[k] for k in ('same_unambiguous_reference_units', 'class_corrections', 'class_regressions',
                                           'summed_selected_case_latency_s', 'actual_new_http_requests')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'assemble'))
    args = parser.parse_args()
    {'prepare': prepare, 'assemble': assemble}[args.action]()
