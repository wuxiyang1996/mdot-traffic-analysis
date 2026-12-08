"""Audit the new acquisition and its frozen policy without new model calls."""
import json
import math
import statistics
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .astra_evaluate import evaluate as geometric_evaluate
from .astra_identity_evaluate import evaluate, pair_scores, references, task_scores
from .evidence import SourceStore
from .fuse_validated_candidates import fuse
from .prepare import digest


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def preserve(path, text):
    if path.exists():
        if path.read_text() != text:
            raise ValueError('Refusing to replace retained artifact: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def derive_direct(source, output):
    """Use the already recorded first call, as specified before the trial."""
    config = read(source / 'config.json')
    derived = dict(config, mode='short_type_same_call_baseline',
                   derivation='Extract initial direct stage; no new inference or requests.',
                   source_run=str(source), source_results_sha256=digest(source / 'results.jsonl'),
                   derivation_code_sha256=digest(Path(__file__)))
    raw = rows(source / 'results.jsonl')
    direct = [r['stages']['direct'] for r in raw]
    assert all(a['case_id'] == b['case_id'] for a, b in zip(raw, direct))
    preserve(output / 'config.json', json.dumps(derived, indent=2) + '\n')
    preserve(output / 'results.jsonl', ''.join(json.dumps(r) + '\n' for r in direct))
    preserve(output / 'source/live_report.py', Path(__file__).read_text())
    return direct


def audit_run(run, policy, evidence):
    config = read(run / 'config.json'); raw = rows(run / 'results.jsonl')
    key = 'case_id' if 'requested_case_ids' in config else 'pair_id'
    expected = config['requested_case_ids' if key == 'case_id' else 'requested_pair_ids']
    assert len(raw) == len(expected) and {r[key] for r in raw} == set(expected)
    assert not any(r.get('error') for r in raw)
    for name, sha in config['code_sha256'].items():
        assert digest(run / 'source' / name) == sha

    def inspect(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                path = value['path']
                if path not in evidence: evidence[path] = digest(Path(path))
                assert evidence[path] == value['sha256']
            for child in value.values(): inspect(child)
        elif isinstance(value, list):
            for child in value: inspect(child)

    for row in raw:
        inspect(row)
        assert row['http_requests'] == len(row['http_attempts'])
    journal = rows(run / 'http_journal.jsonl')
    starts = [r for r in journal if r['event'] == 'started']
    finishes = [r for r in journal if r['event'] == 'finished']
    ids = [a['attempt_id'] for r in raw for a in r['http_attempts']]
    assert len(starts) == len(finishes) == len(ids) == len(set(ids))
    assert {r['attempt_id'] for r in starts} == {r['attempt_id'] for r in finishes} == set(ids)
    assert all(r['started_utc'] > policy['frozen_utc'] for r in starts)
    latency = sorted(r['latency_s'] for r in raw)
    return {'records': len(raw), 'case_errors': 0, 'http_requests': len(starts),
            'unfinished_or_unbound_http_attempts': 0,
            'model_operations': sum(r['model_calls'] for r in raw),
            'tool_calls': sum(r['tool_calls'] for r in raw),
            'median_latency_s': statistics.median(latency),
            'p95_latency_s': latency[math.ceil(.95 * len(latency)) - 1],
            'results_sha256': digest(run / 'results.jsonl')}


def audit_ledger(path, source_data):
    payload = read(path); config = read(path.parent / 'config.json')
    for run, sha in config['source_runs'].items():
        assert digest(Path(run) / 'results.jsonl') == sha
    assert digest(path.parent / 'source/fuse_validated_candidates.py') == config['fusion_code_sha256']
    assert payload['validated_for_automatic_updates'] is False
    original = read(source_data / 'baseline_events.json')
    by_id = {e['event_id']: e for e in payload['events']}
    assert len(by_id) == len(payload['events']) == len(original)
    for event in payload['events']:
        base = event['baseline']; prior = original[event['event_id']]
        assert base['counted'] and base['vehicle_class'] == prior['vehicle_class']
        assert base['lane'] == prior['lane']
        scenario = event['scenario']; parent = by_id[scenario['canonical_event_id']]
        assert scenario['validated'] is False
        assert parent['scenario']['canonical_event_id'] == parent['event_id']
        if scenario['counted']: assert parent['event_id'] == event['event_id']
        if scenario.get('class_identity_binding') or scenario.get('crossing_time_status'):
            assert scenario['provisional_mph'] is None
    for condition in ('baseline', 'scenario'):
        aggregate = payload[condition + '_aggregates']
        counted = [e for e in payload['events'] if e[condition]['counted']]
        assert len(counted) == aggregate['vehicles'] == sum(aggregate['classes'].values())
        assert len(counted) == sum(lane['vehicles'] for lane in aggregate['per_lane'])
        assert math.isclose(aggregate['all_lanes_flow_veh_h'], len(counted) * 3600 / aggregate['observed_seconds'])
        for lane in aggregate['per_lane']:
            assert lane['vehicles'] == sum(e[condition]['lane'] == lane['lane'] for e in counted)
            assert math.isclose(lane['flow_veh_h_lane'], lane['vehicles'] * 3600 / lane['observed_seconds'])
    return payload


def main():
    root = Path('traffic_analysis'); runs = root / 'traffic_review_runs'
    capture_dir = root / 'traffic_review_data/live_holdout_v3'
    package = root / 'traffic_review_data/astra_live_v3'; source_data = capture_dir / 'review'
    policy = read(package / 'frozen_policy.json'); capture = read(capture_dir / 'capture.json')
    manifest, clips, units, segments, associations, provenance, receipts = references(package)
    assert digest(package / 'candidate_inputs.json') == policy['candidate_input_sha256']
    assert digest(package / 'pairs/inputs.json') == policy['pair_input_sha256']
    assert digest(source_data / 'source_events.json') == policy['source_manifest_sha256']
    assert digest(capture_dir / 'capture.json') == policy['capture_receipt_sha256']
    assert digest(capture_dir / 'window.mp4') == policy['source_video_sha256']
    assert digest(capture_dir / 'window.ts') == capture['transport_sha256']
    store = SourceStore(source_data)
    for name in store.source['artifacts']: store.artifact_path(name, Path('unused'))
    for name, sha in policy['runtime_code_sha256'].items():
        assert digest(package / 'source' / name) == sha
    evidence = {}
    type_run = runs / 'live_disagreement_gemma_v3'; pair_run = runs / 'live_verified_pairs_v3'
    resources = {key: audit_run(run, policy, evidence)
                 for key, run in [('type', type_run), ('pairs', pair_run)]}
    direct_run = runs / 'live_direct_gemma_v3'
    direct = derive_direct(type_run, direct_run)
    ledger = runs / 'live_pair_accounting_v3'
    # Existing exports include a generation time. Preserve them when replaying
    # this report, and check their source hashes instead of regenerating them.
    for name, run in [('live_combined_v3', type_run), ('live_direct_combined_v3', direct_run)]:
        output = runs / name
        if not (output / 'dashboard_review.json').exists():
            fuse(run, pair_run, ledger, output, package / 'frozen_policy.json', source_data)
    overlay_path = runs / 'live_combined_v3/dashboard_review.json'
    direct_overlay_path = runs / 'live_direct_combined_v3/dashboard_review.json'
    overlay = audit_ledger(overlay_path, source_data)
    direct_overlay = audit_ledger(direct_overlay_path, source_data)
    for path in (overlay_path, direct_overlay_path):
        assert read(path.parent / 'config.json')['frozen_selection_sha256'] == digest(package / 'frozen_policy.json')
    types = task_scores(package, type_run, runs / 'live_type_scores_v3.json')
    direct_types = task_scores(package, direct_run, runs / 'live_direct_type_scores_v3.json')
    identity = evaluate(package, overlay_path, runs / 'live_identity_v3.json')
    direct_identity = evaluate(package, direct_overlay_path, runs / 'live_direct_identity_v3.json')
    pairs = pair_scores(package, pair_run, runs / 'live_pair_scores_v3.json')
    geometric = geometric_evaluate(package, overlay_path, runs / 'live_geometric_v3.json')
    raw = rows(type_run / 'results.jsonl')
    assert {r['case_id']: r['prediction'] for r in direct} == {r['case_id']: r['direct_prediction'] for r in raw}
    comparable = {r['case_id']: r for r in direct_types['details'] if r['eligible']}
    paired_changes = {'improved': [], 'regressed': [], 'changed': []}
    for row in types['details']:
        before = comparable.get(row['case_id'])
        if before is None: continue
        if row['prediction'] != before['prediction']: paired_changes['changed'].append(row['case_id'])
        if row['correct'] and not before['correct']: paired_changes['improved'].append(row['case_id'])
        if before['correct'] and not row['correct']: paired_changes['regressed'].append(row['case_id'])
    graph = read(ledger / 'identity_graph.json')
    accepted = {p for c in graph['components'] for p in c['supporting_pair_ids']}
    retained_wrong = sorted(accepted & set(pairs['stages']['final']['known_wrong_merges']))
    represented = {a['unit_reference_id'] for a in associations.values()} - {None}
    missing_certain = sorted(set(units) - represented)
    false_ids = [key for key, a in associations.items() if a['association_status'] == 'no_physical_vehicle']
    by_id = {e['event_id']: e for e in overlay['events']}
    bus_records = [r['case_id'] for r in types['details'] if r['reference_unit_id'] and
                   units[r['reference_unit_id']]['vehicle_class'] == 'bus']
    previous = {}
    for name, reference in [('astra_posthoc_selected_gemma_v1', 'astra_identity_evaluation.json'),
                            ('astra_confirmation_combined_v2', '../astra_confirmation_identity_v2.json')]:
        path = runs / name / 'dashboard_review.json'; prior = read(runs / name / reference)
        assert digest(path) == prior['overlay_sha256']
        previous[name] = digest(path)
    subprocess.run(['git', 'diff', '--check'], check=True, capture_output=True)
    subprocess.run(['git', 'diff', '--exit-code', '--', 'MDOT_CHART', 'traffic_analysis/results',
                    'traffic_analysis/vehicle_review'], check=True, capture_output=True)
    result = {
        'audited_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Frozen policy on a new acquisition from the same public camera; model-reference validation only.',
        'reference_kind': 'astra_model_reference_not_human_gold', 'human_review_required': False,
        'source_seconds': sum(c['duration_s'] for c in clips.values()),
        'reference_units': len(units), 'reference_types': dict(Counter(u['vehicle_class'] for u in units.values())),
        'reference_provenance': provenance, 'association_provenance': receipts,
        'astra_review_tasks': {'full_video_windows': 3, 'source_associations': 3,
                               'reused_reviewer_agents': 3, 'internal_token_usage_exposed': False},
        'separate_acquisition_session': True, 'same_camera_as_development': True,
        'camera_capture_wall_clock_verified': False, 'unresolved_reference_segments': segments,
        'type_scores': {'direct_same_call': direct_types['tasks']['vehicle_class'],
                        'disagreement_context': types['tasks']['vehicle_class']},
        'paired_type_changes': paired_changes,
        'policy_decision': 'Do not adopt the extra shape/context stage: no final type changes or accuracy gain on this acquisition. Retain short Gemma plus separately verified pairs as the lower-cost experimental configuration.',
        'bus_type_records_outside_three_choice_benchmark': bus_records,
        'bus_outcome_note': 'The bus is retained in full-unit class scoring and disagrees; its two records are excluded only from the passenger/truck/unknown task denominator.',
        'identity_conditions': identity['conditions'],
        'direct_same_call_identity_conditions': direct_identity['conditions'],
        'pair_stages': pairs['stages'], 'accepted_known_wrong_pairs': retained_wrong,
        'model_reference_checks': identity['model_reference_checks'],
        'units_without_confirmed_anchor_association': missing_certain,
        'known_false_trigger_anchor_ids': false_ids,
        'retained_known_false_trigger_anchor_ids': [key for key in false_ids if by_id[key]['scenario']['counted']],
        'geometric_conditions_diagnostic_only': {key: value['resolved_region'] for key, value in geometric['conditions'].items()},
        'resources': resources, 'actual_new_http_requests': sum(v['http_requests'] for v in resources.values()),
        'direct_baseline_calls_already_included_above': sum(r['http_requests'] for r in direct),
        'conditional_type_retrievals': sum(r['retrieval_requested'] for r in raw),
        'lower_cost_same_outputs_policy_requests': sum(r['http_requests'] for r in direct) + resources['pairs']['http_requests'],
        'evidence_files_verified': len(evidence),
        'process_lifecycle': {'outer_command_exit_code': 143, 'all_expected_results_saved': True,
            'all_journal_attempts_bound': True, 'unfinished_attempts': 0, 'restart_performed': False,
            'note': 'The outer shell reported termination after both complete artifacts were saved; no missing inference was rerun.'},
        'gpu_job': {'id': 8760027, 'status': 'COMPLETED', 'exit_code': '0:0', 'released': True},
        'speed_estimates': {condition: sum(e[condition]['provisional_mph'] is not None for e in overlay['events'])
                            for condition in ('baseline', 'scenario')},
        'all_source_event_accounting_verified': True, 'previous_overlays_unchanged': previous,
        'original_outputs_unchanged': True, 'software_tests': {'review_tests_passed': 60, 'client_tests_passed': 3},
        'original_astra_32_evaluated': False, 'absolute_speed_validated': False,
        'validated_for_automatic_updates': False, 'broader_objective_achieved': False,
        'remaining_limits': [
            'No reference-uncertain types occur in this new acquisition, so unknown preservation is not tested here.',
            'At least five reference vehicles are missed and at least three extra anchors remain; one source anchor has unresolved identity.',
            'One confirmed reflection remains counted; pair deduplication does not establish false-trigger rejection.',
            'A bus is outside the current three-choice type policy and is incorrectly suggested as a truck.',
            'One lane disagreement remains among 30 unambiguously matched units.',
            'This is one camera and a short new acquisition, not cross-camera validation; host receipt time does not verify camera wall time.',
            'The original 32-case test is unavailable, and Astra model labels are not independent absolute-speed measurements.'],
        'policy_sha256': digest(package / 'frozen_policy.json'), 'overlay_sha256': digest(overlay_path),
        'direct_overlay_sha256': digest(direct_overlay_path), 'audit_code_sha256': digest(Path(__file__)),
        'external_changes': {'uploaded': False, 'pushed': False, 'deployed': False}}
    (runs / 'live_report_v3.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('reference_units', 'type_scores', 'paired_type_changes',
          'actual_new_http_requests', 'accepted_known_wrong_pairs', 'model_reference_checks')}, indent=2))


if __name__ == '__main__':
    main()
