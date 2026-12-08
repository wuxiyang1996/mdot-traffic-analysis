"""Freeze the development-selected whole-event pair rule before acquisition."""
import ast
import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

from . import trajectory_pair_route as route
from . import trajectory_pair_route_v2 as packed
from . import trajectory_pair_assemble_v2 as accounting
from .identity_guard import verify_policy as verify_identity
from .prepare import digest

ROOT = Path('traffic_analysis/traffic_review_data')
POLICY = ROOT / 'trajectory_pair_policy_v1'
PACKAGE = ROOT / 'trajectory_pair_holdout_v8'
RUNS = Path('traffic_analysis/traffic_review_runs')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    upstream = verify_identity()
    report_path = RUNS / 'trajectory_pair_report_v2.json'
    report = route.read(report_path)
    integrity_path = RUNS / 'trajectory_pair_integrity_v2.json'
    integrity = route.read(integrity_path)
    assert integrity['report_sha256'] == digest(report_path)
    assert integrity['gpu_job_released'] and integrity['count_invariant_tests_passed'] == 5
    assert report['source_events'] == 272 and report['routed_pairs'] == 12
    comparisons = {}
    for name in ('v3', 'v4', 'v5', 'v6', 'v7'):
        files = {mode: RUNS / f'trajectory_pair_candidate_gemma_{mode}_{name}_v2/combined/dashboard_review.json'
                 for mode in ('trajectory', 'both')}
        payloads = {mode: route.read(path) for mode, path in files.items()}
        assert {e['event_id']: e['scenario'] for e in payloads['trajectory']['events']} == {
            e['event_id']: e['scenario'] for e in payloads['both']['events']}
        assert payloads['trajectory']['scenario_aggregates'] == payloads['both']['scenario_aggregates']
        comparisons[name] = {'events': len(payloads['trajectory']['events']),
                             'dashboard_sha256': {mode: digest(path) for mode, path in files.items()},
                             'all_event_scenarios_and_aggregates_identical': True}
    now = datetime.now(timezone.utc).isoformat()
    save(POLICY / 'selection_equivalence.json', {'checked_utc': now, 'cohorts': comparisons,
         'events_compared': sum(v['events'] for v in comparisons.values()), 'new_http_requests': 0})
    code = Path(__file__).parent
    prior = route.read(ROOT / 'presence_confirmation_policy_v1/frozen_policy.json')
    names = set(prior['runtime_code_sha256']) | {
        'trajectory_pair_route.py', 'trajectory_pair_route_v2.py', 'trajectory_pair_assemble_v2.py',
        'event_trajectory_audit.py', 'capture_long_holdout.py', 'anchor_holdout_setup.py',
        'freeze_trajectory_pair.py', 'pair_accounting.py', 'export.py', 'evidence.py',
        'prepare.py', 'short_review.py', 'transport.py'}
    functions = {}
    for module, items in ((route, ('options', 'prompt', 'evidence', 'prepare', 'run')),
                          (packed, ('prompt', 'prepare')),
                          (accounting, ('select_reviews', 'merge_reviews'))):
        for name in items:
            functions[module.__name__ + '.' + name] = hashlib.sha256(
                ast.dump(ast.parse(inspect.getsource(getattr(module, name))), include_attributes=False).encode()).hexdigest()
    policy = {
        'policy_id': 'gemma_whole_event_trajectory_pairs_v1', 'frozen_utc': now,
        'status': 'posthoc_development_selected_requires_prospective_validation',
        'selection_report': str(report_path), 'selection_report_sha256': digest(report_path),
        'selection_integrity': str(integrity_path), 'selection_integrity_sha256': digest(integrity_path),
        'selection_equivalence_sha256': digest(POLICY / 'selection_equivalence.json'),
        'base_type_backend': 'gemma', 'base_type_policy': upstream['base_type_policy'],
        'base_pair_policy': upstream['base_pair_policy'],
        'upstream_identity_policy': 'traffic_analysis/traffic_review_data/identity_guard_policy_v1/frozen_policy.json',
        'upstream_identity_policy_sha256': digest(ROOT / 'identity_guard_policy_v1/frozen_policy.json'),
        'guard_backend': 'qwen', 'guard_condition': 'bridge_roi',
        'routing_backend': 'jev', 'routing_condition': 'anchor_crop',
        'routing': 'Review every source point. For each error-free nonvehicle answer outside any accepted parent group, use the first six existing nearby IDs, same session and <=3 seconds; select the nearest representative of each parent canonical group. No reference-dependent filtering.',
        'pair_backend': 'gemma', 'pair_condition': 'trajectory', 'accounting_mode': 'trajectory',
        'pair_images': 'Two native packed full-frame context/anchor images plus two native trajectory crop strips, at most four images. Unchanged v2 prompt, options, deterministic choice order and source sampling.',
        'pair_rule': 'Only an error-free same_unit proposal adds a link. Preserve accepted parent groups. Suppress previously rejected parent positives. Withhold new edges in contradictory or over-three-second components. No partner or unknown leaves the event counted.',
        'primary_development_mode_was': 'both',
        'selection_reason': 'Trajectory and both produce exactly equal scenarios on all 272 reused events; trajectory uses 12 new pair requests rather than 21. This selection follows inspection of the development results.',
        'development_pairs': 12, 'development_reference_units': 262,
        'development_parent_misses': 18, 'development_parent_extras': 10,
        'development_selected_misses': 18, 'development_selected_extras': 7,
        'development_new_correct_links': 3, 'development_new_groups': 2,
        'point_based_event_deletion_permitted': False, 'new_type_changes_permitted': False,
        'speed_rule': 'No VLM speed values; newly grouped events lose provisional speed eligibility. Earliest canonical source event is not a verified front-crossing time.',
        'runtime_code_sha256': {name: digest(code / name) for name in sorted(names)},
        'client_code_sha256': digest(code.parent / 'qwen_client.py'), 'core_function_ast_sha256': functions,
        'wrapper_requirement': 'New-source adapters may bind source paths/cases and pack existing evidence only. Decision functions, sampling, options, thresholds and graph accounting remain frozen. Replay the old five cohorts to establish compatibility before new inference.',
        'validated_for_automatic_updates': False, 'original_32_evaluated': False,
        'absolute_speed_validated': False, 'uploaded': False, 'pushed': False, 'deployed': False}
    save(POLICY / 'frozen_policy.json', policy)
    for name in names:
        target = POLICY / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((code / name).read_bytes())
    (POLICY / 'source/qwen_client.py').write_bytes((code.parent / 'qwen_client.py').read_bytes())
    save(PACKAGE / 'pre_acquisition_plan.json', {
        'created_utc': now, 'status': 'prespecified_before_capture',
        'selection_policy': str(POLICY / 'frozen_policy.json'),
        'selection_policy_sha256': digest(POLICY / 'frozen_policy.json'),
        'capture_output': str(ROOT / 'live_holdout_v8'), 'seconds': 360,
        'selection': 'Next contiguous 360 seconds from camera 403028, without vehicle-based replacement or extension.',
        'conditions': ['automatic_source', 'gemma_types_and_verified_pairs', 'plus_qwen_bridge_identity_guard',
                       'plus_jev_routing_and_gemma_whole_event_trajectory_pairs'],
        'reference': 'Three reused Astra reviewers enumerate disjoint 120-second windows without candidate answers or source events. After enumeration is frozen, associate ALL source events using full event/trajectory evidence. Record exact-point occupancy separately. Disclose reused context. Retain ambiguous associations and reference disagreement.',
        'acceptance': {
            'count': 'Strictly fewer missed-plus-extra errors than the unchanged Gemma+Qwen parent, without increasing misses. Also compare with automatic source. No routed pairs or no gain means no demonstrated added benefit.',
            'identity': 'No new mixed-vehicle group; preserve all previously accepted true groups. Report unsupported/reference-ambiguous groups separately.',
            'false_triggers': 'This route establishes duplicate identity, not false-event deletion. Do not score nonvehicle point occupancy as a false event. No whole-event false examples means inconclusive false-trigger coverage.',
            'type_lane_time_speed': 'Report separately; compare class on the same matched units, preserve unknown, evaluate lane/front-time separately. No independent speed truth is supplied.',
            'independence': 'Verify segment non-overlap and frozen policy before capture. Do not tune after reading the new references.'},
        'capture_code_sha256': digest(code / 'capture_long_holdout.py'), 'human_review_required': False,
        'original_32_evaluated': False, 'uploaded': False, 'pushed': False, 'deployed': False})
    print(json.dumps({'policy': str(POLICY / 'frozen_policy.json'),
                      'sha256': digest(POLICY / 'frozen_policy.json'), 'seconds': 360}))


if __name__ == '__main__':
    main()
