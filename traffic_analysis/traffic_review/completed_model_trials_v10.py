"""Consolidate completed trials without rewriting frozen evaluations or calling models."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


BASE = Path('traffic_analysis')
RUNS = BASE / 'traffic_review_runs'
DATA = BASE / 'traffic_review_data'
RUN = RUNS / 'local_policy_holdout_v10'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def compact_condition(value):
    keys = ('reference_units', 'counted_anchors', 'missed_unit_lower_bound',
            'extra_anchor_lower_bound', 'matched_event_error_lower_bound',
            'unambiguous_unit_matches', 'lane_agreements')
    result = {key: value[key] for key in keys}
    result['known_false_merge_components'] = value.get('known_false_merge_components', [])
    if 'membership_audit' in value:
        audit = value['membership_audit']
        result['strict_membership'] = {key: audit[key] for key in (
            'accepted_merge_groups', 'merge_groups_with_unresolved_members',
            'merge_groups_with_multiple_known_units', 'all_counted_groups_with_unresolved_members',
            'strict_matched_units', 'strict_lane_agreements', 'strict_time_evaluable_units')}
    return result


def main():
    output = RUN / 'completed_task_acceptance_v1.json'
    diagnostic_output = RUN / 'front_window_diagnostic_v1.json'
    assert not output.exists() and not diagnostic_output.exists()
    paths = {
        'primary': RUN / 'evaluation_primary_v1/report.json',
        'sensitivity': RUN / 'evaluation_reference_sensitivity_v1.json',
        'receipt': RUN / 'pipeline_receipt.json',
        'resources': RUN / 'resource_usage.json',
        'gemma': RUNS / 'gemma_type_control_v10/evaluation/report.json',
        'gemma_resources': RUNS / 'gemma_type_control_v10/resource_usage.json',
        'gemma_parity': RUNS / 'gemma_type_control_v10/input_parity.json',
        'v8': RUNS / 'trajectory_pair_holdout_report_v8.json',
        'v8_integrity': RUNS / 'trajectory_pair_holdout_integrity_v8.json',
        'v8_resources': RUNS / 'trajectory_pair_holdout_resource_usage_v8.json',
        'policy': DATA / 'local_policy_v1/frozen_policy.json',
        'weight_verification': DATA / 'local_model_weight_integrity_v1/validation_receipt.json',
        'speed_diagnostic': DATA / 'speed_timing_v10/report.json',
        'unit_inputs': RUN / 'unit_inputs/inputs.json',
        'unit_results': RUN / 'units/results.jsonl',
        'guard_inputs': RUN / 'guard_inputs/inputs.json',
    }
    reports = {key: read(path) for key, path in paths.items() if path.suffix == '.json'}
    primary, sensitivity, receipt = (reports[key] for key in ('primary', 'sensitivity', 'receipt'))
    gemma, old = reports['gemma'], reports['v8']
    assert receipt['status'] == 'completed'
    assert sha(paths['policy']) == receipt['policy_sha256'] == primary['policy_sha256']
    assert sha(RUN / 'dashboard_review.json') == receipt['dashboard_sha256'] == primary['dashboard_sha256']
    assert sha(paths['receipt']) == reports['resources']['pipeline_receipt_sha256']
    assert sha(paths['v8']) == reports['v8_integrity']['report_sha256']
    assert reports['resources']['totals']['http_requests'] == receipt['actual_new_http_requests'] == 1751
    assert reports['v8_resources']['totals']['http_requests'] == old['actual_new_http_requests'] == 482
    assert gemma['model_requests'] == reports['gemma_resources']['totals']['http_requests'] == 349
    evidence_checked = 0
    for path, expected in receipt['evidence_sha256'].items():
        assert sha(Path(path)) == expected, path
        evidence_checked += 1
    for name, value in receipt['resources'].items():
        assert sha(RUN / name / 'results.jsonl') == value['results_sha256']

    variants = {}
    for name, values in sensitivity['reference_variants'].items():
        conditions = {key: compact_condition(value) for key, value in values.items()
                      if isinstance(value, dict) and 'membership_audit' in value}
        before, after = conditions['automatic_source'], conditions['plus_qwen_front_crossings']
        strict = after['strict_membership']
        checks = dict(
            fewer_optimistic_errors=after['matched_event_error_lower_bound'] < before['matched_event_error_lower_bound'],
            no_increased_miss_lower_bound=after['missed_unit_lower_bound'] <= before['missed_unit_lower_bound'],
            no_known_false_merge_groups=not strict['merge_groups_with_multiple_known_units'],
            all_merged_members_resolved=not strict['merge_groups_with_unresolved_members'])
        variants[name] = dict(conditions=conditions, checks=checks, strict_checks_passed=all(checks.values()))

    inputs = reports['unit_inputs']
    source_path = Path(inputs['source_data']) / 'source_events.json'
    assert sha(source_path) == inputs['source_manifest_sha256']
    events = {e['event_id']: e for e in read(source_path)['events']}
    unit_rows = [json.loads(line) for line in paths['unit_results'].read_text().splitlines()]
    reference_details = {d['case_id']: d for d in primary['unit_front_review']['details']}
    diagnoses = []
    for row in unit_rows:
        details = reference_details[row['case_id']]
        anchors = [events[key]['session_time_s'] for key in row['members']]
        panels = [p for image in row['evidence'] for p in image.get('panels', [])]
        times = [p['source_frame']['session_time_s'] for p in panels]
        window = [min(times), max(times)] if times else None
        reference = details.get('reference_interval_s')
        # A bracketing video must contain observations before and after a crossing.
        # Equality at the last reference-frame timestamp does not supply a before frame.
        full_bracket = (window[0] <= reference[0] + 1e-6 and window[1] >= reference[1] - 1e-6
                        if window is not None and reference is not None else None)
        diagnoses.append(dict(case_id=row['case_id'], members=row['members'],
            selected_track=row.get('selected_candidate', {}).get('track_id'),
            selected_alias=row['selected_alias'], anchor_interval_s=[min(anchors), max(anchors)],
            shown_timing_window_s=window,
            earliest_anchor_precedes_shown_window=(min(anchors) < window[0] if window else None),
            reference_eligible=details['eligible'], reference_interval_s=reference,
            shown_window_contains_reference_bracket=full_bracket,
            proposed_interval_s=row['crossing_interval_s'],
            before_absolute_error_s=details.get('before_time_error_s'),
            after_absolute_error_s=details.get('after_time_error_s'),
            source_panels=[p['path'] for p in panels]))
    eligible = [d for d in diagnoses if d['reference_eligible']]
    assert len(eligible) == 2 and all(d['shown_window_contains_reference_bracket'] is False for d in eligible)
    guard_sampling = []
    for case in reports['guard_inputs']['cases']:
        anchors = [event['session_time_s'] for event in case['events']]
        times = [item['session_time_s'] for item in case['support']['selected']]
        guard_sampling.append(dict(pair_id=case['pair_id'], event_a=case['event_a'], event_b=case['event_b'],
            anchor_interval_s=[min(anchors), max(anchors)], selected_joint_times_s=times,
            latest_anchor_minus_last_joint_frame_s=max(anchors)-max(times),
            sampled_by='largest minimum visible proposal area; not guaranteed to cover both anchors',
            evidence=[e['path'] for e in case['evidence']]))
    diagnostic = dict(generated_utc=datetime.now(timezone.utc).isoformat(),
        scope='Post-hoc diagnosis of every routed v10 unit and synchronized guard; no new acceptance test.',
        unit_cases=diagnoses, synchronized_guard_sampling=guard_sampling,
        findings=['Both reference-eligible front reviews lack a complete reference crossing bracket in their timing input.',
                  'Visual inspection of the saved proposal images shows selected B:1368 and B:993 boxes on carried vehicles.',
                  'The timing sampler centers on the selected detector proposal, so a wrong front selection also shifts available evidence.',
                  'Joint-frame ranking favors large boxes and does not guarantee coverage near the later event anchor.'],
        interpretation_source='Root-agent post-hoc source-image inspection plus deterministic timestamps; not a fresh blinded Astra annotation.',
        candidate_code_modified=False, candidate_predictions_modified=False, new_model_requests=0,
        proposed_next_experiment='Source-bound whole-unit front windows covering all event anchors, with explicit rejection of carried-object targets; freeze before new validation.',
        source_sha256={key: sha(paths[key]) for key in ('unit_inputs', 'unit_results', 'guard_inputs', 'primary')})
    diagnostic_output.write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + '\n')

    front = primary['unit_front_review']
    result = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        scope='Completed local model trials; task-specific acceptance with primary and supplementary references retained.',
        reference_kind=primary['reference_kind'], source_seconds=primary['source_seconds'],
        source_events=primary['source_events'], all_scheduled_inference_completed=True,
        type_comparison=gemma['variants'],
        type_interpretation=dict(selected_development_backend='jev',
            matched_gemma_control_added_posthoc=True, core_inputs_identical=True, wire_format_identical=False,
            unknown_preservation_accepted=False, original_32_evaluated=False,
            original_26_of_32_target_met=None, scores_are_event_level=True,
            explanation='JEV leads overall and on passenger cars; Gemma leads on trucks. Both score 0/14 unknown in the supplemented reference. No fusion policy has been independently validated.'),
        count_validation=dict(frozen_primary_count_checks=primary['count_acceptance_checks'],
            frozen_primary_passed=primary['count_checks_passed'], variants=variants,
            robust_acceptance_passed=all(v['strict_checks_passed'] for v in variants.values()),
            error_counts_are_optimistic_lower_bounds=True,
            explanation='Two unresolved merged children in the primary become distinct units in the supplemented reference; retain all sensitivity failures.'),
        merged_front_validation=front,
        crossing_time_accepted=False, lane_scope='Two reference-eligible merged units improve from 0/2 to 2/2; does not establish general lane accuracy.',
        false_event_detection=dict(reference_negative_events=primary['confirmed_false_event_coverage'], accepted=False),
        speed=dict(provisional_estimates=primary['provisional_speed_estimates'], absolute_speed_validated=False,
            scope='Source timing diagnostic uses the same distance calibration; no independent absolute-speed truth.'),
        v8_frozen_gemma_trial=dict(acceptance=old['acceptance'],
            conditions={key: compact_condition(value) for key, value in old['identity_conditions'].items()},
            recommendation='Reject the added trajectory-pair stage: seven wrong merge groups and increased misses.'),
        resources=dict(local_v10=reports['resources']['totals'],
            local_v10_wall_time_s=receipt['wall_time_s'], wall_time_includes_allocation_handoff=True,
            matched_gemma_v10=reports['gemma_resources']['totals'],
            frozen_gemma_v8=reports['v8_resources']['totals'],
            frozen_gemma_v8_all_attempt_tokens=reports['v8_resources']['all_attempt_token_totals'],
            real_time_demonstrated=False, astra_internal_tokens=None, dollar_cost=None,
            observed_latency_not_controlled_hardware_benchmark=True),
        evidence_integrity=dict(pipeline_evidence_files_rehashed=evidence_checked,
            original_policy_and_dashboard_unchanged=True, stage_results_match_completion_receipt=True,
            completed_v8_report_matches_integrity_receipt=True),
        model_identity_note='Local Qwen chat and JEV decision adapter share the pinned Qwen-based checkpoint; they are not independent base-weight deployments. Remote Gemma weights were not independently verified.',
        dashboard=str(RUN / 'dashboard_review.json'), diagnostic=str(diagnostic_output),
        diagnostic_sha256=sha(diagnostic_output),
        artifacts={key: dict(path=str(path), sha256=sha(path)) for key, path in paths.items()},
        report_code_sha256=sha(Path(__file__)), new_model_requests_for_this_report=0,
        overall_goal_achieved=False, automatic_updates_allowed=False,
        uploaded=False, pushed=False, deployed=False)
    assert not result['count_validation']['robust_acceptance_passed']
    assert not old['acceptance']['prospective_added_pair_benefit_demonstrated']
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(output), evidence_files_checked=evidence_checked,
        primary_count_passed=primary['count_checks_passed'], robust_count_passed=False,
        front_windows_missing_full_reference_bracket=len(eligible), new_model_requests=0)))


if __name__ == '__main__':
    main()
