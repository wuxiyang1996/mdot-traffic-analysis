"""Rescore unchanged archive outputs with complete, source-time-correct references."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .anchor_holdout_report import group_reference
from .event_archive_audit import ROOT as PREVIOUS, PACKAGES
from .event_archive_repair import ROOT
from .event_cohort_audit import read, save
from .event_trajectory_report import copy_exact
from .event_window_evaluate import score_units
from .prepare import digest

RUNS = Path('traffic_analysis/traffic_review_runs')


def annotation_rows(inputs, path):
    packet, annotation = read(inputs), read(path)
    assert annotation['inputs_sha256'] == digest(inputs)
    for key in ('candidate_model_outputs_read_for_this_audit', 'prior_association_file_read_for_this_audit',
                'historical_labels_read_for_this_audit'):
        assert annotation[key] is False
    expected = {r['event_id']: r for r in packet['items']}
    assert len(annotation['items']) == len(expected) and {r['event_id'] for r in annotation['items']} == set(expected)
    for row in annotation['items']:
        assert (row['association_status'] == 'matched_reference') == (row['unit_reference_id'] is not None)
        for key in ('association_status', 'event_evidence_kind', 'point_occupancy', 'track_continuity'):
            assert row[key] in packet['schema'][key]
        cited = set()
        for item in row['evidence']:
            path = Path((item.get('path') or item.get('sheet') or item.get('video')) if isinstance(item, dict) else item)
            assert path.is_file()
            if isinstance(item, dict) and 'sha256' in item:
                assert digest(path) == item['sha256']
            cited.add(str(path.resolve()))
        source = expected[row['event_id']]
        assert {str(Path(v).resolve()) for v in (source['initial_contact_sheet'], source['trajectory_sheet'], source['target_crop']['path'])} <= cited
    return {r['event_id']: r for r in annotation['items']}, annotation['reviewer_context']


def merge_group(name, manifest):
    original = PACKAGES[name]
    output = ROOT / name / 'evaluation_package'
    for relative in ('manifest.json', 'candidate_inputs.json', 'pairs/inputs.json'):
        copy_exact(original / relative, output / relative)
    summaries, evidence_selection = {}, {}
    for clip, spec in manifest['cohorts'].items():
        if spec['group'] != name:
            continue
        old_inputs, new_inputs = Path(spec['inputs']), Path(spec['repaired_inputs'])
        assert digest(old_inputs) == spec['inputs_sha256'] and digest(new_inputs) == spec['repaired_inputs_sha256']
        first_path = old_inputs.with_name('astra_event_associations.json')
        corrected_path = new_inputs.with_name('astra_event_associations.json')
        first, first_context = annotation_rows(old_inputs, first_path)
        corrected, corrected_context = annotation_rows(new_inputs, corrected_path)
        selected = dict(first, **corrected)
        old_packet, new_packet = read(old_inputs), read(new_inputs)
        by_event = {r['event_id']: r for r in old_packet['items']}
        by_event.update({r['event_id']: r for r in new_packet['items']})
        evidence_selection[clip] = {'items': list(by_event.values()), 'first_inputs_sha256': digest(old_inputs),
                                    'corrected_inputs_sha256': digest(new_inputs)}
        primary = original / clip
        units = {v['reference_id']: v for v in read(primary / 'astra_reference.json')['vehicles']}
        assert digest(primary / 'astra_reference.json') == spec['primary_reference_sha256']
        prior = read(primary / 'astra_associations.json')
        original_inputs = read(primary / 'associations/inputs.json')
        outside = {r['event_id'] for r in original_inputs['items'] if not r['within_primary_clip']}
        assert outside == set(spec['outside_clip_context_items'])
        merged = []
        for row in prior['items']:
            key = row['event_id']
            if key in outside:
                merged.append(row)
            else:
                item = selected[key]
                unit = item['unit_reference_id']
                assert unit is None or unit in units
                merged.append(dict(item, target_feature=item['event_evidence_kind'],
                                   vehicle_class=units[unit]['vehicle_class'] if unit else 'uncertain'))
        assert len(merged) == len(prior['items']) and len(selected) == spec['source_events']
        for relative in ('astra_reference.json', 'packet.json', 'endpoint_audit.json', 'associations/inputs.json'):
            copy_exact(primary / relative, output / clip / relative)
        for directory in primary.glob('detail_*'):
            if directory.is_dir():
                target = output / clip / directory.name
                if not target.exists():
                    target.symlink_to(directory.resolve(), target_is_directory=True)
        save(output / clip / 'astra_associations.json', {'clip_id': clip, 'reviewer_model': 'gpt-6.2-astra',
            'reference_kind': 'retrospective_archive_whole_event_association', 'candidate_model_outputs_seen': False,
            'historical_labels_seen': False, 'detector_proposals_seen': True, 'items': merged,
            'first_audit_sha256': digest(first_path), 'repaired_audit_sha256': digest(corrected_path),
            'outside_clip_context_items_preserved': sorted(outside),
            'reviewer_context': {'first_audit': first_context, 'corrected_context_audit': corrected_context}})
        previous = {r['event_id']: r for r in prior['items']}
        summaries[clip] = {'events': len(selected), 'reference_units': len(units),
            'represented_distinct_units': len({r['unit_reference_id'] for r in selected.values()} - {None}),
            'event_statuses': dict(Counter(r['association_status'] for r in selected.values())),
            'point_occupancy': dict(Counter(r['point_occupancy'] for r in selected.values())),
            'changes_from_original_association': [dict(event_id=key,
                old_unit=previous[key]['unit_reference_id'], new_unit=row['unit_reference_id'],
                old_status=previous[key]['association_status'], new_status=row['association_status'], reason=row['reason'])
                for key, row in selected.items() if (row['unit_reference_id'], row['association_status']) !=
                (previous[key]['unit_reference_id'], previous[key]['association_status'])],
            'repaired_context_events': len(corrected),
            'changes_after_context_repair': [dict(event_id=key, old_unit=first[key]['unit_reference_id'],
                new_unit=row['unit_reference_id'], old_status=first[key]['association_status'],
                new_status=row['association_status'], old_point=first[key]['point_occupancy'], new_point=row['point_occupancy'])
                for key, row in corrected.items() if any(row[k] != first[key][k] for k in
                ('unit_reference_id', 'association_status', 'point_occupancy'))],
            'primary_reference_concerns': [{'event_id': key, 'concern': r['reference_concern']}
                                         for key, r in selected.items() if r.get('reference_concern')],
            'original_association_sha256': digest(primary / 'astra_associations.json'),
            'first_audit_sha256': digest(first_path), 'repaired_audit_sha256': digest(corrected_path)}
    save(ROOT / name / 'selected_evidence.json', evidence_selection)
    return output, summaries


def main():
    manifest = read(ROOT / 'manifest.json')
    assert manifest['prior_manifest_sha256'] == digest(PREVIOUS / 'manifest.json')
    identity.score_units = score_units
    report_groups = {}
    preserved = {}
    for name in PACKAGES:
        package, summaries = merge_group(name, manifest)
        _, clips, units, segments, associations, _, _ = identity.references(package)
        run_names = (['astra_holdout_gemma_v1', 'astra_holdout_jev_v1', 'astra_holdout_qwen_v1',
                      'astra_holdout_pair_accounting_v1', 'astra_holdout_combined_v1', 'astra_posthoc_selected_gemma_v1']
                     if name == 'validation' else ['astra_confirmation_pair_accounting_v2', 'astra_confirmation_combined_v2'])
        comparisons = {}
        for run_name in run_names:
            run = RUNS / run_name
            dashboard = run / 'dashboard_review.json'
            preserved[str(dashboard)] = digest(dashboard)
            prior = identity.evaluate(PACKAGES[name], dashboard, RUNS / f'archive_prior_{run_name}_identity_v1.json')
            audited = identity.evaluate(package, dashboard, RUNS / f'archive_audited_{run_name}_identity_v2.json')
            comparisons[run_name] = {'prior_point_reference': prior['conditions'], 'whole_event_reference': audited['conditions'],
                                     'candidate_sha256_unchanged': digest(dashboard)}
        type_runs = (['astra_holdout_gemma_v1', 'astra_holdout_jev_v1', 'astra_holdout_qwen_v1'] if name == 'validation'
                     else ['astra_confirmation_gemma_v2'])
        type_scores = {}
        for run_name in type_runs:
            run = RUNS / run_name
            preserved[str(run / 'results.jsonl')] = digest(run / 'results.jsonl')
            previous = identity.task_scores(PACKAGES[name], run, RUNS / f'archive_prior_{run_name}_tasks_v1.json')
            audited = identity.task_scores(package, run, RUNS / f'archive_audited_{run_name}_tasks_v2.json')
            type_scores[run_name] = {'prior': previous['tasks'], 'audited': audited['tasks']}
        selected = 'astra_posthoc_selected_gemma_v1' if name == 'validation' else 'astra_confirmation_combined_v2'
        ledger = RUNS / ('astra_holdout_pair_accounting_v1' if name == 'validation' else 'astra_confirmation_pair_accounting_v2')
        pair_run = RUNS / ('astra_holdout_verified_pairs_v1' if name == 'validation' else 'astra_confirmation_pairs_v2')
        pair_scores = identity.pair_scores(package, pair_run, RUNS / f'archive_audited_{name}_pairs_v2.json')
        graph = read(ledger / 'identity_graph.json')
        groups = group_reference(graph, associations)
        for path in (ledger / 'identity_graph.json', pair_run / 'results.jsonl'):
            preserved[str(path)] = digest(path)
        report_groups[name] = {'source_events': sum(v['events'] for v in summaries.values()),
            'reference_units': len(units), 'clips': summaries, 'unresolved_reference_segments': segments,
            'selected_candidate': selected, 'selected_scores': comparisons[selected], 'all_saved_candidate_scores': comparisons,
            'type_scores': type_scores, 'verified_pair_stages': pair_scores['stages'], 'accepted_pair_groups': groups,
            'outside_clip_context_items_preserved_without_new_audit': sum(len(s['outside_clip_context_items'])
                for s in manifest['cohorts'].values() if s['group'] == name),
            'whole_event_false_records': sum(v['event_statuses'].get('no_physical_vehicle', 0) for v in summaries.values()),
            'outside_reference_window_events': sum(v['event_statuses'].get('outside_reference_window', 0) for v in summaries.values()),
            'unresolved_event_identities': sum(v['event_statuses'].get('unresolved', 0) for v in summaries.values())}
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'retrospective_archive_reference_scope_and_motion_clock_correction',
        'source_events': manifest['source_events'], 'repaired_motion_context_events': manifest['repaired_events'],
        'groups': report_groups, 'preserved_candidate_sha256': preserved,
        'new_candidate_http_requests': 0, 'new_gpu_jobs': 0, 'new_astra_task_submissions': 6,
        'first_audit_task_submissions': 3, 'corrected_context_reinspection_submissions': 3,
        'primary_reference_labels_changed': False, 'candidate_predictions_changed': False,
        'reference_association_changes_are_not_model_performance_improvements': True,
        'original_bad_evidence_preserved': True, 'independent_new_test': False,
        'time_coordinate_fix_changes_zero_offset_live_frame_times': False,
        'window_scope_rule': 'A known physical unit whose front crossed outside the selected clip cannot consume an optimistic in-window match; it is not labelled a false physical vehicle.',
        'original_32_evaluated': False, 'absolute_speed_validated': False, 'validated_for_automatic_updates': False,
        'uploaded': False, 'pushed': False, 'deployed': False, 'report_code_sha256': digest(Path(__file__)),
        'window_evaluator_sha256': digest(Path(__file__).with_name('event_window_evaluate.py'))}
    save(RUNS / 'event_archive_audit_report_v2.json', report)
    print(json.dumps({name: {'events': group['source_events'], 'false_events': group['whole_event_false_records'],
        'outside_window': group['outside_reference_window_events'], 'unresolved_events': group['unresolved_event_identities'],
        'before': {k: group['selected_scores']['prior_point_reference']['scenario'][k] for k in ('missed_unit_lower_bound', 'extra_anchor_lower_bound')},
        'after': {k: group['selected_scores']['whole_event_reference']['scenario'][k] for k in ('missed_unit_lower_bound', 'extra_anchor_lower_bound')}}
        for name, group in report_groups.items()}, indent=2))


if __name__ == '__main__':
    main()
