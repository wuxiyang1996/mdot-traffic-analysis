"""Audited, post-hoc reference sensitivity; never replace the frozen primary."""
import argparse
import copy
import importlib.util
from collections import Counter
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .local_review_pipeline import utc
from .prepare import digest
from .trajectory_pair_route import read, save

# Reconciliation of the two source enumerations, independent of model answers.
EXISTING = {
    'A': {1: 71, 2: 72, 3: 73, 5: 74, 6: 75},
    'B': {1: 127, 2: 128, 4: 129, 5: 130, 6: 132, 7: 131},
    'C': {1: 141, 2: 142, 3: 143, 4: 144, 5: 145, 7: 146, 8: 147},
}
ADDED = {'cc-A-v004', 'cc-B-v003', 'cc-C-v006'}
INTERIOR = {'cc-A-v004'}


def primary(package):
    identity.load_reference = load_reference
    return identity.references(package)


def build(package):
    base = primary(package)
    _, clips, units, _, associations, _, _ = base
    folder = package / 'count_reference_countercheck'
    packet_path = folder / 'source_packet.json'
    annotation_path = folder / 'astra_counter_reference.json'
    link_packet_path = folder / 'association_packet.json'
    link_path = folder / 'astra_counter_associations.json'
    packet, annotation, link_packet, links = map(read, (packet_path, annotation_path, link_packet_path, link_path))
    assert annotation['source_packet_sha256'] == digest(packet_path)
    assert links['inputs_sha256'] == digest(link_packet_path)
    assert link_packet['counter_reference_sha256'] == digest(annotation_path)
    assert digest(Path(packet['video'])) == packet['source_video_sha256']
    for field in ('detector_proposals_seen', 'primary_reference_answers_seen', 'candidate_model_outputs_seen'):
        assert annotation[field] is False
    for field in ('candidate_model_outputs_seen', 'old_association_answers_seen_for_these_events'):
        assert links[field] is False
    hashes = {}
    def check(path, expected=None):
        path = Path(path).resolve()
        actual = digest(path)
        assert expected is None or actual == expected, path
        hashes[str(path)] = actual
        return str(path)
    for path in (packet_path, annotation_path, link_packet_path, link_path,
                 package / 'live_v10/astra_reference.json', package / 'live_v10/astra_associations.json'):
        check(path)
    times = {}
    for window in packet['windows']:
        for sheet in window['contact_sheets']:
            times[check(sheet['path'], sheet['sha256'])] = [f['clip_time_s'] for f in sheet['frames']]
    extra = package / 'live_v10/detail_count_extra_boundaries'
    for sheet in read(extra / 'frames.json'):
        times[check(sheet['path'], sheet['sha256'])] = [f['clip_time_s'] for f in sheet['frames']]
    for name in ('renderer.py', 'frames.json', 'frames_per_frame_original.json', 'metadata_compatibility_receipt.json'):
        check(extra / name)
    spec = importlib.util.spec_from_file_location('counter_source_renderer', extra / 'renderer.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.verify()  # Decode recorded PTS; exact six-sheet RGB reproduction.
    counter = {}
    for window, requested in zip(annotation['windows'], packet['windows']):
        assert window['id'] == requested['id']
        assert {str(Path(p).resolve()) for p in window['all_sheets_inspected']} == {
            str(Path(s['path']).resolve()) for s in requested['contact_sheets']}
        for unit in window['vehicles']:
            key, t = unit['reference_id'], unit['crossing_clip_time_s']
            assert key not in counter and requested['start_s'] <= t < requested['end_s']
            assert 125 <= unit['gate_x_px'] <= 420 and unit['vehicle_class'] in packet['classes']
            assert unit['lane'] in ('L1', 'L2', 'L3', 'L4', 'L5')
            bracket = unit['crossing_bracket_s']
            assert 0 <= bracket[0] <= t <= bracket[1] <= clips['live_v10']['duration_s']
            cited = []
            for evidence in unit['evidence']:
                source = times[str(Path(evidence['sheet']).resolve())]
                assert all(any(abs(t-s) < .0011 for s in source) for t in evidence['frame_times_s'])
                cited.extend(evidence['frame_times_s'])
            assert all(any(abs(t-s) < .0011 for s in cited) for t in bracket)
            counter[key] = unit
    existing = {f'cc-{w}-v{c:03d}': f'lv10p1-v{p:03d}' for w, mapping in EXISTING.items() for c, p in mapping.items()}
    assert set(counter) == set(existing) | ADDED and len(set(existing.values())) == len(existing)
    comparisons = []
    for c, p in existing.items():
        original, other = units[p], counter[c]
        # Only reconcile nearby, same-lane crossings; retain all label differences.
        assert abs(original['crossing_clip_time_s'] - other['crossing_clip_time_s']) < .15
        assert original['lane'] == other['lane']
        comparisons.append(dict(primary_reference_id=p, counter_reference_id=c,
            primary_class=original['vehicle_class'], counter_class=other['vehicle_class'],
            class_agrees=original['vehicle_class'] == other['vehicle_class'],
            time_difference_s=other['crossing_clip_time_s'] - original['crossing_clip_time_s']))
    # The first short window's possible boundary pickup is already in the full clip.
    boundary = annotation['windows'][0]['unresolved_segments']
    assert len(boundary) == 1 and boundary[0]['possible_additional_vehicles_max'] == 1
    assert units['lv10p1-v070']['crossing_bracket_s'][0] <= boundary[0]['start_s'] <= units['lv10p1-v070']['crossing_bracket_s'][1]
    assert not any(w['unresolved_segments'] for w in annotation['windows'][1:])
    packets = {r['event_id']: r for r in link_packet['items']}
    assert {r['event_id'] for r in links['items']} == set(packets)
    assert {r['counter_unit_reference_id'] for r in links['items']} == ADDED
    updates = []
    for link in links['items']:
        event = link['event_id']; item = packets[event]
        assert associations[event]['association_status'] == 'unresolved'
        assert link['association_status'] == 'matched_reference'
        required = {check(item['initial_contact_sheet'], item['initial_contact_sha256']),
                    check(item['trajectory_sheet'], item['trajectory_sha256'])}
        for frame in item['initial_frames'] + item['trajectory_frames']:
            check(frame['path'], frame['sha256'])
        observed = {str(Path(p).resolve()) for p in link['evidence']}
        assert required <= observed and observed <= set(hashes)
        updates.append(dict(link, unit_reference_id=link['counter_unit_reference_id']))
    record = dict(created_utc=utc(), scope='posthoc_source_countercheck_reference_sensitivity',
        reference_kind='Astra model reference, not human ground truth',
        selection='All three original association concerns about omitted physical vehicles; not a fresh full-clip holdout.',
        candidate_answers_seen_by_counter_reviewers=False,
        reporting_code_written_after_type_results_seen=True,
        primary_count=len(units), supplemented_count=len(units) + len(ADDED),
        additions=[counter[k] for k in sorted(ADDED)], association_updates=updates,
        interior_addition_ids=sorted(INTERIOR), near_lateral_boundary_ids=sorted(ADDED - INTERIOR),
        existing_unit_comparisons=comparisons,
        boundary_possibility_already_in_primary=dict(reference_id='lv10p1-v070', segment=boundary[0],
            additional_global_units=0, reconciliation='Same location and cited crossing frames; the short-window temporal boundary does not add a global vehicle.'),
        all_existing_primary_classes_preserved=True,
        source_pixel_verification=dict(sheets=6, panels=37, exact_RGB=True, renderer='Pillow RGB default bicubic, recorded PTS'),
        evidence_sha256=hashes, evaluator_sha256=digest(Path(__file__)),
        limits=['Two additions cross close to the gate endpoint with partial occlusion; evaluate an interior-only variant too.',
                'Two existing-unit class disagreements remain separate; neither silently replaces the primary class.',
                'The original primary reference and association files are unchanged.'])
    save(folder / 'sensitivity_sidecar.json', record)
    return record


def variants(package):
    record = read(package / 'count_reference_countercheck/sensitivity_sidecar.json')
    for path, expected in record['evidence_sha256'].items():
        assert digest(Path(path)) == expected, path
    base = primary(package)
    output = {'primary_471': base}
    for name, selected in [('interior_472', INTERIOR), ('supplemented_474', ADDED), ('counter_class_sensitivity_474', ADDED)]:
        value = copy.deepcopy(base)
        _, clips, units, _, associations, _, _ = value
        clip = clips['live_v10']
        for unit in record['additions']:
            key = unit['reference_id']
            if key not in selected:
                continue
            assert key not in units
            units[key] = dict(unit, manual_vehicle_id=key, clip_id='live_v10', session=clip['session'],
                session_time_s=clip['offset_s'] + unit['crossing_clip_time_s'],
                bracket_width_s=unit['crossing_bracket_s'][1] - unit['crossing_bracket_s'][0])
        for update in record['association_updates']:
            if update['unit_reference_id'] in selected:
                associations[update['event_id']] = copy.deepcopy(update)
        if name == 'counter_class_sensitivity_474':
            for comparison in record['existing_unit_comparisons']:
                units[comparison['primary_reference_id']]['vehicle_class'] = comparison['counter_class']
        output[name] = value
    return output


def types(package, run, output):
    output.mkdir(exist_ok=False, parents=True)
    sets = variants(package)
    saved = identity.references
    results = {}
    try:
        for name, value in sets.items():
            identity.references = lambda package, value=value: value
            raw = identity.task_scores(package, run / 'types', output / (name + '.json'))
            details = [r for r in raw['details'] if r['eligible']]
            results[name] = dict(raw['tasks']['vehicle_class'],
                baseline_correct=sum(r['baseline_correct'] for r in details),
                corrections=sum(r['correct'] and not r['baseline_correct'] for r in details),
                regressions=sum(not r['correct'] and r['baseline_correct'] for r in details),
                unique_reference_units=len({r['reference_unit_id'] for r in details}),
                confusion={label: dict(Counter(r['prediction'] for r in details if r['reference'] == label))
                           for label in ('passenger_car', 'truck', 'unknown')})
    finally:
        identity.references = saved
    primary_saved = read(run / 'type_evaluation_primary_v1/type_scores.json')
    assert read(output / 'primary_471.json') == primary_saved
    report = dict(completed_utc=utc(), variants=results, event_level_scores=True,
        reference_kind='Astra model reference, not human ground truth',
        reference_sidecar_sha256=digest(package / 'count_reference_countercheck/sensitivity_sidecar.json'),
        type_results_sha256=digest(run / 'types/results.jsonl'),
        resources=read(package / 'type_checkpoint.json')['resources'],
        original_32_evaluated=False, new_model_requests=0,
        automatic_updates_allowed=False, evaluator_sha256=digest(Path(__file__)))
    save(output / 'report.json', report)
    print(results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['build', 'types'])
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--run', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.action == 'build':
        build(a.package)
    else:
        types(a.package, a.run, a.output)
