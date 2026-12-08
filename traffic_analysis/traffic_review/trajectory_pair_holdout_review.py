"""Source bindings for the frozen JEV routing and Gemma whole-event pair rule."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import anchor_point_review as point
from . import trajectory_pair_route as route
from . import trajectory_pair_route_v2 as packed
from .trajectory_pair_assemble_v2 import merge_reviews
from .trajectory_pair_holdout_setup import POLICY, PACKAGE, CAPTURE, verify_policy
from .evidence import SourceStore
from .export import export
from .pair_accounting import build
from .prepare import digest

RUNS = Path('traffic_analysis/traffic_review_runs')
POINTS = PACKAGE / 'point_inputs'
POINT_RUN = RUNS / 'trajectory_holdout_point_v8'
PAIRS = PACKAGE / 'trajectory_inputs'
PAIR_RUN = RUNS / 'trajectory_holdout_extra_pairs_v8'
PARENT = RUNS / 'trajectory_holdout_qwen_combined_v8'
TYPES = RUNS / 'trajectory_holdout_gemma_v8'
read, rows, save = route.read, route.rows, route.save


def route_pairs(events, raw, graph, name):
    groups = {key: g['canonical_event_id'] for g in graph['components'] for key in g['members']}
    for key in events:
        groups.setdefault(key, key)
    merged = {key for g in graph['components'] for key in g['members']}
    routing, pairs = [], {}
    for row in raw:
        if row.get('error') or row['prediction'] != 'nonvehicle':
            continue
        key = row['event_id']
        event = events[key]
        if key in merged:
            routing.append({'event_id': key, 'status': 'already_in_accepted_parent_group', 'pairs': []})
            continue
        by_group = {}
        for other in event['nearby_event_ids'][:6]:
            neighbour = events[other]
            if neighbour['session'] != event['session'] or abs(neighbour['session_time_s'] - event['session_time_s']) > 3:
                continue
            by_group.setdefault(groups[other], []).append(other)
        pair_ids = []
        for root, partners in sorted(by_group.items()):
            other = min(partners, key=lambda p: (abs(events[p]['session_time_s'] - event['session_time_s']), p))
            a, b = sorted((key, other))
            identity = 'pair_' + hashlib.sha256('|'.join((a, b)).encode()).hexdigest()[:12]
            pairs.setdefault(identity, {'pair_id': identity, 'event_a': a, 'event_b': b, 'dataset': name})
            pair_ids.append(identity)
        routing.append({'event_id': key, 'status': 'routed' if pair_ids else 'no_nearby_candidate_retain_event', 'pairs': pair_ids})
    return routing, sorted(pairs.values(), key=lambda p: p['pair_id'])


def dependencies():
    code = Path(__file__).parent
    policy = verify_policy()
    result = {'traffic_review/' + name: sha for name, sha in policy['runtime_code_sha256'].items()}
    result.update({'traffic_review/' + name: digest(code / name) for name in
                   ('trajectory_pair_holdout_review.py', 'trajectory_pair_holdout_setup.py')})
    result['qwen_client.py'] = policy['client_code_sha256']
    return result


def snapshot(folder, hashes):
    code = Path(__file__).parent.parent
    for relative, sha in hashes.items():
        assert digest(code / relative) == sha
        target = folder / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((code / relative).read_bytes())


def compatibility():
    verify_policy()
    manifest = read(packed.DATA / 'inputs.json')
    checked = []
    for name, spec in manifest['cohorts'].items():
        store = SourceStore(spec['source_data'])
        graph = read(Path(spec['parent_ledger']) / 'identity_graph.json')
        routing, pairs = route_pairs(store.events, rows(Path(spec['point_run']) / 'results.jsonl'), graph, name)
        expected = [c for c in manifest['cases'] if c['dataset'] == name]
        assert routing == spec['routing']
        assert pairs == [{k: c[k] for k in ('pair_id', 'event_a', 'event_b', 'dataset')} for c in expected]
        decisions = {r['pair_id']: r for r in rows(RUNS / 'trajectory_pair_gemma_trajectory_v2/results.jsonl') if r['dataset'] == name}
        merged, rejected = merge_reviews(store.events, graph, rows(Path(spec['parent_pair_run']) / 'results.jsonl'),
                                         decisions, decisions, 'trajectory')
        prior = RUNS / f'trajectory_pair_candidate_gemma_trajectory_{name}_v2'
        assert merged == rows(prior / 'pairs/results.jsonl')
        assert rejected == read(prior / 'pairs/config.json')['new_rejected_components']
        for case in expected:
            for image in case['anchors']:
                pixels = np.concatenate([cv2.imread(p['path']) for p in image['source_panels']], axis=0)
                np.testing.assert_array_equal(pixels, cv2.imread(image['path']))
        checked.append({'cohort': name, 'events': len(store.events), 'pairs': len(pairs),
                        'routing_exactly_equal': True, 'accounting_records_exactly_equal': True})
    save(PACKAGE / 'wrapper_compatibility_v2.json', {
        'checked_utc': datetime.now(timezone.utc).isoformat(), 'wrapper_sha256': digest(Path(__file__)),
        'selection_policy_sha256': digest(POLICY), 'cohorts': checked,
        'single_view_accounting_binding': 'Both function arguments bind the same trajectory records; mode trajectory consumes only its trajectory argument. No anchor call is fabricated.',
        'prior_compatibility_sha256': digest(PACKAGE / 'wrapper_compatibility.json'),
        'metadata_correction': 'Before new inference, add parent_manifest and parent_manifest_sha256 required by the unchanged point engine. No point inputs or new model answers existed.',
        'new_http_requests': 0, 'new_reference_annotations': 0, 'v8_frames_inspected': False})
    print(json.dumps({'events': sum(c['events'] for c in checked), 'pairs': sum(c['pairs'] for c in checked)}))


def verify_wrapper():
    verify_policy()
    assert read(PACKAGE / 'wrapper_compatibility_v2.json')['wrapper_sha256'] == digest(Path(__file__))


def prepare_points():
    verify_wrapper()
    if POINTS.exists():
        raise ValueError('Preserve existing point inputs')
    store = SourceStore(CAPTURE / 'review')
    cases = []
    for event in store.events.values():
        pixels, meta = store.frame(event['session'], event['session_time_s'])
        case_id = 'point_' + event['event_id'].replace(':', '_')
        frame = route.image(POINTS / 'source_frames' / (case_id + '.png'), pixels, meta)
        # Same source binding as prior point inputs; image width/height metadata
        # are unused by the frozen point prompt and rendering.
        cases.append({'case_id': case_id, 'event_id': event['event_id'], 'session': event['session'],
                      'requested_session_time_s': event['session_time_s'], 'target_xy': event['target_xy'],
                      'source_frame': frame, 'source_pixels_unannotated': True})
    hashes = dependencies()
    save(POINTS / 'inputs.json', {'frozen_utc': datetime.now(timezone.utc).isoformat(),
         'benchmark_kind': 'prospective_new_acquisition_same_camera', 'source_data': str(CAPTURE / 'review'),
         'source_manifest_sha256': digest(CAPTURE / 'review/source_events.json'), 'track_bank_sha256': store.track_bank_sha256,
         'selection_policy_sha256': digest(POLICY), 'parent_manifest': str(POLICY), 'parent_manifest_sha256': digest(POLICY),
         'selection': 'Every source event; routing only, no point-based deletion.',
         'reference_labels_loaded': False, 'cases': cases, 'backend': 'jev', 'condition': 'anchor_crop',
         'options': point.OPTIONS, 'crop_side_px': point.CROP_SIDE, 'code_sha256': hashes})
    snapshot(POINTS, hashes)
    print(json.dumps({'points': len(cases)}))


def context(output, manifest, stage):
    value = {'actual_scope': 'prospective_new_acquisition_same_camera', 'stage': stage,
             'selection_policy_sha256': digest(POLICY), 'manifest_sha256': digest(manifest),
             'wrapper_sha256': digest(Path(__file__)),
             'note': 'Unmodified engines retain development_reuse metadata; this receipt binds the prospective scope.'}
    if (output / 'prospective_context.json').exists():
        assert read(output / 'prospective_context.json') == value
    else:
        save(output / 'prospective_context.json', value)


def run_points(resume=False):
    verify_wrapper()
    context(POINT_RUN, POINTS / 'inputs.json', 'all_source_points_for_routing_only')
    point.DATA = POINTS
    point.run(argparse.Namespace(backend='jev', condition='anchor_crop', output=POINT_RUN, access_file=None, resume=resume))


def prepare_pairs():
    verify_wrapper()
    if PAIRS.exists():
        raise ValueError('Preserve existing pair inputs')
    store = SourceStore(CAPTURE / 'review')
    raw = rows(POINT_RUN / 'results.jsonl')
    assert len(raw) == len(store.events) and {r['event_id'] for r in raw} == set(store.events)
    ledger = PARENT / 'accounting'
    graph = read(ledger / 'identity_graph.json')
    cfg = read(ledger / 'config.json')
    routing, pairs = route_pairs(store.events, raw, graph, 'v8')
    cases = []
    for pair in pairs:
        original, strips = route.evidence(store, pair, PAIRS / 'evidence' / pair['pair_id'])
        anchors = []
        for label, parts in [('A', original[:2]), ('B', original[2:])]:
            pixels = [cv2.imread(p['path']) for p in parts]
            assert all(p.shape == (504, 640, 3) for p in pixels)
            anchors.append(route.image(PAIRS / 'evidence' / pair['pair_id'] / (label + '_anchors.png'),
                np.concatenate(pixels, axis=0), {'operation': 'two_full_source_frames_vertical',
                'bound_event_name': label, 'source_panels': parts, 'panel_height': 504,
                'panel_order': 'context_above_anchor', 'resize_applied': False, 'source_pixels_changed': False}))
        sources = {k + '_source': {field: store.events[pair[k]][field] for field in
                   ('session_time_s', 'target_xy', 'source_evidence')} for k in ('event_a', 'event_b')}
        cases.append(dict(pair, case_id=pair['pair_id'], **sources, anchors=anchors, trajectory_strips=strips))
    hashes = dependencies()
    save(PAIRS / 'inputs.json', {'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'prospective_new_acquisition_same_camera', 'selection_policy_sha256': digest(POLICY),
        'source_data': str(CAPTURE / 'review'), 'source_manifest_sha256': digest(CAPTURE / 'review/source_events.json'),
        'track_bank_sha256': store.track_bank_sha256, 'parent_ledger': str(ledger),
        'parent_graph_sha256': digest(ledger / 'identity_graph.json'), 'parent_pair_run': cfg['source_pair_run'],
        'parent_pair_results_sha256': cfg['pair_results_sha256'], 'point_run': str(POINT_RUN),
        'point_results_sha256': digest(POINT_RUN / 'results.jsonl'), 'source_events': len(raw),
        'routing': routing, 'cases': cases, 'reference_labels_loaded': False,
        'backend': 'gemma', 'condition': 'trajectory', 'maximum_images_per_request': 4,
        'new_false_event_deletions_permitted': False, 'type_changes_permitted': False, 'code_sha256': hashes})
    snapshot(PAIRS, hashes)
    print(json.dumps({'initial_nonvehicle_answers': len(routing), 'new_pairs': len(cases)}))


def run_pairs(access_file, resume=False):
    verify_wrapper()
    context(PAIR_RUN, PAIRS / 'inputs.json', 'gemma_whole_event_trajectory_pairs')
    packed.DATA = PAIRS
    packed.run(argparse.Namespace(backend='gemma', condition='trajectory', output=PAIR_RUN,
                                  access_file=access_file, resume=resume))


def assemble():
    verify_wrapper()
    manifest = read(PAIRS / 'inputs.json')
    store = SourceStore(CAPTURE / 'review')
    ledger = Path(manifest['parent_ledger'])
    parent_run = Path(manifest['parent_pair_run'])
    assert digest(ledger / 'identity_graph.json') == manifest['parent_graph_sha256']
    assert digest(parent_run / 'results.jsonl') == manifest['parent_pair_results_sha256']
    reviews = {r['pair_id']: r for r in rows(PAIR_RUN / 'results.jsonl')}
    assert set(reviews) == {c['pair_id'] for c in manifest['cases']}
    merged, rejected = merge_reviews(store.events, read(ledger / 'identity_graph.json'),
                                     rows(parent_run / 'results.jsonl'), reviews, reviews, 'trajectory')
    output = RUNS / 'trajectory_holdout_candidate_v8'
    pair = output / 'pairs'
    save(pair / 'config.json', dict(read(parent_run / 'config.json'),
        backend='parent_plus_gemma', benchmark_kind='prospective_whole_event_pair_v8',
        requested_pair_ids=[r['pair_id'] for r in merged], parent_results_sha256=digest(parent_run / 'results.jsonl'),
        route_backend='gemma', route_mode='trajectory', route_rule_sha256=digest(POLICY),
        route_manifest_sha256=digest(PAIRS / 'inputs.json'), route_source_runs={str(PAIR_RUN): digest(PAIR_RUN / 'results.jsonl')},
        new_rejected_components=rejected))
    (pair / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in merged))
    accounting = output / 'accounting'
    pair_payload = build(pair, store, accounting)
    typed = [r for r in rows(TYPES / 'results.jsonl') if r['task'] == 'vehicle_class']
    identity = rows(accounting / 'results.jsonl')
    combined = output / 'combined'
    save(combined / 'config.json', {'dataset_id': read(TYPES / 'config.json')['dataset_id'],
        'benchmark_kind': 'prospective_whole_event_pair_v8', 'backend': 'gemma_types_plus_gemma_event_pairs',
        'mode': 'trajectory', 'source_manifest_sha256': manifest['source_manifest_sha256'],
        'track_bank_sha256': store.track_bank_sha256, 'requested_case_ids': [r['case_id'] for r in typed + identity],
        'route_rule_sha256': digest(POLICY),
        'source_runs': {str(p): digest(p / 'results.jsonl') for p in (TYPES, pair, accounting)}})
    (combined / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in typed + identity))
    payload = export(combined, store, store.data_dir / 'geometry_audit.json', combined / 'dashboard_review.json')
    payload['pair_review'] = pair_payload['pair_review']
    binding = {e['event_id']: e['scenario'] for e in pair_payload['events']}
    for event in payload['events']:
        for field in ('class_identity_binding', 'crossing_time_status'):
            if field in binding[event['event_id']]:
                event['scenario'][field] = binding[event['event_id']][field]
    usage = dict(read(PARENT / 'dashboard_review.json')['selected_policy_resource_usage'])
    point_attempts = sum(r['event'] == 'started' for r in rows(POINT_RUN / 'http_journal.jsonl'))
    pair_attempts = sum(r['event'] == 'started' for r in rows(PAIR_RUN / 'http_journal.jsonl'))
    usage.update(parent_http_requests=usage['http_requests'], initial_presence_http_attempts=point_attempts,
                 event_pair_http_requests=pair_attempts, http_requests=usage['http_requests'] + point_attempts + pair_attempts,
                 note='All selected operations on the new acquisition; elapsed case times are stage sums, not service latency.')
    payload['selected_policy_resource_usage'] = usage
    payload['event_pair_route'] = {'backend': 'gemma', 'mode': 'trajectory', 'rule_sha256': digest(POLICY),
        'inputs_sha256': digest(PAIRS / 'inputs.json'), 'routing': manifest['routing'], 'new_rejected_components': rejected,
        'point_based_false_event_deletions': 0, 'type_answers_changed': False, 'independent_new_acquisition': True}
    (combined / 'dashboard_review.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({'source_events': len(payload['events']), 'new_pairs': len(reviews), 'http_attempts': usage['http_requests']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('compatibility', 'prepare_points', 'run_points', 'prepare_pairs', 'run_pairs', 'assemble'))
    parser.add_argument('--access-file')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage == 'run_points':
        run_points(args.resume)
    elif args.stage == 'run_pairs':
        if not args.access_file:
            parser.error('Gemma requires an access file')
        run_pairs(args.access_file, args.resume)
    else:
        globals()[args.stage]()
