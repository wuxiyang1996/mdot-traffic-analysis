"""Prepare/run whole-event pair reviews with explicit clip-to-session clocks.

This is a new entry point for future inputs. The frozen v8 trial continues to
use its original zero-offset engine and is not migrated to this version.
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import trajectory_pair_route_v2 as packed
from .anchor_point_review import render
from .event_observation_times import observations
from .evidence import SourceStore
from .prepare import digest
from .trajectory_pair_route import BACKENDS, CONDITIONS, image, read, save


def evidence(store, pair, folder):
    """Return two packed anchors and two native trajectory strips, with PTS."""
    anchors, strips = [], []
    for name, key in (('A', 'event_a'), ('B', 'event_b')):
        event = store.events[pair[key]]
        target = event['target_xy']
        clip_offset = store.clips[event['clip_id']]['offset_s']
        selected = observations(event, clip_offset)
        parts, anchor_pixels = [], []
        for role, offset in (('CONTEXT', -.3), ('ANCHOR', 0.)):
            pixels, meta = store.frame(event['session'], max(0., event['session_time_s'] + offset))
            if pixels.shape != (480, 640, 3):
                raise ValueError('This camera evidence format requires native 640x480 frames')
            raw = image(folder / f'{name}_{role}_source.png', pixels, meta)
            title = f'EVENT {name} {role} t={meta["session_time_s"]:.3f}s'
            view = render(pixels, target, [0, 0, 640, 480], title)
            parts.append(image(folder / f'{name}_{role}.png', view, dict(
                operation='event_bound_full_frame', source_frame=raw,
                bound_event_id=event['event_id'], bound_event_name=name,
                bound_event_role=role, target_xy=target, title=title,
                header_height=24, source_box_pixels=[0, 0, 640, 480])))
            anchor_pixels.append(view)
        anchors.append(image(folder / f'{name}_anchors.png', np.concatenate(anchor_pixels, axis=0), dict(
            operation='two_full_source_frames_vertical', bound_event_name=name,
            bound_event_id=event['event_id'], source_panels=parts, panel_height=504,
            panel_order='context_above_anchor', resize_applied=False, source_pixels_changed=False)))
        panels, frames = [], []
        skipped = []
        for i, obs in enumerate(selected):
            when = obs['session_time_s']
            if not 0 <= when < store.session_durations[event['session']]:
                skipped.append(dict(obs, reason='outside_continuous_recording_session'))
                continue
            pixels, meta = store.frame(event['session'], when)
            raw = image(folder / f'{name}_trajectory_{i}_source.png', pixels, meta)
            box = obs.get('box_pixels')
            center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] if box else target
            left = min(480, max(0, round(center[0]) - 80))
            top = min(320, max(0, round(center[1]) - 80))
            region = [left, top, left + 160, top + 160]
            crop = pixels[top:top + 160, left:left + 160].copy()
            if box:
                cv2.rectangle(crop, (round(box[0] - left), round(box[1] - top)),
                              (round(box[2] - left), round(box[3] - top)), (255, 255, 0), 1)
            title = f'{name} {meta["session_time_s"]:.3f}s'
            header = np.zeros((24, 160, 3), np.uint8)
            cv2.putText(header, title, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(np.concatenate([header, crop], axis=0))
            frames.append(dict(raw, automatic_observation=obs, source_box_pixels=region,
                title=title, crop_binding='automatic_box_center' if box else 'fixed_event_region',
                identity_verified=False))
        if not panels:
            raise ValueError('No trajectory frame lies in this continuous recording session')
        strips.append(image(folder / f'{name}_trajectory.png', np.concatenate(panels, axis=1), dict(
            operation='native_trajectory_strip', bound_event_id=event['event_id'],
            bound_event_name=name, source_frames=frames, panel_width=160, header_height=24,
            identity_verified=False, resize_applied=False, skipped_observations=skipped,
            event_clip_id=event['clip_id'], event_clip_session_offset_s=clip_offset)))
    return anchors, strips


def validate_pairs(store, pairs):
    ids = set()
    for pair in pairs:
        key = pair['pair_id']
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key in ids:
            raise ValueError('Pair IDs must be unique safe filenames')
        ids.add(key)
        a, b = store.events[pair['event_a']], store.events[pair['event_b']]
        if a['event_id'] == b['event_id'] or a['session'] != b['session']:
            raise ValueError('Pairs must contain distinct events in one continuous session')


def prepare(pair_manifest, output):
    if output.exists():
        raise ValueError('Preserve existing evidence; choose a new output directory')
    spec = read(pair_manifest)
    source = Path(spec['source_data'])
    if digest(source / 'source_events.json') != spec['source_manifest_sha256']:
        raise ValueError('Pair manifest belongs to a different source ledger')
    store = SourceStore(source)
    validate_pairs(store, spec['pairs'])
    cases = []
    for pair in spec['pairs']:
        anchors, strips = evidence(store, pair, output / 'evidence' / pair['pair_id'])
        sources = {key + '_source': {field: store.events[pair[key]][field] for field in
                   ('session_time_s', 'target_xy', 'source_evidence')} for key in ('event_a', 'event_b')}
        cases.append(dict(pair, case_id=pair['pair_id'], dataset=spec['dataset_id'],
                          **sources, anchors=anchors, trajectory_strips=strips))
    code = Path(__file__).parent.parent
    names = ('trajectory_pair_route_v3.py', 'trajectory_pair_route_v2.py', 'trajectory_pair_route.py',
             'event_observation_times.py', 'event_trajectory_audit.py', 'anchor_point_review.py',
             'evidence.py', 'prepare.py', 'short_review.py', 'transport.py')
    files = [code / 'traffic_review' / name for name in names] + [code / 'qwen_client.py']
    hashes = {str(p.relative_to(code)): digest(p) for p in files}
    save(output / 'inputs.json', dict(
        frozen_utc=datetime.now(timezone.utc).isoformat(), scope='source_clock_corrected_pair_review',
        benchmark_kind='development_reuse', independent_validation=False,
        source_data=str(source), source_manifest_sha256=spec['source_manifest_sha256'],
        track_bank_sha256=store.track_bank_sha256, pair_manifest=str(pair_manifest),
        pair_manifest_sha256=digest(pair_manifest), cases=cases, reference_labels_loaded=False,
        pair_selection_changed=False, maximum_images_per_request=4,
        condition_input_counts={'anchors': 2, 'trajectory': 4}, code_sha256=hashes,
        original_candidate_outputs_modified=False, automatic_updates_permitted=False,
        correction='Convert motion clip-local timestamps once; retain detector session timestamps.'))
    for p in files:
        target = output / 'source' / p.relative_to(code)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes())
    print(json.dumps({'pairs_prepared': len(cases), 'new_http_requests': 0, 'data': str(output)}))


def run(args):
    manifest = read(args.data / 'inputs.json')
    source = Path(manifest['source_data'])
    if digest(source / 'source_events.json') != manifest['source_manifest_sha256']:
        raise ValueError('Source ledger changed after evidence preparation')
    if digest(Path(manifest['pair_manifest'])) != manifest['pair_manifest_sha256']:
        raise ValueError('Pair selection changed after evidence preparation')
    packed.DATA = args.data
    packed.run(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('run')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--backend', choices=BACKENDS, required=True)
    p.add_argument('--condition', choices=CONDITIONS, default='trajectory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--access-file', type=Path)
    p.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.pairs, args.output)
    else:
        if args.backend == 'gemma' and not args.access_file:
            parser.error('Gemma requires --access-file')
        run(args)
