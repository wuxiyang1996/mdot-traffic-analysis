"""Whole-event reference audit for every in-clip event in the two archive tests."""
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .event_cohort_audit import frame_file, read, save
from .event_trajectory_audit import observations
from .evidence import SourceStore
from .prepare import digest

BASE = Path('traffic_analysis/traffic_review_data')
ROOT = BASE / 'event_archive_audit_v1'
PACKAGES = {'validation': BASE / 'astra_validation_v1', 'confirmation': BASE / 'astra_confirmation_v2'}


def prepare():
    if ROOT.exists():
        raise ValueError('Preserve the archived audit')
    store = SourceStore(BASE)
    template = read(BASE / 'event_trajectory_audit_v1/inputs.json')
    cohorts = {}
    for group, package in PACKAGES.items():
        for spec in read(package / 'manifest.json')['clips']:
            clip = spec['clip_id']
            primary = package / clip
            original = read(primary / 'associations/inputs.json')
            sources = {r['event_id']: r for r in original['items'] if r['within_primary_clip']}
            assert set(sources) == {key for key, e in store.events.items() if e['clip_id'] == clip}
            folder = ROOT / clip
            items = []
            for key in sorted(sources, key=lambda key: store.events[key]['session_time_s']):
                event, old = store.events[key], sources[key]
                output = folder / 'evidence' / key.replace(':', '_')
                output.mkdir(parents=True)
                panels, frames = [], []
                selected = observations(event) or [{'session_time_s': event['session_time_s'], 'kind': 'no_nearby_observation_context'}]
                for i, obs in enumerate(selected):
                    if not 0 <= obs['session_time_s'] < store.session_durations[event['session']]:
                        continue
                    pixels, meta = store.frame(event['session'], obs['session_time_s'])
                    raw = frame_file(output, f'source_{i}.png', pixels, meta)
                    marked = pixels.copy()
                    box = obs.get('box_pixels')
                    if box:
                        cv2.rectangle(marked, tuple(round(v) for v in box[:2]), tuple(round(v) for v in box[2:]), (255, 255, 0), 1)
                    cv2.line(marked, (125, 300), (420, 300), (120, 120, 120), 1)
                    x, y = [round(v) for v in event['target_xy']]
                    cv2.drawMarker(marked, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)
                    header = np.zeros((28, 640, 3), np.uint8)
                    title = f'{key} session {meta["session_time_s"]:.3f}s; AUTO box; FIXED point'
                    cv2.putText(header, title, (3, 19), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(np.concatenate([header, marked], axis=0))
                    frames.append(dict(raw, automatic_observation=obs, title=title, detector_identity_verified=False,
                                       marker_coordinates=event['target_xy'], marker_is_fixed_road_point=True))
                assert panels
                trajectory = frame_file(output, 'trajectory.png', np.concatenate(panels, axis=1), {})
                pixels, meta = store.frame(event['session'], event['session_time_s'])
                anchor = frame_file(output, 'target_source.png', pixels, meta)
                x, y = [round(v) for v in event['target_xy']]
                left, top, right, bottom = max(0, x-40), max(0, y-30), min(640, x+40), min(480, y+30)
                crop = cv2.resize(pixels[top:bottom, left:right], ((right-left)*3, (bottom-top)*3), interpolation=cv2.INTER_NEAREST)
                close = frame_file(output, 'target_crop.png', crop, dict(meta, source_box_pixels=[left, top, right, bottom],
                    nearest_neighbor_scale=3, marker_applied=False, source_path=anchor['path'],
                    target_center_in_crop_xy=[(x-left)*3, (y-top)*3]))
                items.append({'event_id': key, 'clip_id': clip, 'clip_time_s': event['target_time_s'],
                    'session_time_s': event['session_time_s'], 'target_xy': event['target_xy'],
                    'source_evidence': event['source_evidence'], 'track_association': event['track_association'],
                    'motion_observation': event['motion_observation'], 'source_event_identity_verified': False,
                    'initial_contact_sheet': old['sheet'], 'initial_contact_sha256': old['sheet_sha256'],
                    'initial_frames': old['frames'], 'trajectory_sheet': trajectory['path'],
                    'trajectory_sha256': trajectory['sha256'], 'trajectory_frames': frames,
                    'target_source_frame': anchor, 'target_crop': close})
            packet = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'retrospective_archive_whole_event_reference_audit',
                'group': group, 'clip_id': clip, 'selection': 'Every in-clip source event, without reference-status filtering.',
                'source_data': str(BASE), 'source_manifest_sha256': digest(BASE / 'source_events.json'),
                'source_video_sha256': store.clips[clip]['sha256'], 'clip_session_offset_s': store.clips[clip]['offset_s'],
                'primary_reference': str(primary / 'astra_reference.json'),
                'primary_reference_sha256': digest(primary / 'astra_reference.json'),
                'primary_packet': str(primary / 'packet.json'), 'primary_packet_sha256': digest(primary / 'packet.json'),
                'original_association_input_sha256': digest(primary / 'associations/inputs.json'),
                'candidate_answers_supplied': False, 'old_association_answers_supplied': False,
                'prior_results_known_to_designer': True, 'independent_new_acquisition': False,
                'primary_references_replaced': False, 'protocol': template['protocol'], 'schema': template['schema'],
                'time_note': 'Primary references use clip time; trajectory headers use session time. Use clip_session_offset_s and actual frame metadata to compare.',
                'outside_clip_context_items_retained_without_this_audit': [r['event_id'] for r in original['items'] if not r['within_primary_clip']],
                'items': items, 'preparation_code_sha256': digest(Path(__file__)),
                'observation_selector_sha256': digest(Path(__file__).with_name('event_trajectory_audit.py'))}
            save(folder / 'inputs.json', packet)
            cohorts[clip] = {'group': group, 'original_package': str(package), 'clip_id': clip,
                'inputs': str(folder / 'inputs.json'), 'inputs_sha256': digest(folder / 'inputs.json'),
                'source_events': len(items), 'outside_clip_context_items': packet['outside_clip_context_items_retained_without_this_audit'],
                'primary_reference_sha256': packet['primary_reference_sha256']}
    save(ROOT / 'manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'cohorts': cohorts,
        'source_events': sum(c['source_events'] for c in cohorts.values()),
        'source_manifest_sha256': digest(BASE / 'source_events.json'),
        'primary_references_changed': False, 'new_candidate_http_requests': 0, 'new_gpu_jobs': 0,
        'code_sha256': digest(Path(__file__))})
    (ROOT / 'source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({k: c['source_events'] for k, c in cohorts.items()}))


if __name__ == '__main__':
    prepare()
