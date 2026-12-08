"""Expose simultaneous automatic track proposals without treating IDs as truth."""
import math
from pathlib import Path

import cv2
import numpy as np

from .trajectory_pair_route import image

COLORS = ((0, 255, 255), (255, 255, 0))


def clipped_area(box):
    left, top, right, bottom = box
    return max(0., min(640., right) - max(0., left)) * max(0., min(480., bottom) - max(0., top))


def support(store, pair):
    events = [store.events[pair[key]] for key in ('event_a', 'event_b')]
    assert events[0]['session'] == events[1]['session']
    tracks = [f"{e['session']}:{e['track_association']['track_id']}" if e['track_association']['track_id'] else None for e in events]
    result = dict(track_ids=tracks, identity_verified=False,
                  binding_kinds=[e['track_association']['kind'] for e in events])
    if any(key not in store.tracks for key in tracks):
        return dict(result, supported=False, reason='missing_automatic_track')
    anchor_boxes = []
    for event, key in zip(events, tracks):
        try:
            box, meta = store.track_box(key, event['session_time_s'])
        except ValueError:
            return dict(result, supported=False, reason='no_track_box_near_event_anchor')
        anchor_boxes.append(dict(box_pixels=box, geometry_source=meta))
    low = max(min(e['session_time_s'] for e in events) - .6, *(store.track_times[k][0] for k in tracks))
    high = min(max(e['session_time_s'] for e in events) + .6, *(store.track_times[k][-1] for k in tracks))
    candidates = []
    for when in sorted(set(store.track_times[tracks[0]]) | set(store.track_times[tracks[1]])):
        if not low <= when <= high:
            continue
        try:
            boxes = [store.track_box(key, when) for key in tracks]
        except ValueError:
            continue
        score = min(clipped_area(box) for box, _ in boxes)
        if score <= 0:
            continue
        candidates.append(dict(session_time_s=when, score_min_visible_box_area=score,
            proposals=[dict(box_pixels=box, geometry_source=meta) for box, meta in boxes]))
    ranked = sorted(candidates, key=lambda c: (-c['score_min_visible_box_area'], c['session_time_s']))
    if not ranked:
        return dict(result, supported=False, reason='no_shared_track_observation', search_window_s=[low, high])
    first = ranked[0]
    second = next((c for c in ranked[1:] if abs(c['session_time_s'] - first['session_time_s']) >= .199), None)
    if second is None:
        return dict(result, supported=False, reason='less_than_two_shared_times_0p2s_apart', search_window_s=[low, high])
    selected = sorted([first, second], key=lambda c: c['session_time_s'])
    return dict(result, supported=True, reason='two_shared_automatic_track_observations',
        search_window_s=[low, high], eligible_shared_times=len(candidates), anchors=anchor_boxes, selected=selected)


def render(pixels, boxes, region, title, anchor=None):
    left, top, right, bottom = region
    crop = pixels[top:bottom, left:right].copy()
    for label, box, color in boxes:
        cv2.rectangle(crop, (round(box[0] - left), round(box[1] - top)),
                      (round(box[2] - left), round(box[3] - top)), color, 1)
        x = min(max(1, round(box[0] - left)), max(1, crop.shape[1] - 20))
        y = min(max(12, round(box[1] - top) - 3), crop.shape[0] - 2)
        cv2.putText(crop, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    if anchor is not None:
        cv2.drawMarker(crop, (round(anchor[0] - left), round(anchor[1] - top)), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
    header = np.zeros((24, crop.shape[1], 3), np.uint8)
    cv2.putText(header, title, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([header, crop], axis=0)


def evidence(store, pair, folder, binding):
    assert binding['supported']
    events = [store.events[pair[key]] for key in ('event_a', 'event_b')]
    frames = []
    for index, event in enumerate(events):
        label, key = 'AB'[index], binding['track_ids'][index]
        pixels, meta = store.frame(event['session'], event['session_time_s'])
        box, geometry = store.track_box(key, meta['session_time_s'])
        raw = image(folder / f'{label}_source.png', pixels, meta)
        title = f'ANCHOR {label} t={meta["session_time_s"]:.3f}s; box is a proposal'
        boxes = [(label, box, COLORS[index])]
        shown = render(pixels, boxes, [0, 0, 640, 480], title, event['target_xy'])
        frames.append(image(folder / f'{label}_anchor.png', shown, dict(
            operation='event_anchor_with_automatic_track_box', source_frame=raw,
            bound_event_id=event['event_id'], bound_event_name=label, track_id=key,
            track_identity_verified=False, target_xy=event['target_xy'], title=title,
            boxes=[dict(label=label, box_pixels=box, color=list(COLORS[index]), geometry_source=geometry)],
            source_box_pixels=[0, 0, 640, 480], header_height=24, resize_applied=False)))
    for index, sample in enumerate(binding['selected']):
        pixels, meta = store.frame(events[0]['session'], sample['session_time_s'])
        proposals = [store.track_box(key, meta['session_time_s']) for key in binding['track_ids']]
        boxes = [dict(label='AB'[i], box_pixels=box, color=list(COLORS[i]), geometry_source=geometry)
                 for i, (box, geometry) in enumerate(proposals)]
        region = [max(0, math.floor(min(b['box_pixels'][0] for b in boxes)) - 32),
                  max(0, math.floor(min(b['box_pixels'][1] for b in boxes)) - 32),
                  min(640, math.ceil(max(b['box_pixels'][2] for b in boxes)) + 32),
                  min(480, math.ceil(max(b['box_pixels'][3] for b in boxes)) + 32)]
        raw = image(folder / f'shared_{index}_source.png', pixels, meta)
        title = f'A+B SAME FRAME t={meta["session_time_s"]:.3f}s'
        shown = render(pixels, [(b['label'], b['box_pixels'], b['color']) for b in boxes], region, title)
        frames.append(image(folder / f'shared_{index}.png', shown, dict(
            operation='synchronized_native_pair_crop', source_frame=raw, boxes=boxes,
            track_ids=binding['track_ids'], bound_event_ids=[e['event_id'] for e in events],
            automatic_identity_verified=False, source_box_pixels=region, title=title,
            header_height=24, resize_applied=False, proposed_shared_time_s=sample['session_time_s'])))
    return frames


def prompt(case, choices):
    a, b = case['events']
    text = (
        'Associate two complete road-going traffic units using ORIGINAL video evidence. '
        'Images 1 and 2 show event A and event B at their own anchor times. '
        'A cross is an approximate fixed road location. A source event can refer to a passing vehicle even if the cross touches pavement. '
        'Images 3 and 4 each show BOTH automatic track proposals A and B IN THE SAME SOURCE FRAME at the stated time. '
        'The yellow A and cyan B boxes follow automatic detector tracks. Boxes and track IDs are proposals, not ground truth. '
        'Check the visible objects and continuity from the anchors. Two boxes can be duplicate detections or cover separate parts of one truck. '
        'A tractor, attached trailer, carried vehicles and identifiable reflections belong to one physical traffic unit. '
        'Two independently moving vehicles visible together remain different units, even if they look alike or pass the same road point later. '
        'Use the simultaneous spatial evidence; do not infer same identity from appearance similarity alone. '
        'Choose unknown when an automatic association could have switched targets or the physical relationship cannot be established. '
        'Do not choose an event to delete or decide its type.\n'
        f'Anchor A: t={a["session_time_s"]:.6f}s, point={a["target_xy"]}.\n'
        f'Anchor B: t={b["session_time_s"]:.6f}s, point={b["target_xy"]}.\n')
    return text + '\n'.join(f'{key}: {value}' for key, value in choices.items())
