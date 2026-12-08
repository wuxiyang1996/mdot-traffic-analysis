"""Build a NEW 32-case development pilot from the public review, without label leakage."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'traffic_analysis'
OUT = ANALYSIS / 'qwen_pilot'
OFFSETS = [-0.6, 0.0, 0.6, 1.2]
OPTIONS = {
    'vehicle_class': {
        'passenger_car': 'Passenger car, SUV or passenger minivan with an enclosed passenger body.',
        'truck': 'Truck, including pickup, tractor, tractor-trailer, box truck or car carrier.',
        'unknown': 'Insufficient visible body detail to distinguish car from truck, or van use is ambiguous.'},
    'trigger': {
        'independent_vehicle': 'An independently moving vehicle front crosses here; count this vehicle once.',
        'duplicate': 'A later part or light of a vehicle whose front already crossed; do not count again.',
        'false_trigger': 'Road reflection, light or shadow with no physical vehicle at the target.',
        'unknown': 'The sequence does not provide enough evidence to decide.'}}


def rows(name):
    with (ANALYSIS / 'vehicle_review' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def select_evenly(candidates, count):
    if len(candidates) < count:
        raise ValueError(f'Need {count} candidates, have {len(candidates)}')
    return [candidates[round(i * (len(candidates) - 1) / (count - 1))] for i in range(count)]


def main():
    OUT.mkdir(exist_ok=True)
    index = {r['clip_id']: r for r in csv.DictReader((ROOT / 'MDOT_CHART/video_index.csv').open())}
    reviews = rows('review_all_155.csv')
    by_key = {(r['clip_id'], r['original_event_id']): r for r in reviews}
    pools = {('vehicle_class', x): [] for x in OPTIONS['vehicle_class']}
    pools.update({('trigger', x): [] for x in OPTIONS['trigger']})

    def add(row, task, label):
        t = float(row['original_crossing_time_s'])
        # Clip boundaries need temporal stitching; keep this first pilot within one clip.
        if t + OFFSETS[0] < 0 or t + OFFSETS[-1] >= float(index[row['clip_id']]['duration_s']):
            return
        pools[task, label].append(row)

    for r in reviews:
        label = {'Passenger vehicle': 'passenger_car', 'Truck': 'truck'}.get(r['first_review_decision'])
        if label:
            add(r, 'vehicle_class', label)
            add(r, 'trigger', 'independent_vehicle')
    for r in rows('review_vehicle_types_16.csv'):
        if 'unresolved' in r['follow_up_decision'].lower():
            add(by_key[r['clip_id'], r['event_id']], 'vehicle_class', 'unknown')
    for r in rows('review_triggers_55.csv'):
        label = {'Duplicate record of the same vehicle': 'duplicate', 'False trigger': 'false_trigger'}.get(r['follow_up_decision'])
        if label:
            add(by_key[r['clip_id'], r['event_id']], 'trigger', label)
    counts = {('vehicle_class', 'passenger_car'): 6, ('vehicle_class', 'truck'): 6,
              ('vehicle_class', 'unknown'): 4, ('trigger', 'independent_vehicle'): 6,
              ('trigger', 'duplicate'): 8, ('trigger', 'false_trigger'): 2}
    cases = []
    verified = {}
    for (task, label), count in counts.items():
        for r in select_evenly(pools[task, label], count):
            case_id = f'{task}_{r["clip_id"]}_{r["original_event_id"]}'
            video = ROOT / 'MDOT_CHART' / r['video_path_from_MDOT_CHART']
            if str(video) not in verified:
                digest = hashlib.sha256(video.read_bytes()).hexdigest()
                if digest != index[r['clip_id']]['sha256']:
                    raise ValueError(f'Video checksum mismatch: {video}')
                verified[str(video)] = digest
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise ValueError(f'Cannot open {video}')
            fps = cap.get(cv2.CAP_PROP_FPS)
            target = float(r['original_crossing_time_s'])
            x = round(float(r['original_gate_x_px']))
            paths, times, hashes = [], [], []
            folder = OUT / 'frames' / case_id
            folder.mkdir(parents=True, exist_ok=True)
            for i, offset in enumerate(OFFSETS):
                frame_index = round((target + offset) * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode {case_id} frame {frame_index}')
                actual = frame_index / fps
                cv2.drawMarker(frame, (x, 300), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
                cv2.putText(frame, f't={actual:.3f}s, target={target:.3f}s', (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
                path = folder / f'{i}.jpg'
                if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise IOError(f'Cannot write {path}')
                paths.append(str(path.relative_to(ROOT)))
                times.append(actual)
                hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            cap.release()
            prompt = (
                'Inspect four chronological frames from a fixed nighttime freeway camera. '
                'Vehicles on the near carriageway move down and right. '
                f'The target event is at t={target:.3f}s, original image position ({x},300), lane {r["original_lane"]}. '
                'The yellow cross marks the same fixed road/image position in every frame, not a tracked object. '
                'Follow the vehicle or visual feature at that location at the target time through all frames. '
                'For trucks and car carriers, cab, trailer, roof lights, and carried vehicles belong to one traffic unit. '
                f'Frame times: {", ".join(f"{t:.3f}s" for t in times)}.\n'
                + ('Classify the target vehicle body.\n' if task == 'vehicle_class' else
                   'Determine whether this target trigger represents a new vehicle front crossing or a later/false trigger.\n')
                + '\n'.join(f'{k}: {v}' for k, v in OPTIONS[task].items()))
            cases.append({'case_id': case_id, 'task': task, 'clip_id': r['clip_id'],
                          'event_id': r['original_event_id'], 'target_time_s': target,
                          'video': str(video.relative_to(ROOT)), 'video_sha256': verified[str(video)],
                          'images': paths, 'image_sha256': hashes, 'frame_times_s': times,
                          'prompt': prompt, 'options': OPTIONS[task], 'reference_label': label})
    (OUT / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    print(json.dumps({'cases': len(cases), 'verified_videos': len(verified),
                      'groups': dict(Counter(f'{x["task"]}/{x["reference_label"]}' for x in cases))}, indent=2))


if __name__ == '__main__':
    main()
