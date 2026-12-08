"""Check selected archive evidence against source pixels and correct clocks."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .event_archive_audit import ROOT as PREVIOUS, PACKAGES
from .event_archive_repair import ROOT
from .event_cohort_audit import read, save
from .event_observation_times import observations
from .evidence import SourceStore
from .prepare import digest

RUNS = Path('traffic_analysis/traffic_review_runs')


def main():
    store = SourceStore('traffic_analysis/traffic_review_data')
    report_path = RUNS / 'event_archive_audit_report_v2.json'
    report = read(report_path)
    assert digest(Path(__file__).with_name('event_archive_report.py')) == report['report_code_sha256']
    assert digest(Path(__file__).with_name('event_window_evaluate.py')) == report['window_evaluator_sha256']
    artifacts, decoded = {}, {}

    def check(path, sha=None):
        path = Path(path)
        actual = digest(path)
        if sha is not None:
            assert actual == sha, str(path)
        artifacts[str(path)] = actual

    def source(event, frame):
        key = frame['source_id']
        if key not in decoded:
            pixels, meta = store.frame(event['session'], frame['session_time_s'])
            assert meta['source_id'] == key and meta['clip_id'] == frame['clip_id']
            decoded[key] = pixels
        check(frame['path'], frame['sha256'])
        np.testing.assert_array_equal(decoded[key], cv2.imread(frame['path']))
        return decoded[key]

    event_count = panels_count = crops_count = corrected = 0
    for group in PACKAGES:
        selected = read(ROOT / group / 'selected_evidence.json')
        for clip, packet in selected.items():
            for item in packet['items']:
                event = store.events[item['event_id']]
                expected_observations = observations(event, store.clips[clip]['offset_s'])
                expected_times = [r['session_time_s'] for r in expected_observations
                                  if 0 <= r['session_time_s'] < store.session_durations[event['session']]]
                actual_times = [r['automatic_observation']['session_time_s'] for r in item['trajectory_frames']]
                assert expected_times == actual_times, item['event_id']
                assert all(abs(t - event['session_time_s']) <= .8 for t in actual_times)
                if not event['track_association']['points'] and event['motion_observation']:
                    assert all(r['automatic_observation']['motion_time_coordinate'].startswith('clip_relative') for r in item['trajectory_frames'])
                    corrected += 1
                panels = []
                for frame in item['trajectory_frames']:
                    pixels = source(event, frame).copy()
                    box = frame['automatic_observation'].get('box_pixels')
                    if box:
                        cv2.rectangle(pixels, tuple(round(v) for v in box[:2]), tuple(round(v) for v in box[2:]), (255, 255, 0), 1)
                    cv2.line(pixels, (125, 300), (420, 300), (120, 120, 120), 1)
                    x, y = [round(v) for v in event['target_xy']]
                    cv2.drawMarker(pixels, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)
                    header = np.zeros((28, 640, 3), np.uint8)
                    cv2.putText(header, frame['title'], (3, 19), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(np.concatenate([header, pixels], axis=0))
                    panels_count += 1
                check(item['trajectory_sheet'], item['trajectory_sha256'])
                np.testing.assert_array_equal(np.concatenate(panels, axis=1), cv2.imread(item['trajectory_sheet']))
                anchor = source(event, item['target_source_frame'])
                crop = item['target_crop']
                x1, y1, x2, y2 = crop['source_box_pixels']
                expected = cv2.resize(anchor[y1:y2, x1:x2], ((x2-x1)*3, (y2-y1)*3), interpolation=cv2.INTER_NEAREST)
                np.testing.assert_array_equal(expected, cv2.imread(crop['path']))
                check(crop['path'], crop['sha256'])
                check(item['initial_contact_sheet'], item['initial_contact_sha256'])
                event_count += 1
                crops_count += 1
    assert event_count == crops_count == 203 and corrected == 38
    for path, sha in report['preserved_candidate_sha256'].items():
        check(path, sha)
    for path in list(PREVIOUS.rglob('*.json')) + list(ROOT.rglob('*.json')):
        check(path)
    for group in PACKAGES:
        for clip, value in report['groups'][group]['clips'].items():
            check(PACKAGES[group] / clip / 'astra_associations.json', value['original_association_sha256'])
            check(PREVIOUS / clip / 'astra_event_associations.json', value['first_audit_sha256'])
            check(ROOT / clip / 'astra_event_associations.json', value['repaired_audit_sha256'])
    old = read(RUNS / 'trajectory_pair_holdout_partial_integrity_v8.json')
    check(RUNS / 'trajectory_pair_holdout_partial_report_v8.json', old['report_sha256'])
    for path, sha in old['artifact_sha256'].items():
        assert digest(Path(path)) == sha
    code = Path(__file__).parent
    snapshots = {}
    for name in ('event_archive_audit.py', 'event_archive_repair.py', 'event_archive_report.py', 'event_archive_integrity.py',
                 'event_observation_times.py', 'event_window_evaluate.py', 'test_event_observation_times.py', 'test_event_window_evaluate.py'):
        target = ROOT / 'audit_source' / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((code / name).read_bytes())
        snapshots[name] = digest(target)
    subprocess.run(['git', 'diff', '--check'], check=True, capture_output=True)
    subprocess.run(['git', 'diff', '--exit-code', '--', 'MDOT_CHART', 'traffic_analysis/results', 'traffic_analysis/vehicle_review'],
                   check=True, capture_output=True)
    check(report_path)
    save(RUNS / 'event_archive_integrity_v2.json', {
        'audited_utc': datetime.now(timezone.utc).isoformat(), 'report_sha256': digest(report_path),
        'artifact_sha256': artifacts, 'source_snapshots': snapshots,
        'in_clip_source_events_verified': event_count, 'source_frames_redecoded': len(decoded),
        'trajectory_panels_verified': panels_count, 'unmarked_target_crops_verified': crops_count,
        'repaired_motion_contexts_verified': corrected, 'wrong_time_frames_used_in_final_scoring': 0,
        'old_bad_evidence_and_annotations_preserved': True, 'frozen_live_partial_trial_preserved': True,
        'original_tracked_outputs_unchanged': True, 'new_candidate_http_requests': 0, 'new_gpu_jobs': 0,
        'new_astra_task_submissions': 6, 'original_32_evaluated': False, 'absolute_speed_validated': False,
        'validated_for_automatic_updates': False, 'uploaded': False, 'pushed': False, 'deployed': False})
    print(json.dumps({'events': event_count, 'panels': panels_count, 'source_frames': len(decoded), 'repaired_motion_contexts': corrected}))


if __name__ == '__main__':
    main()
