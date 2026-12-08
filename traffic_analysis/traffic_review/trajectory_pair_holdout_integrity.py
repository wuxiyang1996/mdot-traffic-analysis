"""Seal prospective reference, source evidence and released compute resources."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_point_review import render
from .evidence import SourceStore
from .prepare import digest
from .trajectory_pair_holdout_setup import POLICY, PACKAGE, CAPTURE, CLIP, verify_policy, read, save
from .trajectory_pair_holdout_review import POINTS, POINT_RUN, PAIRS, PAIR_RUN, RUNS, rows, verify_wrapper


def main():
    verify_wrapper()
    verify_policy()
    report_path = RUNS / 'trajectory_pair_holdout_report_v8.json'
    report = read(report_path)
    code = Path(__file__).parent
    assert report['report_code_sha256'] == digest(code / 'trajectory_pair_holdout_report.py')
    capture = read(CAPTURE / 'capture.json')
    assert capture['status'] == 'captured_unviewed'
    for prior in CAPTURE.parent.glob('live_holdout_v*/capture.json'):
        if prior.parent != CAPTURE:
            assert not {s['sha256'] for s in read(prior)['segments']} & {s['sha256'] for s in capture['segments']}
    artifacts, decoded = {}, {}
    store = SourceStore(CAPTURE / 'review')
    session = next(iter(store.events.values()))['session']

    def check(path, sha=None):
        path = Path(path)
        actual = digest(path)
        if sha is not None:
            assert actual == sha, str(path)
        artifacts[str(path)] = actual

    def source(frame):
        key = frame['source_id']
        if key not in decoded:
            pixels, meta = store.frame(session, frame['session_time_s'])
            assert meta['source_id'] == key
            decoded[key] = pixels
        check(frame['path'], frame['sha256'])
        np.testing.assert_array_equal(decoded[key], cv2.imread(frame['path']))
        return decoded[key]

    point_cases = {c['case_id']: c for c in read(POINTS / 'inputs.json')['cases']}
    point_images = 0
    for row in rows(POINT_RUN / 'results.jsonl'):
        case = point_cases[row['case_id']]
        pixels = source(case['source_frame'])
        for i, frame in enumerate(row['evidence']):
            expected = render(pixels, case['target_xy'], frame['source_box_pixels'],
                              'SAME FRAME CROP' if i else 'FULL ANCHOR')
            check(frame['path'], frame['sha256'])
            np.testing.assert_array_equal(expected, cv2.imread(frame['path']))
            point_images += 1
    full_panels = packed_images = trajectory_panels = 0
    for case in read(PAIRS / 'inputs.json')['cases']:
        for image in case['anchors']:
            panels = []
            for frame in image['source_panels']:
                pixels = source(frame['source_frame'])
                expected = render(pixels, frame['target_xy'], frame['source_box_pixels'], frame['title'])
                check(frame['path'], frame['sha256'])
                np.testing.assert_array_equal(expected, cv2.imread(frame['path']))
                panels.append(expected)
                full_panels += 1
            check(image['path'], image['sha256'])
            np.testing.assert_array_equal(np.concatenate(panels, axis=0), cv2.imread(image['path']))
            packed_images += 1
        for strip in case['trajectory_strips']:
            panels = []
            for frame in strip['source_frames']:
                pixels = source(frame)
                left, top, right, bottom = frame['source_box_pixels']
                crop = pixels[top:bottom, left:right].copy()
                box = frame['automatic_observation'].get('box_pixels')
                if box:
                    cv2.rectangle(crop, (round(box[0] - left), round(box[1] - top)),
                                  (round(box[2] - left), round(box[3] - top)), (255, 255, 0), 1)
                header = np.zeros((24, 160, 3), np.uint8)
                cv2.putText(header, frame['title'], (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(np.concatenate([header, crop], axis=0))
                trajectory_panels += 1
            check(strip['path'], strip['sha256'])
            np.testing.assert_array_equal(np.concatenate(panels, axis=1), cv2.imread(strip['path']))
    association_panels = 0
    for item in read(PACKAGE / 'event_associations/inputs.json')['items']:
        panels = []
        for frame in item['trajectory_frames']:
            pixels = source(frame).copy()
            box = frame['automatic_observation'].get('box_pixels')
            if box:
                cv2.rectangle(pixels, tuple(round(v) for v in box[:2]), tuple(round(v) for v in box[2:]), (255, 255, 0), 1)
            cv2.line(pixels, (125, 300), (420, 300), (120, 120, 120), 1)
            x, y = [round(v) for v in item['target_xy']]
            cv2.drawMarker(pixels, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)
            header = np.zeros((28, 640, 3), np.uint8)
            text = f'{item["event_id"]} {frame["session_time_s"]:.3f}s; AUTO box; FIXED event point'
            cv2.putText(header, text, (3, 19), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(np.concatenate([header, pixels], axis=0))
            association_panels += 1
        check(item['trajectory_sheet'], item['trajectory_sha256'])
        np.testing.assert_array_equal(np.concatenate(panels, axis=1), cv2.imread(item['trajectory_sheet']))
        check(item['initial_contact_sheet'], item['initial_contact_sha256'])
    for path, sha in report['evidence_hashes'].items():
        check(path, sha)
    for folder in (PACKAGE, RUNS / 'trajectory_holdout_candidate_v8', RUNS / 'trajectory_holdout_qwen_combined_v8'):
        for path in folder.rglob('*.json'):
            check(path)
        for path in folder.rglob('*.jsonl'):
            check(path)
    for name in ('trajectory_holdout_gemma_v8', 'trajectory_holdout_pairs_v8', 'trajectory_holdout_pairs_v8_retry_v1',
                 'trajectory_holdout_pairs_v8_recovered', 'trajectory_holdout_point_v8',
                 'trajectory_holdout_qwen_v8', 'trajectory_holdout_extra_pairs_v8'):
        for filename in ('config.json', 'results.jsonl', 'http_journal.jsonl'):
            check(RUNS / name / filename)
    check(report_path)
    old = read(RUNS / 'trajectory_pair_integrity_v2.json')
    check(RUNS / 'trajectory_pair_report_v2.json', old['report_sha256'])
    for path, sha in old['artifact_sha256'].items():
        assert digest(Path(path)) == sha
    snapshots = {}
    for name in ('trajectory_pair_holdout_report.py', 'trajectory_pair_holdout_integrity.py', 'trajectory_pair_reference.py'):
        target = RUNS / 'trajectory_pair_holdout_audit_source_v8' / name
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            assert target.read_bytes() == (code / name).read_bytes()
        else:
            target.write_bytes((code / name).read_bytes())
        snapshots[name] = digest(target)
    subprocess.run(['git', 'diff', '--check'], check=True, capture_output=True)
    subprocess.run(['git', 'diff', '--exit-code', '--', 'MDOT_CHART', 'traffic_analysis/results', 'traffic_analysis/vehicle_review'],
                   check=True, capture_output=True)
    recovery_compute = read(PACKAGE / 'recovery_compute_receipt.json')
    jobs = ['8762783', '8762787'] + recovery_compute['server_jobs']
    assert not subprocess.check_output(['squeue', '-h', '-j', ','.join(jobs)], text=True).strip()
    accounting = subprocess.check_output(['sacct', '-j', ','.join(jobs), '--format=JobID,State,Elapsed,ExitCode',
                                          '--parsable2', '--noheader'], text=True)
    states = {line.split('|')[0]: line.split('|')[1:] for line in accounting.splitlines()}
    assert states[jobs[0]][0] == 'COMPLETED' and states[jobs[0]][2] == '0:0'
    assert states[jobs[1]][0].startswith('CANCELLED') and states[jobs[1]][2] == '0:0'
    assert states[jobs[1] + '.0'][0].startswith('CANCELLED')
    initial_release = read(PACKAGE / 'compute_release_after_quota.json')
    assert initial_release['unfinished_point_attempts'] == 0
    assert initial_release['point_results_sha256'] == digest(POINT_RUN / 'results.jsonl')
    for job in recovery_compute['server_jobs']:
        assert states[job][0].startswith(('COMPLETED', 'CANCELLED')) and states[job][2] == '0:0'
    for step in recovery_compute['client_steps']:
        assert step.split('.')[0] in recovery_compute['server_jobs']
        assert states[step][0] == 'COMPLETED' and states[step][2] == '0:0'
    if not recovery_compute['server_jobs']:
        assert report['resources']['qwen_guard']['http_requests'] == 0
    result = {'audited_utc': datetime.now(timezone.utc).isoformat(), 'report_sha256': digest(report_path),
        'artifact_sha256': artifacts, 'source_snapshots': snapshots, 'source_frames_redecoded': len(decoded),
        'point_images_verified': point_images, 'pair_full_panels_verified': full_panels,
        'pair_packed_images_verified': packed_images, 'pair_trajectory_panels_verified': trajectory_panels,
        'reference_trajectory_panels_verified': association_panels, 'prior_segment_overlap': False,
        'old_development_artifacts_preserved': True, 'original_tracked_outputs_unchanged': True,
        'actual_new_http_requests': report['actual_new_http_requests'], 'slurm_accounting': accounting,
        'gpu_jobs_released': True, 'new_astra_task_submissions': 6,
        'astra_internal_token_usage_exposed': False, 'original_32_evaluated': False,
        'absolute_speed_validated': False, 'validated_for_automatic_updates': False,
        'uploaded': False, 'pushed': False, 'deployed': False}
    save(RUNS / 'trajectory_pair_holdout_integrity_v8.json', result)
    print(json.dumps({k: result[k] for k in ('source_frames_redecoded', 'actual_new_http_requests', 'gpu_jobs_released')}))


if __name__ == '__main__':
    main()
