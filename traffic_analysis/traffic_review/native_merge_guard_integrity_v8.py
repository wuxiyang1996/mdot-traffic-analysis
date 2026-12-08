"""Reconstruct every guard image and replay the veto graph from immutable answers."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_point_review import render
from .event_observation_times import observations
from .evidence import SourceStore
from .native_merge_guard_v8 import DATA, REPORT, BACKENDS, TYPES, PAIR_RUN, LEDGER, RUNS, CAPTURE, verify, veto
from .prepare import digest
from .trajectory_pair_holdout_setup import read, save
from .trajectory_pair_holdout_review import rows


def main():
    plan = verify()
    report = read(REPORT)
    assert report['plan_sha256'] == digest(DATA / 'plan.json')
    compatibility = read(DATA / 'reporting_compatibility_v2.json')
    assert report['compatibility_sha256'] == digest(DATA / 'reporting_compatibility_v2.json')
    assert report['code_sha256'] == compatibility['reporting_code_sha256'] == digest(Path(__file__).with_name('native_merge_guard_report_v2.py'))
    for name, sha in compatibility['preserved_partial_artifacts_sha256'].items():
        assert digest(Path(name)) == sha
    assert report['actual_new_http_requests'] == plan['planned_new_http_operations'] == 36
    manifest = read(DATA / 'prepared/inputs.json')
    store = SourceStore(CAPTURE / 'review')
    artifacts, decoded = {}, {}
    full_panels = packed_anchors = trajectory_panels = strips = 0

    def check(path, sha=None):
        path = Path(path)
        value = digest(path)
        if sha:
            assert value == sha, str(path)
        artifacts[str(path)] = value

    def source(frame, event):
        key = frame['source_id']
        if key not in decoded:
            pixels, meta = store.frame(event['session'], frame['requested_session_time_s'])
            assert meta['source_id'] == key
            decoded[key] = pixels
        np.testing.assert_array_equal(cv2.imread(frame['path']), decoded[key])
        check(frame['path'], frame['sha256'])
        return decoded[key]

    for case in manifest['cases']:
        for group in case['anchors']:
            event = store.events[group['bound_event_id']]
            expected = []
            for panel in group['source_panels']:
                pixels = source(panel['source_frame'], event)
                assert panel['target_xy'] == event['target_xy']
                target = max(0., event['session_time_s'] - .3) if panel['bound_event_role'] == 'CONTEXT' else event['session_time_s']
                assert panel['source_frame']['requested_session_time_s'] == target
                rendered = render(pixels, panel['target_xy'], panel['source_box_pixels'], panel['title'])
                np.testing.assert_array_equal(cv2.imread(panel['path']), rendered)
                check(panel['path'], panel['sha256'])
                expected.append(rendered)
                full_panels += 1
            np.testing.assert_array_equal(cv2.imread(group['path']), np.concatenate(expected, axis=0))
            check(group['path'], group['sha256'])
            packed_anchors += 1
        for strip in case['trajectory_strips']:
            event = store.events[strip['bound_event_id']]
            offset = store.clips[event['clip_id']]['offset_s']
            selected = [o for o in observations(event, offset) if 0 <= o['session_time_s'] < store.session_durations[event['session']]]
            assert [f['automatic_observation'] for f in strip['source_frames']] == selected
            expected = []
            for frame in strip['source_frames']:
                assert frame['requested_session_time_s'] == frame['automatic_observation']['session_time_s']
                pixels = source(frame, event)
                box = frame['automatic_observation'].get('box_pixels')
                center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] if box else event['target_xy']
                left = min(480, max(0, round(center[0]) - 80))
                top = min(320, max(0, round(center[1]) - 80))
                assert frame['source_box_pixels'] == [left, top, left + 160, top + 160]
                crop = pixels[top:top + 160, left:left + 160].copy()
                if box:
                    cv2.rectangle(crop, (round(box[0] - left), round(box[1] - top)),
                                  (round(box[2] - left), round(box[3] - top)), (255, 255, 0), 1)
                header = np.zeros((24, 160, 3), np.uint8)
                cv2.putText(header, frame['title'], (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
                expected.append(np.concatenate([header, crop], axis=0))
                trajectory_panels += 1
            np.testing.assert_array_equal(cv2.imread(strip['path']), np.concatenate(expected, axis=1))
            check(strip['path'], strip['sha256'])
            strips += 1
    assert full_panels == 72 and packed_anchors == strips == 36
    original = rows(PAIR_RUN / 'results.jsonl')
    parent = read(LEDGER / 'identity_graph.json')
    aliases = {m['id'] for m in read(DATA / 'server_models.json')['data']}
    assert {'autotrust/JEV-27B-VL', 'jev-decision'} <= aliases
    raw = {}
    for backend in BACKENDS:
        run = RUNS / f'native_merge_guard_{backend}_v8'
        raw[backend] = rows(run / 'results.jsonl')
        cfg = read(run / 'config.json')
        assert cfg['manifest_sha256'] == digest(DATA / 'prepared/inputs.json')
        assert cfg['requested_case_ids'] == [r['case_id'] for r in manifest['cases']]
        for name, sha in cfg['code_sha256'].items():
            assert digest(Path('traffic_analysis') / name) == digest(run / 'source' / name) == sha
        starts = [r for r in rows(run / 'http_journal.jsonl') if r['event'] == 'started']
        finishes = [r for r in rows(run / 'http_journal.jsonl') if r['event'] == 'finished']
        ids = [a['attempt_id'] for r in raw[backend] for a in r['http_attempts']]
        assert len(starts) == len(finishes) == len(ids) == len(set(ids)) == 18
        assert {r['attempt_id'] for r in starts} == {r['attempt_id'] for r in finishes} == set(ids)
        assert all(r['started_utc'] > plan['frozen_utc'] for r in starts)
        expected_model = 'jev-decision' if backend == 'jev' else 'autotrust/JEV-27B-VL'
        assert all(r['calls'][0]['response']['model'] == expected_model for r in raw[backend])
        root = RUNS / f'native_merge_guard_{backend}_scenario_v8_reporting_v2'
        expected_rows, graph = veto(store.events, parent, original, raw[backend])
        assert rows(root / 'pairs/results.jsonl') == expected_rows
        assert read(root / 'accounting/identity_graph.json') == graph
        assert rows(root / 'combined/results.jsonl') == rows(TYPES / 'results.jsonl') + rows(root / 'accounting/results.jsonl')
        check(root / 'combined/dashboard_review.json', report['conditions'][backend]['dashboard_sha256'])
        for directory in (run, root / 'pairs', root / 'accounting', root / 'combined'):
            for path in directory.glob('*.json*'):
                check(path)
    for a, b, case in zip(raw['qwen'], raw['jev'], manifest['cases']):
        assert a['pair_id'] == b['pair_id'] == case['pair_id']
        assert a['calls'][0]['prompt_sha256'] == b['calls'][0]['prompt_sha256']
        assert a['calls'][0]['options'] == b['calls'][0]['options']
        assert [e['sha256'] for e in a['evidence']] == [e['sha256'] for e in b['evidence']] == [e['sha256'] for e in case['anchors'] + case['trajectory_strips']]
    launch = read(DATA / 'compute_launch.json')
    job = str(launch['server_job_id'])
    active = subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%i %T'], text=True).strip()
    assert not active, active
    accounting = subprocess.check_output(['sacct', '-j', job, '--format=JobID,State,Elapsed,ExitCode', '--parsable2', '--noheader'], text=True)
    states = {s.split('|')[0]: s.split('|')[1:] for s in accounting.splitlines()}
    assert states[job][0].startswith('CANCELLED') and states[job][2] == '0:0'
    assert states[launch['client_step']][0] == 'COMPLETED' and states[launch['client_step']][2] == '0:0'
    snapshots = {}
    for name in ('native_merge_guard_v8.py', 'native_merge_guard_report_v2.py', 'native_merge_guard_integrity_v8.py'):
        path = Path(__file__).with_name(name)
        target = DATA / 'audit_source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        target.write_bytes(path.read_bytes())
        snapshots[name] = digest(target)
    for path in (REPORT, DATA / 'plan.json', DATA / 'pairs.json', DATA / 'prepared/inputs.json', DATA / 'compute_launch.json', DATA / 'server_models.json', DATA / 'reporting_compatibility_v2.json'):
        check(path)
    result = dict(audited_utc=datetime.now(timezone.utc).isoformat(), report_sha256=digest(REPORT),
        artifact_sha256=artifacts, source_snapshots=snapshots,
        unique_source_frames_redecoded=len(decoded), full_anchor_panels_verified=full_panels,
        packed_anchor_images_verified=packed_anchors, native_trajectory_panels_verified=trajectory_panels,
        native_trajectory_strips_verified=strips, matched_backend_inputs=18,
        guarded_graph_replays_verified=2, actual_new_http_requests=36, original_sources_unchanged=True,
        response_model_aliases_verified=True,
        reporting_metadata_failure_preserved=True, inference_repeated_for_reporting_fix=False,
        gpu_job_released=True, slurm_accounting=accounting, new_gemma_http_requests=0, new_astra_tasks=0,
        independent_prospective_acceptance=False, original_32_evaluated=False, absolute_speed_validated=False,
        validated_for_automatic_updates=False, uploaded=False, pushed=False, deployed=False)
    save(RUNS / 'native_merge_guard_integrity_v8.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('artifact_sha256', 'source_snapshots', 'slurm_accounting')}, indent=2))


if __name__ == '__main__':
    main()
