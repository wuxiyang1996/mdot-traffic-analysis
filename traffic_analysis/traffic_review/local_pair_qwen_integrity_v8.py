"""Reconstruct local pair evidence and preserve the original unfinished Gemma trial."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .evidence import SourceStore
from .local_pair_qwen_v8 import DATA, PAIR_RUN, TYPE_RUN, LEDGER, COMBINED, REPORT, verify
from .prepare import digest
from .trajectory_pair_holdout_setup import CAPTURE, read, save
from .trajectory_pair_holdout_review import RUNS, rows


def visible(row, call):
    frames = {f['id']: f for f in row['evidence']}
    return [frames[k] for k in call['visible_ids']]


def main():
    verify()
    report = read(REPORT)
    compatibility = read(DATA / 'reporting_compatibility.json')
    assert digest(Path(__file__).with_name('local_pair_qwen_report_v8.py')) == compatibility['wrapper_sha256']
    assert digest(DATA / 'reporting_source.py') == compatibility['wrapper_sha256']
    raw = rows(PAIR_RUN / 'results.jsonl')
    store = SourceStore(CAPTURE / 'review')
    decoded, artifacts = {}, dict(report['evidence_sha256'])
    panels_checked = anchors_checked = shared_calls = 0
    old = {r['pair_id']: r for r in rows(RUNS / 'trajectory_holdout_pairs_v8/results.jsonl') if not r.get('error')}

    def frame_pixels(frame, session):
        key = frame['source_id']
        if key not in decoded:
            pixels, meta = store.frame(session, frame['requested_session_time_s'])
            assert meta['source_id'] == key
            decoded[key] = pixels
        return decoded[key].copy()

    for row in raw:
        a, b = store.events[row['event_a']], store.events[row['event_b']]
        if row['pair_id'] in old:
            for current, prior in zip(row['calls'], old[row['pair_id']]['calls']):
                assert current['stage'] == prior['stage']
                assert current['prompt_sha256'] == prior['prompt_sha256']
                assert [f['sha256'] for f in visible(row, current)] == [f['sha256'] for f in visible(old[row['pair_id']], prior)]
                shared_calls += 1
        for item in row['evidence']:
            if item['operation'] == 'source_timeline_three_panels':
                assert item['target_event_id'] == a['event_id'] and item['comparison_event_id'] == b['event_id']
                panels = []
                for source in item['panels']:
                    pixels = frame_pixels(source, a['session'])
                    cv2.drawMarker(pixels, tuple(round(v) for v in a['target_xy']), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
                    cv2.drawMarker(pixels, tuple(round(v) for v in b['target_xy']), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 1)
                    cv2.rectangle(pixels, (0, 0), (639, 23), (0, 0, 0), -1)
                    caption = f"Panel {source['panel_number']}: session {source['session_time_s']:.3f}s, target offset {source['session_time_s'] - a['session_time_s']:+.3f}s"
                    cv2.putText(pixels, caption, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(pixels)
                    panels_checked += 1
                expected = np.concatenate(panels, axis=0)
            elif item['operation'] == 'event_bound_pair_frame':
                event = a if item['bound_event_name'] == 'A' else b
                assert item['bound_event_id'] == event['event_id'] and item['marked_original_xy'] == event['target_xy']
                expected = frame_pixels(item, event['session'])
                color = (0, 255, 255) if item['bound_event_name'] == 'A' else (255, 255, 0)
                cv2.drawMarker(expected, tuple(round(v) for v in event['target_xy']), color, cv2.MARKER_CROSS, 16, 1)
                cv2.rectangle(expected, (0, 0), (639, 27), (0, 0, 0), -1)
                caption = f"EVENT {item['bound_event_name']} {item['bound_event_role']}  frame {item['session_time_s']:.3f}s  event {event['session_time_s']:.3f}s"
                cv2.putText(expected, caption, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .50, color, 1, cv2.LINE_AA)
                anchors_checked += 1
            else:
                raise ValueError('Unexpected pair evidence operation')
            ok, encoded = cv2.imencode('.jpg', expected, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok and hashlib.sha256(encoded.tobytes()).hexdigest() == item['sha256']
    assert panels_checked == 162 * 12
    for directory in (PAIR_RUN, LEDGER, COMBINED):
        for path in directory.glob('*.json*'):
            artifacts[str(path)] = digest(path)
    hybrid_report_path = RUNS / 'local_jev_qwen_report_v8.json'
    hybrid = read(hybrid_report_path)
    hybrid_plan_path = Path('traffic_analysis/traffic_review_data/local_jev_qwen_overlay_v8/plan.json')
    hybrid_plan = read(hybrid_plan_path)
    assert digest(hybrid_plan_path) == hybrid['plan_sha256']
    assert digest(Path(__file__).with_name('local_jev_qwen_overlay_v8.py')) == hybrid_plan['code_sha256'] == hybrid['code_sha256']
    assert digest(REPORT) == hybrid['qwen_pair_report_sha256']
    assert hybrid['actual_new_http_requests'] == 0 and hybrid['counts_lanes_times_speeds_and_pair_graph_unchanged']
    for run, sha in hybrid['source_runs'].items():
        assert digest(Path(run) / 'results.jsonl') == sha
    hybrid_output = RUNS / 'local_jev_qwen_combined_v8'
    assert digest(hybrid_output / 'dashboard_review.json') == hybrid['dashboard_sha256']
    assert digest(hybrid_output / 'results.jsonl') == hybrid['results_sha256']
    typed = {r['case_id']: r for r in rows(RUNS / 'local_type_jev_short_v8/results.jsonl')}
    derived = {r['case_id']: r for r in rows(LEDGER / 'results.jsonl')}
    combined = rows(hybrid_output / 'results.jsonl')
    assert {r['case_id'] for r in combined} == set(typed) | set(derived)
    assert all(r == (typed | derived)[r['case_id']] for r in combined)
    for path in [hybrid_report_path, hybrid_plan_path, *hybrid_output.glob('*.json*')]:
        artifacts[str(path)] = digest(path)
    for path, sha in artifacts.items():
        assert digest(Path(path)) == sha, path
    receipt = read(DATA / 'compute_launch.json')
    job = str(receipt['server_job_id'])
    assert not subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%i %T'], text=True).strip()
    accounting = subprocess.check_output(['sacct', '-j', job, '--format=JobID,State,Elapsed,ExitCode', '--parsable2', '--noheader'], text=True)
    states = {line.split('|')[0]: line.split('|')[1:] for line in accounting.splitlines()}
    assert states[receipt['client_step']][0] == 'COMPLETED' and states[receipt['client_step']][2] == '0:0'
    assert states[job][0].startswith('CANCELLED') and states[job][2] == '0:0'
    subprocess.run(['git', 'diff', '--check'], check=True, capture_output=True)
    snapshots = {}
    for name in ('local_pair_qwen_v8.py', 'local_pair_qwen_report_v8.py', 'local_pair_qwen_integrity_v8.py', 'local_jev_qwen_overlay_v8.py'):
        source = Path(__file__).with_name(name)
        target = DATA / 'audit_source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        snapshots[name] = digest(target)
    save(RUNS / 'local_pair_qwen_integrity_v8.json', dict(
        audited_utc=datetime.now(timezone.utc).isoformat(), report_sha256=digest(REPORT),
        source_snapshots=snapshots, reporting_compatibility_sha256=digest(DATA / 'reporting_compatibility.json'),
        pair_cases_verified=162, unique_source_frames_redecoded=len(decoded),
        source_timeline_panels_verified=panels_checked, event_bound_verification_frames=anchors_checked,
        matched_gemma_successful_pairs=len(old), matched_model_calls_with_identical_prompt_and_pixels=shared_calls,
        hybrid_jev_types_and_unchanged_qwen_graph_verified=True, hybrid_additional_requests=0,
        artifacts_sha256=artifacts, new_qwen_http_requests=report['resources']['http_requests'],
        new_gemma_http_requests=0, new_astra_task_submissions=0,
        original_v8_policy_and_results_unchanged=True, shared_gpu_job_released=True,
        slurm_accounting=accounting, independent_prospective_acceptance=False,
        original_32_evaluated=False, absolute_speed_validated=False, uploaded=False, pushed=False, deployed=False))
    print(json.dumps({'pairs': 162, 'source_frames': len(decoded), 'timeline_panels': panels_checked,
                      'verification_anchors': anchors_checked, 'gpu_released': True}))


if __name__ == '__main__':
    main()
