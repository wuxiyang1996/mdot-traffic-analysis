"""Check matched prompts/pixels, reconstructed timeline panels and released compute."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .evidence import SourceStore
from .anchor_holdout_report import audit_http
from .local_type_compare_v8 import DATA, RUNS, INPUT, BACKENDS, CONDITIONS, verify
from .local_type_compare_report_v8 import REPORT
from .prepare import digest
from .recover_pair_quota import verify as verify_recovery
from .trajectory_pair_holdout_setup import CAPTURE, read, save


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def visible(row):
    frames = {f['id']: f for f in row['evidence']}
    return [frames[key] for key in row['calls'][0]['visible_ids']]


def main():
    plan = verify()
    verify_recovery()
    report = read(REPORT)
    assert report['report_code_sha256'] == digest(Path(__file__).with_name('local_type_compare_report_v8.py'))
    artifacts = dict(report['evidence_sha256'])
    artifacts[report['decisions_csv']] = report['decisions_csv_sha256']
    store = SourceStore(CAPTURE / 'review')
    cases = {c['case_id']: c for c in read(INPUT)['cases']}
    gemma = {r['case_id']: r for r in rows(RUNS / 'trajectory_holdout_gemma_v8/results.jsonl')}
    runs = {b + '_' + c: {r['case_id']: r for r in rows(RUNS / f'local_type_{b}_{c}_v8/results.jsonl')}
            for c in CONDITIONS for b in BACKENDS}
    decoded, panels_checked = {}, 0
    for case_id, case in cases.items():
        event = store.events[case['event_id']]
        for condition in CONDITIONS:
            qwen, jev = [runs[b + '_' + condition][case_id] for b in BACKENDS]
            assert qwen['calls'][0]['prompt_sha256'] == jev['calls'][0]['prompt_sha256']
            assert list(qwen['calls'][0]['options'].items()) == list(jev['calls'][0]['options'].items()) == list(case['options'].items())
            assert [f['sha256'] for f in visible(qwen)] == [f['sha256'] for f in visible(jev)]
            assert len(visible(qwen)) == 4
            if condition == 'short':
                assert qwen['calls'][0]['prompt_sha256'] == gemma[case_id]['calls'][0]['prompt_sha256']
                assert [f['sha256'] for f in visible(qwen)] == [f['sha256'] for f in visible(gemma[case_id])]
                continue
            sample_ids = []
            for frame in visible(qwen):
                panels = []
                assert frame['target_event_id'] == event['event_id'] and frame['comparison_event_id'] is None
                for source in frame['panels']:
                    key = source['source_id']
                    sample_ids.append(key)
                    if key not in decoded:
                        pixels, meta = store.frame(event['session'], source['requested_session_time_s'])
                        assert meta['source_id'] == key
                        assert abs(meta['session_time_s'] - source['session_time_s']) < 1e-8
                        decoded[key] = pixels
                    pixels = decoded[key].copy()
                    xy = tuple(round(v) for v in event['target_xy'])
                    cv2.drawMarker(pixels, xy, (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
                    cv2.rectangle(pixels, (0, 0), (639, 23), (0, 0, 0), -1)
                    caption = f"Panel {source['panel_number']}: session {source['session_time_s']:.3f}s, target offset {source['session_time_s'] - event['session_time_s']:+.3f}s"
                    cv2.putText(pixels, caption, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(pixels)
                    panels_checked += 1
                ok, encoded = cv2.imencode('.jpg', np.concatenate(panels, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 95])
                assert ok and hashlib.sha256(encoded.tobytes()).hexdigest() == frame['sha256']
            assert len(sample_ids) == len(set(sample_ids)) == 12
    for name in runs:
        run = RUNS / f'local_type_{name}_v8'
        for path in (run / 'config.json', run / 'results.jsonl', run / 'http_journal.jsonl',
                     run / 'dashboard_review.json', run / 'astra_task_evaluation.json', run / 'astra_identity_evaluation.json'):
            artifacts[str(path)] = digest(path)
    agreement_report_path = RUNS / 'type_tool_agreement_report_v8.json'
    agreement = read(agreement_report_path)
    rule_path = Path('traffic_analysis/traffic_review_data/type_tool_agreement_v8/rule.json')
    rule = read(rule_path)
    assert digest(rule_path) == agreement['rule_sha256']
    assert digest(Path(__file__).with_name('type_tool_agreement_v8.py')) == rule['source_code_sha256']
    artifacts[str(agreement_report_path)] = digest(agreement_report_path)
    artifacts[str(rule_path)] = digest(rule_path)
    for backend in BACKENDS:
        derived = RUNS / f'local_type_{backend}_agreement_v8'
        original = RUNS / f'local_type_{backend}_short_v8'
        cfg = read(derived / 'config.json')
        for relative, sha in cfg['code_sha256'].items():
            source, target = original / 'source' / relative, derived / 'source' / relative
            assert digest(source) == sha
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert digest(target) == sha
            else:
                target.write_bytes(source.read_bytes())
        source = Path(__file__).with_name('type_tool_agreement_v8.py')
        target = derived / 'source/traffic_review/type_tool_agreement_v8.py'
        target.write_bytes(source.read_bytes())
        resources = audit_http(derived, plan, artifacts)
        assert resources['records'] == 77 and resources['model_operations'] == 154
        assert resources['http_requests'] == agreement['conditions'][backend]['selected_measured_http_requests']
        for row in rows(derived / 'results.jsonl'):
            a = runs[backend + '_short'][row['case_id']]
            b = runs[backend + '_timeline'][row['case_id']]
            expected = a['prediction'] if a['prediction'] == b['prediction'] else 'unknown'
            assert row['prediction'] == expected and row['derived_no_new_inference'] is True
            assert row['calls'] == a['calls'] + b['calls']
            assert row['http_attempts'] == a['http_attempts'] + b['http_attempts']
        for path in derived.glob('*.json*'):
            artifacts[str(path)] = digest(path)
    for path, sha in artifacts.items():
        assert digest(Path(path)) == sha, path
    launch = read(DATA / 'compute_launch.json')
    job = str(launch['server_job_id'])
    active = subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%i %T'], text=True)
    accounting = subprocess.check_output(['sacct', '-j', job, '--format=JobID,State,Elapsed,ExitCode', '--parsable2', '--noheader'], text=True)
    states = {line.split('|')[0]: line.split('|')[1:] for line in accounting.splitlines()}
    assert states[job + '.0'][0] == 'COMPLETED' and states[job + '.0'][2] == '0:0'
    shared_pair_work_continues = bool(active.strip())
    if shared_pair_work_continues:
        pair_launch = read(Path('traffic_analysis/traffic_review_data/local_pair_qwen_v8/compute_launch.json'))
        assert str(pair_launch['server_job_id']) == job
        assert states[pair_launch['client_step']][0] == 'RUNNING'
    else:
        assert states[job][0].startswith('CANCELLED') and states[job][2] == '0:0'
    subprocess.run(['git', 'diff', '--check'], check=True, capture_output=True)
    subprocess.run(['git', 'diff', '--exit-code', '--', 'MDOT_CHART', 'traffic_analysis/results', 'traffic_analysis/vehicle_review'], check=True, capture_output=True)
    snapshots = {}
    for name in ('local_type_compare_v8.py', 'local_type_compare_report_v8.py', 'local_type_compare_integrity_v8.py', 'type_tool_agreement_v8.py'):
        source = Path(__file__).with_name(name)
        target = DATA / 'audit_source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert target.read_bytes() == source.read_bytes()
        else:
            target.write_bytes(source.read_bytes())
        snapshots[name] = digest(target)
    save(RUNS / 'local_type_compare_integrity_v8.json', dict(
        audited_utc=datetime.now(timezone.utc).isoformat(), report_sha256=digest(REPORT),
        source_snapshots=snapshots, matched_cases=77, matched_backend_conditions=4,
        conservative_agreement_rules_verified=2, agreement_rules_additional_requests=0,
        identical_short_inputs_and_prompts_to_gemma=True,
        identical_inputs_and_prompts_between_local_backends=True,
        unique_timeline_frames_redecoded=len(decoded), timeline_panels_reconstructed=panels_checked,
        identical_timeline_images_per_backend=308, artifacts_sha256=artifacts,
        model_operations=308, actual_new_http_requests=report['actual_new_http_requests'],
        new_gemma_http_requests=0, new_astra_task_submissions=0,
        slurm_accounting=accounting, type_client_step_completed=True,
        gpu_released=not shared_pair_work_continues, shared_pair_work_continues=shared_pair_work_continues,
        original_v8_policy_and_results_unchanged=True, original_tracked_outputs_unchanged=True,
        original_32_evaluated=False, absolute_speed_validated=False,
        uploaded=False, pushed=False, deployed=False))
    print(json.dumps({'verified_cases': 77, 'redecoded_frames': len(decoded),
                      'timeline_panels': panels_checked, 'gpu_released': not shared_pair_work_continues,
                      'shared_pair_work_continues': shared_pair_work_continues}))


if __name__ == '__main__':
    main()
