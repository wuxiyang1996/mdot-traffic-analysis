"""Verify simultaneous source pixels, abstention routing, actual calls and graphs."""
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_holdout_report import audit_http
from .synchronized_merge_guard_v8 import DATA, REPORT, BACKENDS, TYPES, PAIR_RUN, LEDGER, RUNS, CAPTURE, verify, complete_reviews, veto, read, save, rows, digest
from .synchronized_pair_evidence import support, render
from .evidence import SourceStore


def main():
    plan, manifest, report = verify(), read(DATA / 'inputs.json'), read(REPORT)
    assert report['plan_sha256'] == digest(DATA / 'plan.json')
    assert report['code_sha256'] == digest(Path(__file__).with_name('synchronized_merge_guard_report_v8.py'))
    store = SourceStore(CAPTURE / 'review')
    artifacts, decoded = {}, {}
    anchor_images = simultaneous_images = 0

    def check(path, sha=None):
        path = Path(path)
        value = digest(path)
        if sha is not None:
            assert value == sha, str(path)
        artifacts[str(path)] = value

    def source(frame, session):
        key = frame['source_id']
        if key not in decoded:
            pixels, meta = store.frame(session, frame['requested_session_time_s'])
            assert meta['source_id'] == key
            decoded[key] = pixels
        np.testing.assert_array_equal(cv2.imread(frame['path']), decoded[key])
        check(frame['path'], frame['sha256'])
        return decoded[key]

    for case in manifest['cases'] + manifest['unsupported_pairs']:
        assert support(store, case) == case['support']
        if not case['support']['supported']:
            continue
        events = [store.events[case[key]] for key in ('event_a', 'event_b')]
        assert case['events'] == [{key: event[key] for key in ('event_id', 'session', 'session_time_s', 'target_xy')} for event in events]
        for i, shown in enumerate(case['evidence']):
            raw = shown['source_frame']
            pixels = source(raw, events[0]['session'])
            if i < 2:
                event = events[i]
                assert raw['requested_session_time_s'] == event['session_time_s']
                assert shown['bound_event_id'] == event['event_id'] and shown['target_xy'] == event['target_xy']
                assert shown['track_id'] == case['support']['track_ids'][i]
                box, geometry = store.track_box(shown['track_id'], raw['session_time_s'])
                assert shown['boxes'][0]['box_pixels'] == box and shown['boxes'][0]['geometry_source'] == geometry
                assert shown['source_box_pixels'] == [0, 0, 640, 480]
                anchor = event['target_xy']
                anchor_images += 1
            else:
                selected = case['support']['selected'][i - 2]
                assert raw['requested_session_time_s'] == selected['session_time_s']
                assert shown['track_ids'] == case['support']['track_ids']
                for j, key in enumerate(shown['track_ids']):
                    box, geometry = store.track_box(key, raw['session_time_s'])
                    assert shown['boxes'][j]['box_pixels'] == box and shown['boxes'][j]['geometry_source'] == geometry
                boxes = shown['boxes']
                region = [max(0, math.floor(min(b['box_pixels'][0] for b in boxes)) - 32),
                    max(0, math.floor(min(b['box_pixels'][1] for b in boxes)) - 32),
                    min(640, math.ceil(max(b['box_pixels'][2] for b in boxes)) + 32),
                    min(480, math.ceil(max(b['box_pixels'][3] for b in boxes)) + 32)]
                assert region == shown['source_box_pixels']
                assert shown['bound_event_ids'] == [e['event_id'] for e in events]
                anchor = None
                simultaneous_images += 1
            expected = render(pixels, [(b['label'], b['box_pixels'], b['color']) for b in shown['boxes']],
                shown['source_box_pixels'], shown['title'], anchor)
            np.testing.assert_array_equal(cv2.imread(shown['path']), expected)
            assert shown['resize_applied'] is False
            check(shown['path'], shown['sha256'])
    assert anchor_images == simultaneous_images == 2 * plan['routed_pairs']
    parent = read(LEDGER / 'identity_graph.json')
    original = rows(PAIR_RUN / 'results.jsonl')
    control_rule = read(DATA / 'coverage_control_plan.json')
    control_report_path = RUNS / 'synchronized_guard_coverage_report_v8.json'
    control_report = read(control_report_path)
    assert control_report['rule_sha256'] == digest(DATA / 'coverage_control_plan.json')
    assert digest(Path(__file__).with_name('synchronized_guard_coverage_v8.py')) == digest(DATA / 'coverage_control_source.py') == control_rule['code_sha256']
    assert control_report['new_http_requests'] == control_report['new_model_operations'] == 0
    control_root = RUNS / 'synchronized_guard_coverage_only_v8'
    control_rows = rows(control_root / 'pairs/results.jsonl')
    for old, controlled in zip(original, control_rows):
        assert old['pair_id'] == controlled['pair_id']
        for key in ('calls', 'evidence', 'model_calls', 'http_requests', 'http_attempts', 'latency_s'):
            assert old[key] == controlled[key]
    assert len(original) == len(control_rows)
    check(control_root / 'pairs/results.jsonl', control_report['output_pair_results_sha256'])
    check(control_report['dashboard'], control_report['dashboard_sha256'])
    for directory in (control_root, control_root / 'pairs', control_root / 'accounting'):
        for path in directory.glob('*.json*'):
            check(path)
    calls = {}
    for backend in BACKENDS:
        run = RUNS / f'synchronized_merge_guard_{backend}_v8'
        resources = audit_http(run, plan, artifacts)
        assert resources == report['conditions'][backend]['resources']
        raw = rows(run / 'results.jsonl')
        calls[backend] = {r['pair_id']: r for r in raw}
        expected_model = 'jev-decision' if backend == 'jev' else 'autotrust/JEV-27B-VL'
        assert all(r['calls'][0]['response']['model'] == expected_model for r in raw)
        assert all(r['completed_utc'] > control_rule['frozen_utc'] for r in raw)
        complete = complete_reviews(raw)
        skipped = [r for r in complete if r.get('decision_origin') == 'no_shared_source_support']
        assert len(skipped) == plan['unsupported_pairs']
        assert all(r['prediction'] == 'unknown' and r['http_requests'] == r['model_calls'] == 0 for r in skipped)
        merged, graph = veto(store.events, parent, original, complete)
        root = RUNS / f'synchronized_merge_guard_{backend}_scenario_v8'
        assert rows(root / 'pairs/results.jsonl') == merged
        assert read(root / 'accounting/identity_graph.json') == graph
        assert rows(root / 'combined/results.jsonl') == rows(TYPES / 'results.jsonl') + rows(root / 'accounting/results.jsonl')
        check(root / 'combined/dashboard_review.json', report['conditions'][backend]['dashboard_sha256'])
        for directory in (run, root / 'pairs', root / 'accounting', root / 'combined'):
            for path in directory.glob('*.json*'):
                check(path)
    for case in manifest['cases']:
        a, b = [calls[name][case['pair_id']] for name in BACKENDS]
        assert a['calls'][0]['prompt_sha256'] == b['calls'][0]['prompt_sha256']
        assert a['calls'][0]['options'] == b['calls'][0]['options']
        assert [f['sha256'] for f in a['evidence']] == [f['sha256'] for f in b['evidence']] == [f['sha256'] for f in case['evidence']]
    launch = read(DATA / 'compute_launch.json')
    job = str(launch['server_job_id'])
    assert not subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%i %T'], text=True).strip()
    accounting = subprocess.check_output(['sacct', '-j', job, '--format=JobID,State,Elapsed,ExitCode', '--parsable2', '--noheader'], text=True)
    states = {line.split('|')[0]: line.split('|')[1:] for line in accounting.splitlines()}
    assert states[job][0].startswith('CANCELLED') and states[job][2] == '0:0'
    assert states[launch['client_step']][0] == 'COMPLETED' and states[launch['client_step']][2] == '0:0'
    assert report['actual_new_http_requests'] == plan['planned_new_http_operations']
    for path in (REPORT, DATA / 'plan.json', DATA / 'inputs.json', DATA / 'compute_launch.json', DATA / 'server_models.json', DATA / 'coverage_control_plan.json', control_report_path):
        check(path)
    snapshot = DATA / 'audit_source' / Path(__file__).name
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    assert not snapshot.exists()
    snapshot.write_bytes(Path(__file__).read_bytes())
    result = dict(audited_utc=datetime.now(timezone.utc).isoformat(), report_sha256=digest(REPORT),
        integrity_code_sha256=digest(snapshot), artifact_sha256=artifacts,
        unique_source_frames_redecoded=len(decoded), anchor_images_verified=anchor_images,
        simultaneous_native_crops_verified=simultaneous_images,
        unsupported_pairs_abstain_without_inference=plan['unsupported_pairs'], matched_backend_inputs=plan['routed_pairs'],
        graph_replays_verified=2, actual_new_http_requests=report['actual_new_http_requests'],
        source_support_control_preserves_original_requests=True, source_support_control_additional_requests=0,
        new_gemma_requests=0, new_astra_tasks=0, original_sources_and_model_answers_preserved=True,
        gpu_job_released=True, slurm_accounting=accounting, independent_prospective_acceptance=False,
        original_32_evaluated=False, absolute_speed_validated=False, validated_for_automatic_updates=False,
        uploaded=False, pushed=False, deployed=False)
    save(RUNS / 'synchronized_merge_guard_integrity_v8.json', result)
    print({k:v for k,v in result.items() if k not in ('artifact_sha256','slurm_accounting')})


if __name__ == '__main__':
    main()
