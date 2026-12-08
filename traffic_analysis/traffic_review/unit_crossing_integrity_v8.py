"""Verify proposed lane/time overrides against their exact source-frame branches."""
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_holdout_report import audit_http
from .evidence import SourceStore
from .geometry import crossing_candidate
from .unit_crossing_tool import marked
from .unit_crossing_report_v8 import DATA, PARENT, REPORT, BACKENDS, RUNS, verify, read, save, rows, digest


def main():
    plan = verify()
    report = read(REPORT)
    manifest = read(DATA / 'prepared/inputs.json')
    assert report['plan_sha256'] == digest(DATA / 'plan.json')
    assert report['report_code_sha256'] == digest(Path(__file__).with_name('unit_crossing_report_v8.py'))
    store = SourceStore(manifest['source_data'])
    geometry = read(Path(manifest['geometry_path']))
    cases = {c['case_id']:c for c in manifest['cases']}
    artifacts, decoded = {}, {}
    unique_views, packed_files = set(), set()

    def check(path, sha=None):
        path = Path(path)
        value = digest(path)
        if sha is not None:
            assert value == sha, str(path)
        artifacts[str(path)] = value

    def inspect(frame, session):
        if frame['operation'] == 'two_chronological_native_panels':
            for panel in frame['panels']:
                inspect(panel, session)
            np.testing.assert_array_equal(cv2.imread(frame['path']), np.concatenate([cv2.imread(p['path']) for p in frame['panels']], axis=0))
            packed_files.add(frame['path'])
            check(frame['path'], frame['sha256'])
            return
        raw = frame['source_frame']
        key = raw['source_id']
        if key not in decoded:
            pixels, meta = store.frame(session, raw['requested_session_time_s'])
            assert meta['source_id'] == key
            decoded[key] = pixels
        np.testing.assert_array_equal(cv2.imread(raw['path']), decoded[key])
        check(raw['path'], raw['sha256'])
        for proposal in frame['proposals']:
            box, source = store.track_box(proposal['track_id'], raw['session_time_s'])
            assert proposal['box_pixels'] == box and proposal['geometry_source'] == source
        expected = marked(decoded[key], [(p['label'],p['box_pixels']) for p in frame['proposals']],
            geometry, frame['title'], frame['source_box_pixels'])
        np.testing.assert_array_equal(cv2.imread(frame['path']), expected)
        check(frame['path'], frame['sha256'])
        unique_views.add(frame['path'])

    for case in cases.values():
        for candidate in case['candidates']:
            event = store.events[candidate['event_id']]
            assert candidate['event_id'] in case['members']
            assert candidate['track_id'] == f"{event['session']}:{event['track_association']['track_id']}"
            assert candidate['geometry'] == crossing_candidate(event, store.tracks[candidate['track_id']], geometry)
        for frame in case['evidence']:
            inspect(frame, case['session'])
    parent = read(PARENT)
    parent_by_id = {e['event_id']:e for e in parent['events']}
    calls = {}
    for backend in BACKENDS:
        run = RUNS / f'unit_crossing_{backend}_v8'
        assert audit_http(run, plan, artifacts) == report['outcomes'][backend]['resources']
        raw = rows(run / 'results.jsonl')
        calls[backend] = {r['case_id']:r for r in raw}
        payload = read(run / 'dashboard_review.json')
        by_id = {e['event_id']:e for e in payload['events']}
        assert set(by_id) == set(parent_by_id)
        for row in raw:
            case = cases[row['case_id']]
            for frame in row['evidence']:
                inspect(frame, case['session'])
            first = row['calls'][0]
            assert first['stage'] == 'front_proposal' and first['prediction'] == row['selected_alias']
            assert [e['sha256'] for e in row['evidence'][:4]] == [e['sha256'] for e in case['evidence']]
            expected_model = 'jev-decision' if backend == 'jev' else 'autotrust/JEV-27B-VL'
            assert all(c['response']['model'] == expected_model for c in row['calls'])
            state = by_id[row['canonical_event_id']]['scenario']
            if row['selected_alias'] != 'unknown':
                selected = next(c for c in case['candidates'] if c['alias'] == row['selected_alias'])
                assert row['selected_candidate'] == selected
                if len(row['calls']) == 2:
                    frames = row['evidence'][4:]
                    panels = [p for frame in frames for p in frame['panels']]
                    assert len(panels) == 8
                    center = selected['geometry']['session_time_s']
                    assert all(p['source_frame']['requested_session_time_s'] == center - .2 + i * .1 for i,p in enumerate(panels))
                    assert len({p['source_frame']['source_id'] for p in panels}) == 8
                    if row['status'] == 'model_proposed_crossing':
                        match = re.fullmatch(r'between_F([0-6])_F([1-7])', row['timing_prediction'])
                        assert match and int(match[2]) == int(match[1]) + 1
                        interval = [panels[int(match[j])]['source_frame']['session_time_s'] for j in (1,2)]
                        assert row['crossing_interval_s'] == state['crossing_interval_s'] == interval
                        assert row['crossing_time_s'] == state['session_time_s'] == sum(interval)/2
                        assert row['lane'] == state['lane'] == selected['geometry']['lane']
            if row['status'] == 'unknown':
                assert state['lane'] == 'unknown' and state['session_time_s'] is None and state['crossing_interval_s'] is None
            assert state['provisional_mph'] is None
        for key,event in by_id.items():
            old = parent_by_id[key]
            assert event['baseline'] == old['baseline'] and event['session_time_s'] == old['session_time_s']
            for field in ('counted','canonical_event_id','vehicle_class','provisional_mph','speed_status'):
                assert event['scenario'][field] == old['scenario'][field]
        aggregate = payload['scenario_aggregates']
        assert aggregate['vehicles'] == parent['scenario_aggregates']['vehicles'] == sum(l['vehicles'] for l in aggregate['per_lane'])
        assert payload['selected_policy_resource_usage']['http_requests'] == parent['selected_policy_resource_usage']['http_requests'] + sum(r['http_requests'] for r in raw)
        for path in run.glob('*.json*'):
            check(path)
    matched_timing = 0
    for key in cases:
        a,b = calls['qwen'][key],calls['jev'][key]
        assert a['calls'][0]['prompt_sha256'] == b['calls'][0]['prompt_sha256']
        if a['selected_alias'] == b['selected_alias'] and len(a['calls']) == len(b['calls']) == 2:
            assert a['calls'][1]['prompt_sha256'] == b['calls'][1]['prompt_sha256']
            assert [e['sha256'] for e in a['evidence'][4:]] == [e['sha256'] for e in b['evidence'][4:]]
            matched_timing += 1
    launch = read(DATA / 'compute_launch.json')
    job = str(launch['server_job_id'])
    assert not subprocess.check_output(['squeue','-h','-j',job,'-o','%i %T'],text=True).strip()
    accounting = subprocess.check_output(['sacct','-j',job,'--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states = {line.split('|')[0]:line.split('|')[1:] for line in accounting.splitlines()}
    assert states[job][0].startswith('CANCELLED') and states[job][2]=='0:0'
    assert states[launch['client_step']][0]=='COMPLETED' and states[launch['client_step']][2]=='0:0'
    for path in (REPORT, DATA/'plan.json',DATA/'prepared/inputs.json',DATA/'compute_launch.json',DATA/'server_models.json'):
        check(path)
    snapshots = {}
    for name in ('unit_crossing_tool.py','unit_crossing_report_v8.py','unit_crossing_integrity_v8.py'):
        path = Path(__file__).with_name(name)
        target = DATA/'audit_source'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists()
        target.write_bytes(path.read_bytes())
        snapshots[name] = digest(target)
    result = dict(audited_utc=datetime.now(timezone.utc).isoformat(),report_sha256=digest(REPORT),
        artifact_sha256=artifacts,source_snapshots=snapshots,unique_source_frames_redecoded=len(decoded),
        rendered_source_views_verified=len(unique_views),packed_dense_images_verified=len(packed_files),
        matched_proposal_inputs=4,matched_conditional_timing_inputs=matched_timing,
        scenario_time_overrides_scored_separately=True,baseline_and_count_graph_classes_speeds_preserved=True,
        actual_new_http_requests=report['actual_new_http_requests'],new_gemma_requests=0,new_astra_tasks=0,
        gpu_job_released=True,slurm_accounting=accounting,independent_validation=False,
        original_32_evaluated=False,absolute_speed_validated=False,validated_for_automatic_updates=False,
        uploaded=False,pushed=False,deployed=False)
    save(RUNS/'unit_crossing_integrity_v8.json',result)
    print({k:v for k,v in result.items() if k not in ('artifact_sha256','source_snapshots','slurm_accounting')})


if __name__ == '__main__':
    main()
