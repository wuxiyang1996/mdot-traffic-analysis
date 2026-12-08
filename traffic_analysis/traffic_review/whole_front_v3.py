"""Bracket a whole vehicle's front from all event anchors, then refine source time."""
import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .evidence import SourceStore
from .prepare import digest
from .short_review import decide
from .trajectory_pair_route import image, read, save
from .transport import MeteredClient

REGION = [100, 160, 460, 400]
DATA = Path('traffic_analysis/traffic_review_data/whole_front_v3')
INPUTS = [Path('traffic_analysis/traffic_review_data/unit_crossing_v8/prepared/inputs.json'),
          Path('traffic_analysis/traffic_review_runs/local_policy_holdout_v10/unit_inputs/inputs.json')]
BACKENDS = ('qwen', 'jev', 'gemma')


def utc():
    return datetime.now(timezone.utc).isoformat()


def ordered(case_id, options):
    return dict(sorted(options.items(), key=lambda x: hashlib.sha256((case_id+'|'+x[0]).encode()).hexdigest()))


def render(pixels, geometry, title, anchor=None):
    left, top, right, bottom = REGION
    shown = pixels[top:bottom, left:right].copy()
    gate = round(geometry['gate_y']-top)
    for i, lane in enumerate(geometry['lanes']):
        x1, x2 = [round(x-left) for x in geometry['gate_edges_x'][i:i+2]]
        cv2.line(shown, (x1, gate), (x2, gate), (0, 180, 0), 1)
        cv2.line(shown, (x1, gate-4), (x1, gate+4), (0, 180, 0), 1)
        cv2.putText(shown, lane, ((x1+x2)//2-8, gate+17), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 200, 0), 1, cv2.LINE_AA)
    if anchor is not None:
        cv2.drawMarker(shown, (round(anchor[0]-left), round(anchor[1]-top)),
                       (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
    header = np.zeros((24, right-left, 3), np.uint8)
    cv2.putText(header, title, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([header, shown])


def panel(store, session, when, geometry, folder, label, anchor=None, event_id=None):
    pixels, meta = store.frame(session, when)
    raw = image(folder / f'{label}_source.png', pixels, meta)
    title = f'{label} t={meta["session_time_s"]:.3f}s'
    return image(folder / f'{label}.png', render(pixels, geometry, title, anchor),
                 dict(operation='whole_unit_gate_source_panel', source_frame=raw, requested_time_s=when,
                      source_box_pixels=REGION, title=title, frame_label=label, header_height=24,
                      anchor_xy=anchor, bound_event_id=event_id, resize_applied=False,
                      detector_proposal_drawn=False, identity_verified=False))


def pack(panels, folder, prefix):
    packed = []
    for i in range(0, len(panels), 3):
        part = panels[i:i+3]
        pixels = np.concatenate([cv2.imread(p['path']) for p in part])
        assert pixels.shape[0]*pixels.shape[1] <= 307200
        packed.append(image(folder/f'{prefix}_{i//3}.png', pixels,
            dict(operation='chronological_native_panels', panels=part, panel_height=264,
                 read_order='top_to_bottom', resize_applied=False)))
    return packed


def sample(store, case, geometry, bounds, folder, prefix, sample_count=9):
    """Use actual frame times and remove duplicate PTS before making choices."""
    panels, seen, duplicate_requests = [], set(), []
    for i, when in enumerate(np.linspace(*bounds, sample_count).tolist()):
        value = panel(store, case['session'], when, geometry, folder, f'{prefix}{i}')
        key = value['source_frame']['source_id']
        if key in seen:
            duplicate_requests.append(value)
        else:
            panels.append(value); seen.add(key)
    assert len(panels) >= 2
    times = [p['source_frame']['session_time_s'] for p in panels]
    assert all(b > a for a, b in zip(times, times[1:]))
    return pack(panels, folder, prefix+'packed'), panels, duplicate_requests


def intervals(panels):
    return {f'{a["frame_label"]}_{b["frame_label"]}': [a['source_frame']['session_time_s'], b['source_frame']['session_time_s']]
            for a, b in zip(panels, panels[1:])}


def common_prompt(case):
    return ('Review the WHOLE road-going traffic unit associated with the source event anchors. '
        'Image 1 contains each event at its own time, labeled A0, A1 or A2. Yellow crosses are fixed approximate road positions, not moving targets. '
        'Other images contain chronological source panels, read TOP TO BOTTOM in image order. '
        'Near traffic moves down and right. The green horizontal gate is original y=300, with lane labels below it. '
        'Establish whether the anchor events belong to ONE physical unit. A tractor, attached trailer and carried vehicles are one unit; nearby independently moving vehicles are different. '
        'For a carrier truck, follow the FRONT OF ITS TRACTOR/CAB nearest the road, not a car sitting on the truck. '
        'Find when that whole unit first reaches the gate with its physical front bumper/road-contact region. '
        'Do not time the roof, carried load, trailer, box edge, reflection or another vehicle. '
        'No detector box or selected track is shown in these timeline panels. '
        'Choose unknown if the event association, physical front, lane or crossing cannot be established from these pixels.\n' +
        '\n'.join(f'{a["label"]}: event time {a["session_time_s"]:.6f}s, approximate point {a["target_xy"]}.' for a in case['anchors'])+'\n')


def coarse_options(case, brackets):
    options = {key: f'The SAME whole unit front first crosses between {key.replace("_", " and ")}.' for key in brackets}
    options['different_units'] = 'The event anchors represent different independently moving units; no single-unit crossing exists.'
    options['unknown'] = 'Cannot establish one target unit and its front crossing in these frames.'
    return ordered(case['case_id']+'_coarse', options)


def prepare():
    assert not DATA.exists()
    cases, sources, parents = [], {}, {}
    for path in INPUTS:
        old = read(path)
        store = SourceStore(Path(old['source_data']))
        geometry = read(Path(old['geometry_path']))
        assert digest(store.data_dir/'source_events.json') == old['source_manifest_sha256']
        assert digest(Path(old['geometry_path'])) == old['geometry_sha256']
        sources[old['source_data']] = dict(source_manifest_sha256=old['source_manifest_sha256'],
            track_bank_sha256=store.track_bank_sha256, geometry_path=old['geometry_path'], geometry_sha256=old['geometry_sha256'])
        parents[str(path)] = digest(path)
        for group in old['cases']:
            assert 1 <= len(group['members']) <= 3, 'This prototype supports at most three explicit event anchors.'
            events = sorted([store.events[k] for k in group['members']], key=lambda e: (e['session_time_s'], e['event_id']))
            assert len({e['session'] for e in events}) == 1
            folder = DATA/'evidence'/group['case_id']
            case = dict(case_id=group['case_id'], canonical_event_id=group['canonical_event_id'],
                members=group['members'], source_data=old['source_data'], session=events[0]['session'],
                original_manifest=str(path), anchors=[dict(label=f'A{i}', event_id=e['event_id'],
                    session_time_s=e['session_time_s'], target_xy=e['target_xy']) for i,e in enumerate(events)])
            anchor_panels = [panel(store, case['session'], e['session_time_s'], geometry, folder/'anchors',
                f'A{i}', e['target_xy'], e['event_id']) for i,e in enumerate(events)]
            case['anchor_evidence'] = pack(anchor_panels, folder/'anchors', 'anchors')
            assert len(case['anchor_evidence']) == 1
            bounds = [events[0]['session_time_s']-.5, events[-1]['session_time_s']+.5]
            assert 0 <= bounds[0] < bounds[1] < store.session_durations[case['session']]
            frames, panels, duplicates = sample(store, case, geometry, bounds, folder/'coarse', 'C')
            assert not duplicates and len(panels)==9
            case.update(coarse_requested_window_s=bounds, coarse_evidence=frames,
                        coarse_intervals=intervals(panels))
            case['coarse_options'] = coarse_options(case, case['coarse_intervals'])
            case['coarse_prompt'] = common_prompt(case)+('Select the FIRST front crossing interval for that one whole unit. '
                'If anchors identify different units, choose different_units instead of timing either one.\n')+\
                '\n'.join(f'{k}: {v}' for k,v in case['coarse_options'].items())
            cases.append(case)
    assert len(cases)==8 and len({c['case_id'] for c in cases})==8
    code = Path(__file__).parent.parent
    files = [Path(__file__)] + [Path(__file__).with_name(n) for n in (
        'evidence.py','prepare.py','short_review.py','transport.py','trajectory_pair_route.py')] + [code/'qwen_client.py']
    for path in files:
        target=DATA/'source'/path.relative_to(code); target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(path.read_bytes())
    save(DATA/'inputs.json', dict(frozen_utc=utc(), cases=cases, sources=sources, original_manifests=parents,
        code_sha256={str(p.relative_to(code)):digest(p) for p in files},
        reference_labels_loaded=False, source_selection='Every merged-unit case from both original manifests, without reference-based filtering.',
        coarse_rule='Nine source times covering earliest event -0.5s through latest event +0.5s; no selected detector front.',
        refinement_rule='Four equally spaced requests inside the model-selected coarse PTS bracket, retaining unique PTS only. At most three time intervals times five lanes plus unknown fits the native 16-option decision head.',
        native_region=REGION, native_pixels_per_three_panel_image=285120, maximum_images_per_call=4,
        max_model_calls_per_case=2, count_graph_changes_allowed=False, speed_changes_allowed=False))
    print(dict(cases=len(cases), coarse_frames=72, reference_labels_loaded=False))


def verify(data=DATA):
    manifest = read(data/'inputs.json')
    code=Path(__file__).parent.parent
    for name, expected in manifest['code_sha256'].items():
        assert digest(code/name)==digest(data/'source'/name)==expected
    for name, expected in manifest['original_manifests'].items(): assert digest(Path(name))==expected
    for name, source in manifest['sources'].items():
        assert digest(Path(name)/'source_events.json')==source['source_manifest_sha256']
        assert digest(Path(source['geometry_path']))==source['geometry_sha256']
    return manifest


def run(backend, output, access_file=None, reuse_coarse=None):
    assert not output.exists()
    manifest = verify()
    stores = {name:SourceStore(Path(name)) for name in manifest['sources']}
    for name, store in stores.items(): assert store.track_bank_sha256==manifest['sources'][name]['track_bank_sha256']
    cached={}
    if reuse_coarse is not None:
        assert backend=='gemma'
        cached={v['case_id']:v for v in (json.loads(line) for line in (reuse_coarse/'results.jsonl').read_text().splitlines())}
        assert set(cached)=={c['case_id'] for c in manifest['cases']} and not any(r.get('error') for r in cached.values())
        for case in manifest['cases']:
            row=cached[case['case_id']]; first=row['calls'][0]
            assert first['stage']=='coarse_front' and first['prompt']==case['coarse_prompt'] and first['options']==case['coarse_options']
            visible=[f['sha256'] for f in row['evidence'] if f['id'] in first['visible_ids']]
            assert visible==[f['sha256'] for f in case['anchor_evidence']+case['coarse_evidence']]
    save(output/'config.json',dict(backend=backend, mode='whole_unit_coarse_to_fine_front_v3',
        manifest_sha256=digest(DATA/'inputs.json'), code_sha256=manifest['code_sha256'],
        source_manifest_sha256={name:v['source_manifest_sha256'] for name,v in manifest['sources'].items()},
        requested_case_ids=[c['case_id'] for c in manifest['cases']],
        reused_coarse_run=str(reuse_coarse) if reuse_coarse else None,
        reused_coarse_results_sha256=digest(reuse_coarse/'results.jsonl') if reuse_coarse else None))
    client=MeteredClient(qwen=backend!='gemma', access_file=access_file, timeout=300, audit_file=output/'http_journal.jsonl')
    (output/'http_journal.jsonl').touch(exist_ok=False)
    with (output/'results.jsonl').open('x') as stream:
        for case in manifest['cases']:
            started,before=time.perf_counter(),len(client.http_attempts)
            row=dict(case_id=case['case_id'], canonical_event_id=case['canonical_event_id'], members=case['members'],
                backend=backend, started_utc=utc(), status='unknown', selected_alias=None,
                lane=None, crossing_interval_s=None, crossing_time_s=None, model_calls=0, tool_calls=0,
                calls=[], evidence=[], tool_trace=[], prediction_is_validated=False)
            def call(stage,prompt,frames,options):
                assert 2 <= len(options) <= 16, 'Choices must fit the native JEV decision head in every matched condition'
                views=[dict(f,id=f'{stage}_{i}') for i,f in enumerate(frames)]
                assert 1 <= len(views) <= 4 and all(digest(Path(f['path']))==f['sha256'] for f in views)
                row['evidence'].extend(views); row['model_calls']+=1
                answer,response=decide(client,backend,prompt,[f['path'] for f in views],options)
                row['calls'].append(dict(stage=stage,prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    options=options,visible_ids=[f['id'] for f in views],prediction=answer,response=response))
                return answer
            try:
                if cached:
                    first=cached[case['case_id']]['calls'][0]
                    coarse=first['prediction']
                    row['reused_coarse_call']=first
                    row['reused_coarse_source']=dict(run=str(reuse_coarse),results_sha256=digest(reuse_coarse/'results.jsonl'))
                    row['evidence'].extend(dict(f,id=f'coarse_front_{i}') for i,f in enumerate(case['anchor_evidence']+case['coarse_evidence']))
                else:
                    coarse=call('coarse_front',case['coarse_prompt'],case['anchor_evidence']+case['coarse_evidence'],case['coarse_options'])
                row['coarse_prediction']=coarse
                if coarse in case['coarse_intervals']:
                    bounds=case['coarse_intervals'][coarse]
                    geometry=read(Path(manifest['sources'][case['source_data']]['geometry_path']))
                    frames,panels,duplicates=sample(stores[case['source_data']],case,geometry,bounds,output/'evidence'/case['case_id'],'F',sample_count=4)
                    row['tool_calls']+=1
                    row['tool_trace'].append(dict(action='refine_source_front_interval',requested_bounds_s=bounds,
                        unique_frame_count=len(panels),duplicate_requests=duplicates))
                    brackets=intervals(panels)
                    mapping={f'{key}_{lane}':dict(interval=value,lane=lane) for key,value in brackets.items() for lane in geometry['lanes']}
                    options={key:f'Front first crosses between {key.rsplit("_",1)[0].replace("_", " and ")} in {value["lane"]}.' for key,value in mapping.items()}
                    options['unknown']='Front, unit identity, lane or crossing is unclear, or no front crossing is inside these frames.'
                    options=ordered(case['case_id']+'_fine',options)
                    prompt=common_prompt(case)+('The later images refine a proposed coarse interval. Recheck the physical front; the coarse answer is a proposal and can be wrong. '
                        'Select its FIRST crossing interval and lane jointly. If its front was already past the gate in the first frame, choose unknown.\n')+\
                        '\n'.join(f'{key}: {value}' for key,value in options.items())
                    answer=call('fine_front_and_lane',prompt,case['anchor_evidence']+frames,options)
                    row['fine_prediction']=answer
                    if answer!='unknown':
                        chosen=mapping[answer]
                        row.update(status='model_proposed_crossing',lane=chosen['lane'],crossing_interval_s=chosen['interval'],
                                   crossing_time_s=sum(chosen['interval'])/2)
                elif coarse=='different_units':
                    row['identity_conflict_proposed']=True
            except Exception as error:
                row['error']=f'{type(error).__name__}: {error}'
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                       latency_s=time.perf_counter()-started,completed_utc=utc())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print({key:row.get(key) for key in ('case_id','coarse_prediction','fine_prediction','status','http_requests','error')},flush=True)
            if row.get('error'): raise SystemExit('Recorded inference error; preserve partial output for inspection')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--backend',choices=BACKENDS); p.add_argument('--output',type=Path); p.add_argument('--access-file');p.add_argument('--reuse-coarse',type=Path)
    a=p.parse_args()
    if a.action=='prepare': prepare()
    else:
        if not a.backend or not a.output or a.backend=='gemma' and not a.access_file: p.error('Run requires backend/output; Gemma requires private access file')
        run(a.backend,a.output,a.access_file,a.reuse_coarse)
