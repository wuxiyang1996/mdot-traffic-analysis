"""Select a front-localizing proposal, then bracket the physical front crossing."""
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
from .geometry import crossing_candidate
from .prepare import digest
from .short_review import decide
from .trajectory_pair_route import image, read, save
from .transport import MeteredClient

COLORS = [(0, 255, 255), (255, 255, 0), (255, 100, 255), (100, 255, 100)]


def ordered_options(case_id, values):
    return dict(sorted(values.items(), key=lambda item: hashlib.sha256((case_id + '|' + item[0]).encode()).hexdigest()))


def marked(pixels, proposals, geometry, title, region):
    left, top, right, bottom = region
    result = pixels[top:bottom, left:right].copy()
    gate = round(geometry['gate_y'] - top)
    for index, lane in enumerate(geometry['lanes']):
        x1, x2 = [round(x - left) for x in geometry['gate_edges_x'][index:index + 2]]
        cv2.line(result, (x1, gate), (x2, gate), (0, 180, 0), 1)
        cv2.line(result, (x1, gate - 4), (x1, gate + 4), (0, 180, 0), 1)
        cv2.putText(result, lane, ((x1 + x2) // 2 - 8, gate + 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 200, 0), 1, cv2.LINE_AA)
    for index, (label, box) in enumerate(proposals):
        color = COLORS[index % len(COLORS)]
        cv2.rectangle(result, (round(box[0] - left), round(box[1] - top)),
                      (round(box[2] - left), round(box[3] - top)), color, 1)
        x = min(max(1, round(box[0] - left)), max(1, result.shape[1] - 25))
        y = min(max(13, round(box[1] - top) - 4), result.shape[0] - 2)
        cv2.putText(result, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
        cv2.circle(result, (round((box[0] + box[2]) / 2 - left), round(box[3] - top)), 2, color, -1)
    header = np.zeros((24, result.shape[1], 3), np.uint8)
    cv2.putText(header, title, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([header, result], axis=0)


def shared_views(store, group, candidates, geometry, folder):
    events = [store.events[key] for key in group['members']]
    low, high = min(e['session_time_s'] for e in events) - .3, max(e['session_time_s'] for e in events) + .3
    available = []
    for when in sorted({t for c in candidates for t in store.track_times[c['track_id']]}):
        if not low <= when <= high:
            continue
        try:
            boxes = [store.track_box(c['track_id'], when) for c in candidates]
        except ValueError:
            continue
        available.append(when)
    target_a = min(e['session_time_s'] for e in events) - .15
    target_b = max(e['session_time_s'] for e in events) + .15
    pairs = [(abs(a - target_a) + abs(b - target_b), a, b) for a in available for b in available if b - a >= .149]
    if not pairs:
        return None
    _, first, last = min(pairs)
    full, crops = [], []
    for index, when in enumerate((first, last)):
        pixels, meta = store.frame(events[0]['session'], when)
        raw = image(folder / f'shared_{index}_source.png', pixels, meta)
        proposals = []
        for candidate in candidates:
            box, source = store.track_box(candidate['track_id'], meta['session_time_s'])
            proposals.append(dict(label=candidate['alias'], track_id=candidate['track_id'], box_pixels=box, geometry_source=source))
        region = [max(0, math.floor(min(p['box_pixels'][0] for p in proposals)) - 40),
                  max(0, min(240, math.floor(min(p['box_pixels'][1] for p in proposals)) - 40)),
                  min(640, math.ceil(max(p['box_pixels'][2] for p in proposals)) + 40),
                  min(480, max(340, math.ceil(max(p['box_pixels'][3] for p in proposals)) + 40))]
        for name, box, output in [('full', [0, 0, 640, 480], full), ('crop', region, crops)]:
            title = f'UNIT {index + 1} t={meta["session_time_s"]:.3f}s'
            shown = marked(pixels, [(p['label'], p['box_pixels']) for p in proposals], geometry, title, box)
            output.append(image(folder / f'{name}_{index}.png', shown, dict(operation='unit_front_proposal_view',
                source_frame=raw, proposals=proposals, source_box_pixels=box, title=title, header_height=24,
                identity_verified=False, resize_applied=False)))
    return full + crops


def timing_views(store, case, selected, geometry, folder):
    candidate = selected['geometry']
    center = candidate['session_time_s']
    times = [center - .2 + i * .1 for i in range(8)]
    if any(not 0 <= t < store.session_durations[case['session']] for t in times):
        return None
    panels = []
    for index, when in enumerate(times):
        pixels, meta = store.frame(case['session'], when)
        raw = image(folder / f'frame_{index}_source.png', pixels, meta)
        proposal = []
        try:
            box, source = store.track_box(selected['track_id'], meta['session_time_s'])
            proposal = [dict(label=selected['alias'], track_id=selected['track_id'], box_pixels=box, geometry_source=source)]
        except ValueError:
            pass
        title = f'F{index} t={meta["session_time_s"]:.3f}s'
        region = [100, 200, 480, 420]
        shown = marked(pixels, [(p['label'], p['box_pixels']) for p in proposal], geometry, title, region)
        panels.append(image(folder / f'panel_{index}.png', shown, dict(operation='dense_unit_crossing_panel',
            source_frame=raw, proposals=proposal, source_box_pixels=region, title=title, frame_label=f'F{index}',
            header_height=24, selected_track_id=selected['track_id'], source_identity_verified=False)))
    if len({p['source_frame']['source_id'] for p in panels}) != 8:
        raise ValueError('Dense times resolve to duplicate video frames')
    packed = []
    for i in range(4):
        parts = panels[2*i:2*i+2]
        packed.append(image(folder / f'timing_{i}.png', np.concatenate([cv2.imread(p['path']) for p in parts], axis=0),
            dict(operation='two_chronological_native_panels', panels=parts, panel_height=244,
                 read_order='top_to_bottom', resize_applied=False)))
    return packed, panels


def prepare(source, graph_path, output):
    assert not output.exists()
    store = SourceStore(source)
    graph = read(graph_path)
    geometry = read(store.root / store.source['geometry_file'])
    assert digest(store.root / store.source['geometry_file']) == store.source['geometry_sha256']
    cases = []
    for group in graph['components']:
        key = group['canonical_event_id']
        identity = 'unit_' + hashlib.sha256('|'.join(group['members']).encode()).hexdigest()[:12]
        candidates, seen = [], set()
        for event_id in sorted(group['members']):
            event = store.events[event_id]
            track = event['track_association']['track_id']
            track = f"{event['session']}:{track}" if track else None
            if track not in store.tracks or track in seen:
                continue
            seen.add(track)
            candidate = crossing_candidate(event, store.tracks[track], geometry)
            if candidate['status'] == 'candidate_only' and candidate['lane'] is not None:
                candidates.append(dict(event_id=event_id, track_id=track, geometry=candidate))
        candidates.sort(key=lambda c: hashlib.sha256((identity + '|' + c['track_id']).encode()).hexdigest())
        for i, candidate in enumerate(candidates):
            candidate['alias'] = f'T{i+1}'
        views = shared_views(store, group, candidates, geometry, output / 'evidence' / identity) if candidates else None
        options = {c['alias']: f"Use {c['alias']} as the front-localizing detector proposal." for c in candidates}
        options['unknown'] = 'No proposal can reliably localize the physical vehicle front; keep lane and crossing time unresolved.'
        cases.append(dict(case_id=identity, canonical_event_id=key, members=group['members'],
            session=store.events[key]['session'], candidates=candidates, evidence=views or [],
            source_support_available=bool(views), options=ordered_options(identity, options)))
    code = Path(__file__).parent.parent
    files = [Path(__file__)] + [Path(__file__).with_name(n) for n in ('geometry.py','evidence.py','short_review.py','transport.py','prepare.py','trajectory_pair_route.py')] + [code / 'qwen_client.py']
    manifest = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), source_data=str(source),
        source_manifest_sha256=digest(source / 'source_events.json'), track_bank_sha256=store.track_bank_sha256,
        geometry_path=str(store.root / store.source['geometry_file']), geometry_sha256=store.source['geometry_sha256'],
        graph_path=str(graph_path), graph_sha256=digest(graph_path), cases=cases,
        reference_labels_loaded=False, maximum_images_per_call=4, new_calls_min=0, new_calls_max=2*len(cases),
        rule='Select a proposal that localizes the physical front. Then select the first visible front-crossing bracket among eight native frames from geometry proposal -0.2 to +0.5 seconds. Unknown or insufficient evidence abstains on both lane and crossing time. Count graph, types and speeds cannot be promoted by this tool.',
        code_sha256={str(p.relative_to(code)):digest(p) for p in files})
    save(output / 'inputs.json', manifest)
    for path in files:
        dest = output / 'source' / path.relative_to(code)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    print({'unit_cases':len(cases),'source_supported':sum(c['source_support_available'] for c in cases)})


def selection_prompt(case):
    return ('These source records have been proposed as one physical road-going vehicle unit. '
        'Choose the detector proposal whose BOTTOM CENTER best localizes the FRONT of that unit near the green counting line. '
        'Images 1-2 are simultaneous full source frames; images 3-4 are matching native detail crops. '
        'The colored dot is each box bottom center. Boxes and track IDs are proposals, not physical identity proof. '
        'For a long truck, a box spanning the cab and trailing body can put its bottom center behind and to the side of the true front. '
        'Prefer a clearly visible front/cab proposal when it correctly follows that same unit. '
        'Do not choose a carried car, rear trailer, neighbouring vehicle, or isolated reflection. '
        'For a passenger car use the proposal that best follows its front road-contact region. '
        'Choose unknown if none is reliable or the proposed unit association is doubtful. '
        'Do not infer lane from an unverified box or assume the earliest event is correct.\n' +
        '\n'.join(f'{key}: {value}' for key,value in case['options'].items()))


def run(data, backend, output):
    assert not output.exists()
    manifest = read(data / 'inputs.json')
    code = Path(__file__).parent.parent
    for name, sha in manifest['code_sha256'].items():
        assert digest(code / name) == digest(data / 'source' / name) == sha
    source = Path(manifest['source_data'])
    assert digest(source / 'source_events.json') == manifest['source_manifest_sha256']
    assert digest(Path(manifest['graph_path'])) == manifest['graph_sha256']
    assert digest(Path(manifest['geometry_path'])) == manifest['geometry_sha256']
    store, geometry = SourceStore(source), read(Path(manifest['geometry_path']))
    save(output / 'config.json', dict(backend=backend, mode='unit_front_selection_then_dense_crossing',
        requested_case_ids=[c['case_id'] for c in manifest['cases']], manifest_sha256=digest(data / 'inputs.json'),
        source_manifest_sha256=manifest['source_manifest_sha256'], track_bank_sha256=manifest['track_bank_sha256'], code_sha256=manifest['code_sha256']))
    for name in manifest['code_sha256']:
        path = output / 'source' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((data / 'source' / name).read_bytes())
    client = MeteredClient(qwen=True, timeout=300, audit_file=output / 'http_journal.jsonl')
    with (output / 'results.jsonl').open('x') as stream:
        for case in manifest['cases']:
            start, before = time.perf_counter(), len(client.http_attempts)
            row = dict(case_id=case['case_id'], canonical_event_id=case['canonical_event_id'], members=case['members'],
                backend=backend, started_utc=datetime.now(timezone.utc).isoformat(), status='unknown',
                model_calls=0, tool_calls=0, tool_trace=[], evidence=[], calls=[], selected_alias=None,
                lane=None, crossing_interval_s=None, prediction_is_validated=False)
            def call(stage, text, frames, choices):
                prefix = stage + '_'
                views = [dict(f, id=prefix + str(i)) for i,f in enumerate(frames)]
                assert all(digest(Path(f['path'])) == f['sha256'] for f in views)
                row['evidence'].extend(views)
                row['model_calls'] += 1
                label, response = decide(client, backend, text, [f['path'] for f in views], choices)
                row['calls'].append(dict(stage=stage, prompt=text, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    options=choices, visible_ids=[f['id'] for f in views], response=response, prediction=label))
                return label
            try:
                if case['source_support_available']:
                    label = call('front_proposal', selection_prompt(case), case['evidence'], case['options'])
                    row['selected_alias'] = label
                    if label != 'unknown':
                        selected = next(c for c in case['candidates'] if c['alias'] == label)
                        row['selected_candidate'] = selected
                        dense = timing_views(store, case, selected, geometry, output / 'evidence' / case['case_id'])
                        row['tool_calls'] += 1
                        row['tool_trace'].append(dict(action='dense_source_front_crossing_frames', selected_track_id=selected['track_id'], available=bool(dense)))
                        if dense:
                            frames, panels = dense
                            intervals = {f'between_F{i}_F{i+1}':[panels[i]['source_frame']['session_time_s'],panels[i+1]['source_frame']['session_time_s']] for i in range(7)}
                            choices = {key:f'The physical front first crosses the green gate BETWEEN F{i} and F{i+1}.' for i,key in enumerate(intervals)}
                            choices['unknown'] = 'Cannot establish a crossing in these intervals, the front is obscured, or the selected track/lane is unreliable.'
                            choices = ordered_options(case['case_id'] + '_timing', choices)
                            text = (f'Inspect eight chronological source crops of selected proposal {label}, supplied as four images with TWO panels each. Read each image TOP TO BOTTOM. '
                                f'The candidate lane is {selected["geometry"]["lane"]}, from the selected automatic box; verify it visually. '
                                'Identify the FIRST interval where the PHYSICAL VEHICLE FRONT reaches the green horizontal counting line at original y=300. '
                                'Use the front bumper/road-contact region, not the roof, carried load, rear trailer, reflection, box edge or a neighbouring vehicle. '
                                'The dot and box are automatic proposals; their crossing is not proof of the physical front crossing. '
                                'Choose unknown if the target or candidate lane is unreliable, the front crossing lies outside these frames, or the interval is not visible.\n' +
                                '\n'.join(f'{key}: {value}' for key,value in choices.items()))
                            answer = call('physical_crossing', text, frames, choices)
                            row['timing_prediction'] = answer
                            if answer != 'unknown':
                                row.update(status='model_proposed_crossing', lane=selected['geometry']['lane'],
                                    crossing_interval_s=intervals[answer], crossing_time_s=sum(intervals[answer])/2,
                                    crossing_frame_ids=[p['source_frame']['source_id'] for p in panels])
            except Exception as error:
                row['error'] = f'{type(error).__name__}: {error}'
            row.update(http_attempts=client.http_attempts[before:], http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-start, completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            print({k:row.get(k) for k in ('case_id','selected_alias','status','lane','crossing_interval_s','http_requests','error')}, flush=True)
            if row.get('error'):
                raise SystemExit('Recorded error; inspect before continuing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('run')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--backend', choices=('qwen','jev'), required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.source, args.graph, args.output)
    else:
        run(args.data, args.backend, args.output)
