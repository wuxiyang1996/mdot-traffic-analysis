"""Inspect a fixed source region around the target without assuming track identity."""
import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient
from .type_taxonomy import EXTENDED_OPTIONS


def region_box(xy, size=(640, 480)):
    x, y = xy; width, height = size
    if not all(math.isfinite(v) for v in (x, y)) or not (0 <= x < width and 0 <= y < height):
        raise ValueError('Target is outside source pixels')
    return [max(0, math.floor(x - 150)), max(0, math.floor(y - 140)),
            min(width, math.ceil(x + 160)), min(height, math.ceil(y + 100))]


def retrieve(evidence):
    if not evidence.allow_video: raise ValueError('Additional source access is disabled')
    event = evidence.event; store = evidence.store; center = event['session_time_s']
    previous = list(evidence.visible)
    box = region_box(event['target_xy']); left, top, right, bottom = box
    pixels, meta = store.frame(event['session'], center)
    if pixels.shape[:2] != (480, 640): raise ValueError('Unexpected source resolution')
    marked = pixels.copy()
    cv2.rectangle(marked, (left, top), (right - 1, bottom - 1), (255, 255, 0), 1)
    anchor = evidence._save(marked, dict(meta, operation='target_region_full_frame',
                                        region_box_pixels=box, candidate_track=None))
    duration = store.session_durations[event['session']]; frames = {}
    for offset in (-.25, 0, .25, .5, -.5):
        if not 0 <= center + offset < duration: continue
        image, source = store.frame(event['session'], center + offset)
        frames.setdefault(source['source_id'], (image, source))
        if len(frames) == 3: break
    if len(frames) != 3: raise ValueError('Need three distinct nearby source frames')
    visible = [anchor]
    for pixels, source in sorted(frames.values(), key=lambda item: item[1]['session_time_s']):
        crop = pixels[top:bottom, left:right].copy()
        xy = tuple(round(v - origin) for v, origin in zip(event['target_xy'], (left, top)))
        cv2.drawMarker(crop, xy, (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
        scale = min(2., 640 / crop.shape[1], 480 / crop.shape[0])
        crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        visible.append(evidence._save(crop, dict(source, operation='fixed_target_region_interpolation_only',
            source_box_pixels=box, source_image_size=[640, 480], resize_scale=scale,
            marked_original_xy=event['target_xy'], candidate_track=None, identity_verified=False), mark=False))
    evidence.visible = visible
    evidence.trace.append({'action': 'target_region', 'previous_ids': previous, 'returned_ids': visible,
        'region_box_pixels': box, 'source_frame_ids': list(frames), 'candidate_track': None,
        'identity_verified': False})


def prompt(evidence):
    event = evidence.event
    return (f"Inspect the target at session t={event['session_time_s']:.3f}s, original image position {event['target_xy']}. "
        'Near traffic moves down and right. Image 1 is the full frame at the target time; the cyan rectangle shows the fixed road region enlarged in images 2-4. '
        'Images 2-4 are chronological source views of that SAME fixed road region at nearby times. '
        'The yellow cross is a fixed road position, not a vehicle tracker. Follow the physical unit at the cross at target time; do not switch to a neighbour. '
        'Cab, trailer and carried vehicles belong to one traffic unit. '
        'Classify the entire target vehicle body. If the target identity or body type cannot be distinguished, choose unknown.\n'
        'Views in supplied order: ' + json.dumps(evidence.describe()) + '\n' +
        '\n'.join(f'{k}: {v}' for k, v in EXTENDED_OPTIONS.items()))


def review(client, backend, store, case, output):
    started = time.perf_counter(); before = len(client.http_attempts); evidence = None
    row = {k: case[k] for k in ('case_id', 'event_id', 'task')}
    row.update(backend=backend, mode='fixed_target_region_type', prediction=None,
               prediction_is_validated=False, model_calls=0, calls=[])
    try:
        evidence = EventEvidence(store, case['event_id'], output, case)
        retrieve(evidence); question = prompt(evidence)
        row['model_calls'] = 1
        label, response = decide(client, backend, question, evidence.paths(), EXTENDED_OPTIONS)
        row.update(prediction=label, calls=[{'prompt': question,
            'prompt_sha256': hashlib.sha256(question.encode()).hexdigest(),
            'options': EXTENDED_OPTIONS, 'response': response, 'visible_ids': list(evidence.visible)}])
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'
    row.update(evidence=list(evidence.items.values()) if evidence else [],
        tool_trace=evidence.trace if evidence else [], tool_calls=len(evidence.trace) if evidence else 0,
        http_requests=len(client.http_attempts) - before, http_attempts=client.http_attempts[before:],
        latency_s=time.perf_counter() - started, completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend', choices=['gemma', 'jev', 'qwen'], default='gemma')
    p.add_argument('--access-file'); p.add_argument('--resume', action='store_true'); a = p.parse_args()
    if a.backend == 'gemma' and not a.access_file: p.error('Gemma requires its private access file')
    manifest = json.loads(a.manifest.read_text())
    allowed = ('case_id', 'event_id', 'task', 'images', 'image_sha256', 'frame_times_s', 'frame_sources')
    cases = [{k: c[k] for k in allowed if k in c} for c in manifest['cases'] if c['task'] == 'vehicle_class']
    ids = [c['case_id'] for c in cases]
    if not ids or len(ids) != len(set(ids)) or any('/' in k or '\\' in k or k in ('.', '..') for k in ids): p.error('Invalid case IDs')
    store = SourceStore(manifest['source_data'])
    if digest(store.data_dir / 'source_events.json') != manifest['source_manifest_sha256']: raise ValueError('Source changed')
    directory = Path(__file__).parent
    files = [directory / n for n in ('region_type_review.py', 'type_taxonomy.py', 'protocol.py', 'short_review.py',
             'evidence.py', 'transport.py', 'prepare.py')] + [directory.parent / 'qwen_client.py']
    config = {'dataset_id': manifest['dataset_id'], 'backend': a.backend, 'benchmark_kind': 'development_reuse',
        'mode': 'fixed_target_region_type', 'requested_case_ids': ids, 'type_labels': list(EXTENDED_OPTIONS),
        'manifest_sha256': digest(a.manifest), 'source_manifest_sha256': manifest['source_manifest_sha256'],
        'track_bank_sha256': store.track_bank_sha256,
        'code_sha256': {str(f.relative_to(directory.parent)): digest(f) for f in files}}
    a.output.mkdir(parents=True, exist_ok=True); cf = a.output / 'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text()) != config: raise ValueError('Preserve run or resume exactly')
    else: cf.write_text(json.dumps(config, indent=2) + '\n')
    for f in files:
        dest = a.output / 'source' / f.relative_to(directory.parent); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.read_bytes())
    client = MeteredClient(access_file=a.access_file, qwen=a.backend != 'gemma', timeout=180, audit_file=a.output / 'http_journal.jsonl')
    result = a.output / 'results.jsonl'
    done = {json.loads(s)['case_id'] for s in result.read_text().splitlines()} if result.exists() else set()
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done: continue
            row = review(client, a.backend, store, case, a.output / 'evidence' / case['case_id'])
            stream.write(json.dumps(row) + '\n'); stream.flush()
            print(json.dumps({k: row.get(k) for k in ('case_id', 'prediction', 'http_requests', 'error')}), flush=True)
            if row.get('error'): raise SystemExit(1)


if __name__ == '__main__': main()
