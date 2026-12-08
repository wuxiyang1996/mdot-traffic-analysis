"""Development experiment: inspect visible body evidence before assigning a type."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .transport import MeteredClient


STRUCTURES = ['passenger_body', 'pickup_bed', 'tractor_trailer', 'rigid_cargo_body',
              'car_carrier', 'van_body', 'lights_or_fragment', 'unresolved']


def schema(evidence, actions):
    properties = {
        'target_identity': {'type': 'string', 'enum': ['confirmed', 'uncertain']},
        'visible_structure': {'type': 'string', 'enum': STRUCTURES},
        'evidence_strength': {'type': 'string', 'enum': ['distinctive_structure', 'shape_only', 'insufficient']},
        'van_configuration': {'type': 'string', 'enum': ['passenger', 'cargo', 'unobservable', 'not_a_van']},
        'supporting_views': {'type': 'array', 'items': {'type': 'string', 'enum': list(evidence.visible)},
                             'maxItems': 4},
        'visible_detail': {'type': 'string', 'maxLength': 200},
        'next_action': {'type': 'string', 'enum': actions}}
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def classify(observation, items):
    support = observation['supporting_views']
    if any(key not in items for key in support): raise ValueError('Unseen evidence citation')
    sources = {items[key]['source_id'] for key in support}
    if (observation['target_identity'] != 'confirmed' or len(sources) < 2 or
            observation['evidence_strength'] != 'distinctive_structure'):
        return 'unknown'
    body = observation['visible_structure']
    if body in ('pickup_bed', 'tractor_trailer', 'rigid_cargo_body', 'car_carrier'):
        return 'truck'
    if body == 'passenger_body': return 'passenger_car'
    if body == 'van_body':
        return {'passenger': 'passenger_car', 'cargo': 'truck'}.get(observation['van_configuration'], 'unknown')
    return 'unknown'


def prompt(evidence, actions):
    event = evidence.event
    return f'''Inspect the visible vehicle BODY, not its likely class. Near traffic moves down and right.
The target is the physical unit at original position {event['target_xy']} at session time {event['session_time_s']:.3f}s.
The yellow cross is a FIXED ROAD MARKER, not a tracked vehicle. Follow that same unit through time.
A tractor and trailer or a car carrier and its cargo are ONE unit. A car carried on a truck is not the target passenger vehicle.
Detector track candidates may be wrong or switch identity. Confirm that a crop depicts the target using the full-frame anchor before trusting it.
Candidate boxes at target time: {json.dumps(evidence.tracks)}
The supplied images, in this order: {json.dumps(evidence.describe())}

Report observable evidence using the JSON schema. Do not guess hidden structures from headlights, size, color, lane or typical traffic.
passenger_body requires a visible enclosed car/SUV body, not merely paired lights or an indistinct silhouette.
pickup_bed requires a visible open cargo bed. tractor_trailer requires a visible cab with a connected trailer.
rigid_cargo_body requires visible truck cab/cargo structure. car_carrier requires a visible carrier frame.
van_body includes boxy enclosed vans and passenger minivans: report passenger configuration only if passenger-body windows/seating layout is visibly distinguishable; cargo only if an identifiable cargo body/panel layout is visible. If usage/configuration cannot be distinguished, say unobservable.
distinctive_structure means the class-specific structure itself is visible in at least TWO different source frames. Generic outline alone is shape_only. Lamps or isolated parts are insufficient.
List only supporting views where you can actually see that structure. visible_detail must describe pixels you see, not assert a guessed class.
If the current evidence is inadequate, choose the most useful available next_action. track:T1 etc retrieves a full-frame anchor and larger crops at favorable times for that candidate; earlier/later retrieves four original frames in that direction. Choose stop when the evidence is sufficient or no remaining tool can resolve it.
Available actions: {json.dumps(actions)}
Return only the JSON object.'''


def review(client, store, case, output, max_tools=2):
    started = time.perf_counter(); before = len(client.http_attempts)
    evidence = EventEvidence(store, case['event_id'], output, case)
    row = {k: case[k] for k in ('case_id', 'event_id', 'task')}
    row.update(backend='gemma', prediction=None, prediction_is_validated=False,
               mode='body_evidence_agent', calls=[], model_calls=0, tool_calls=0)
    used = set()
    try:
        for step in range(max_tools+1):
            actions = ['stop']
            if step < max_tools:
                actions += [a for a in ['earlier', 'later'] + ['track:'+t['alias'] for t in evidence.tracks] if a not in used]
            question = prompt(evidence, actions)
            row['model_calls'] += 1
            response = client.chat(question, evidence.paths(), max_tokens=420, schema=schema(evidence, actions))
            choice = response['choices'][0]
            if choice['finish_reason'] != 'stop': raise ValueError('Incomplete evidence observation')
            observation = json.loads(choice['message']['content'])
            for key, spec in schema(evidence, actions)['properties'].items():
                if key not in observation or ('enum' in spec and observation[key] not in spec['enum']):
                    raise ValueError('Invalid observation field: '+key)
            if any(k not in evidence.visible for k in observation['supporting_views']):
                raise ValueError('Observation cites unavailable evidence')
            label = classify(observation, evidence.items)
            row['calls'].append({'prompt_sha256': hashlib.sha256(question.encode()).hexdigest(),
                'prompt': question, 'response': response, 'observation': observation,
                'prediction': label, 'visible_ids': list(evidence.visible)})
            if step == 0: row['direct_prediction'] = label
            row['prediction'] = label
            action = observation['next_action']
            if action == 'stop': break
            used.add(action); evidence.execute(action)
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'
        row['prediction'] = None
    row.update(evidence=list(evidence.items.values()), tool_trace=evidence.trace, tool_calls=len(evidence.trace),
               http_attempts=client.http_attempts[before:], http_requests=len(client.http_attempts)-before,
               latency_s=time.perf_counter()-started, completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('traffic_analysis/traffic_review_data/short_v3/inputs.json'))
    p.add_argument('--access-file', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-tools', type=int, choices=[0,1,2], default=2)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(); manifest = json.loads(a.manifest.read_text())
    allowed = ('case_id', 'event_id', 'task', 'images', 'image_sha256', 'frame_times_s', 'frame_sources')
    cases = [{k: c[k] for k in allowed if k in c} for c in manifest['cases'] if c['task'] == 'vehicle_class']
    ids = [c['case_id'] for c in cases]
    if not ids or len(ids) != len(set(ids)) or any('/' in k or '\\' in k or k in ('.', '..') for k in ids):
        p.error('Invalid case identities')
    store = SourceStore(manifest['source_data'])
    files = [Path(__file__), Path(__file__).with_name('evidence.py'), Path(__file__).with_name('transport.py'),
             Path(__file__).parents[1]/'qwen_client.py']
    config = {'backend': 'gemma', 'mode': 'body_evidence_agent', 'max_tools': a.max_tools,
              'benchmark_kind': 'development', 'requested_case_ids': ids,
              'manifest_sha256': digest(a.manifest), 'source_manifest_sha256': digest(store.data_dir/'source_events.json'),
              'track_bank_sha256': store.track_bank_sha256,
              'code_sha256': {str(f.relative_to(Path(__file__).parents[1])): digest(f) for f in files}}
    a.output.mkdir(parents=True, exist_ok=True); cf = a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text()) != config: p.error('Select a new output or exact resume')
    else: cf.write_text(json.dumps(config, indent=2)+'\n')
    for f in files:
        dest = a.output/'source'/f.relative_to(Path(__file__).parents[1]); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.read_bytes())
    results = a.output/'results.jsonl'
    done = {json.loads(s)['case_id'] for s in results.read_text().splitlines()} if results.exists() else set()
    client = MeteredClient(access_file=a.access_file, qwen=False, timeout=180)
    with results.open('a') as stream:
        for case in cases:
            if case['case_id'] in done: continue
            row = review(client, store, case, a.output/'evidence'/case['case_id'], a.max_tools)
            stream.write(json.dumps(row)+'\n'); stream.flush()
            print(json.dumps({k: row.get(k) for k in ('case_id', 'direct_prediction', 'prediction', 'tool_calls', 'error')}), flush=True)
            if row.get('error'): raise SystemExit(1)


if __name__ == '__main__': main()
