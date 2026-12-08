"""Narrow evidence-sufficiency check with conditional source retrieval."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient


GATES = ['usable_body', 'van_configuration_unresolved', 'body_obscured', 'identity_unresolved']


def gate_prompt(evidence, actions):
    e = evidence.event
    return f'''Four source views show a vehicle event. Near traffic moves down and right.
Target: session time {e['session_time_s']:.3f}s, original image position {e['target_xy']}. The yellow cross is a fixed road marker, not a moving target.
Follow the vehicle at that position and time. A truck cab, its trailer and any carried vehicles are one unit.
Image order and actual times: {json.dumps(evidence.describe())}
Check ONLY whether the visual evidence permits distinguishing passenger car/SUV/passenger minivan from pickup/truck. Select one:
usable_body: enough of the target body is visible to tell these classes apart. A normal visible car roof/hood/enclosed body is sufficient; fine make/model or license-plate detail is unnecessary.
van_configuration_unresolved: an enclosed van is visible, but its passenger versus cargo configuration cannot be distinguished. Do not infer usage from a white body or headlights.
body_obscured: glare, darkness or occlusion leaves only lamps, reflection, silhouette or an isolated body fragment; the distinguishing body is not visible.
identity_unresolved: the target cannot be followed consistently, or the cropped track may depict another vehicle.
Do not use headlights, generic size or lane alone to choose usable_body. Conversely, low resolution alone does not imply body_obscured when the body form is visible.
Automatic candidate tracks (not verified identities): {json.dumps(evidence.tracks)}
If evidence is unresolved, choose the most useful next action from {json.dumps(actions)}.
track:T1 etc shows a full-frame target anchor plus larger candidate crops at favorable times; confirm that the crop and target are the same physical unit. earlier/later retrieves earlier/later original frames. stop means enough evidence, or no remaining action would help.
Return only JSON with decision and action.'''


def new_type_prompt(evidence, options):
    e = evidence.event
    return (f"Inspect these chronological source views from a nighttime freeway camera. Near traffic moves down and right. "
            f"The target event is at session time {e['session_time_s']:.3f}s, original position {e['target_xy']}. "
            "The yellow cross is a fixed road marker, not a tracked object. Follow that target through time. "
            "Cab, trailer and carried vehicles are one truck. Candidate crops may be incorrectly associated; use the full-frame anchor to check identity. "
            f"Current views: {json.dumps(evidence.describe())}\nClassify the target vehicle body.\n"+
            '\n'.join(f'{k}: {v}' for k,v in options.items()))


def review(client, store, case, output, max_tools=2):
    started = time.perf_counter(); before = len(client.http_attempts)
    evidence = EventEvidence(store, case['event_id'], output, case)
    row = {k: case[k] for k in ('case_id', 'event_id', 'task')}
    row.update(backend='gemma', mode='evidence_gate', prediction=None, prediction_is_validated=False,
               model_calls=0, calls=[], tool_calls=0)
    used = set()
    try:
        row['model_calls'] += 1
        label, response = decide(client, 'gemma', case['short_prompt'], evidence.paths(), case['options'])
        row.update(direct_prediction=label)
        row['calls'].append({'stage':'direct_type', 'prompt_sha256':hashlib.sha256(case['short_prompt'].encode()).hexdigest(),
                             'response':response, 'visible_ids':list(evidence.visible)})
        for step in range(max_tools+1):
            actions = ['stop']
            if step < max_tools:
                actions += [a for a in ['earlier','later']+['track:'+t['alias'] for t in evidence.tracks] if a not in used]
            question = gate_prompt(evidence, actions)
            schema = {'type':'object','properties':{'decision':{'type':'string','enum':GATES},
                     'action':{'type':'string','enum':actions}},'required':['decision','action'],'additionalProperties':False}
            row['model_calls'] += 1
            response = client.chat(question, evidence.paths(), max_tokens=96, schema=schema)
            choice = response['choices'][0]
            if choice['finish_reason'] != 'stop': raise ValueError('Incomplete gate decision')
            answer = json.loads(choice['message']['content'])
            if answer['decision'] not in GATES or answer['action'] not in actions: raise ValueError('Invalid gate choice')
            row['calls'].append({'stage':'gate', 'prompt':question, 'response':response,
                                'gate_decision':answer, 'visible_ids':list(evidence.visible)})
            if step == 0:
                row['gated_prediction'] = label if answer['decision']=='usable_body' else 'unknown'
            if answer['decision']=='usable_body':
                if used:
                    question = new_type_prompt(evidence, case['options']); row['model_calls'] += 1
                    label, response = decide(client,'gemma',question,evidence.paths(),case['options'])
                    row['calls'].append({'stage':'retrieved_type', 'prompt':question, 'response':response,
                                        'visible_ids':list(evidence.visible)})
                row['prediction'] = label; break
            row['prediction'] = 'unknown'
            if answer['action']=='stop': break
            used.add(answer['action']); evidence.execute(answer['action'])
    except Exception as failure:
        row.update(error=f'{type(failure).__name__}: {failure}', prediction=None)
    row.update(tool_calls=len(evidence.trace), tool_trace=evidence.trace, evidence=list(evidence.items.values()),
               http_requests=len(client.http_attempts)-before, http_attempts=client.http_attempts[before:],
               latency_s=time.perf_counter()-started, completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/short_v3/inputs.json'))
    p.add_argument('--access-file',required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-tools',type=int,choices=[0,1,2],default=2);p.add_argument('--resume',action='store_true')
    a=p.parse_args(); manifest=json.loads(a.manifest.read_text())
    allowed=('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources','short_prompt','options')
    cases=[{k:c[k] for k in allowed if k in c} for c in manifest['cases'] if c['task']=='vehicle_class']
    ids=[c['case_id'] for c in cases]
    if not ids or len(ids)!=len(set(ids)) or any('/' in k or '\\' in k or k in ('.','..') for k in ids):p.error('Invalid case IDs')
    store=SourceStore(manifest['source_data'])
    files=[Path(__file__),*[Path(__file__).with_name(n) for n in ('evidence.py','short_review.py','transport.py')],
           Path(__file__).parents[1]/'qwen_client.py']
    config={'backend':'gemma','mode':'evidence_gate','benchmark_kind':manifest['benchmark_kind'],
            'requested_case_ids':ids,'max_tools':a.max_tools,'manifest_sha256':digest(a.manifest),
            'source_manifest_sha256':digest(store.data_dir/'source_events.json'),'track_bank_sha256':store.track_bank_sha256,
            'code_sha256':{str(f.relative_to(Path(__file__).parents[1])):digest(f) for f in files}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:p.error('Select fresh output or exact resume')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for f in files:
        dest=a.output/'source'/f.relative_to(Path(__file__).parents[1]);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    result=a.output/'results.jsonl'
    done={json.loads(s)['case_id'] for s in result.read_text().splitlines()} if result.exists() else set()
    client=MeteredClient(access_file=a.access_file,qwen=False,timeout=180)
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:continue
            row=review(client,store,case,a.output/'evidence'/case['case_id'],a.max_tools)
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','direct_prediction','gated_prediction','prediction','tool_calls','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
