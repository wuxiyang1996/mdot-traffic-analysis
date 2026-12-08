"""Isolate event-status decisions from the later duplicate-parent search."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import SourceStore
from .prepare import digest
from .timeline import TimelineEvidence
from .transport import MeteredClient


def timeline_prompt(evidence,options,task='event_validity'):
    event = evidence.event
    x,y = event['target_xy']
    return ("Inspect twelve chronological source frames, supplied as four images with THREE panels each. "
        "Read the images in order and each image from TOP to BOTTOM. These are twelve times of the same camera, not twelve vehicles. "
        "Near traffic moves down and right. "
        f"The target event is at session t={event['session_time_s']:.3f}s (clip {event['clip_id']} local t={event['target_time_s']:.3f}s), "
        f"original image position ({x:g},{y:g}), lane {event['automatic_lane']}. "
        "The yellow cross marks a FIXED road position in each panel, not a tracked object. "
        "Follow the physical vehicle or feature at that position at target offset zero. "
        "For trucks and car carriers, cab, trailer, roof lights, and carried vehicles belong to one traffic unit. "+
        ("Classify the entire target traffic unit, not a carried vehicle or an isolated trailer part.\n" if task=='vehicle_class' else
         "Determine whether this target trigger represents a new vehicle front crossing or a later/false trigger.\n")+
        '\n'.join(f'{k}: {v}' for k,v in options.items()))


def decide(client,backend,prompt,paths,options):
    labels = list(options)
    if backend == 'jev':
        response = client.decide(prompt,paths,[f'{k}: {v}' for k,v in options.items()])
        label = labels[response['choice_index']]
    else:
        schema = {'type':'object','properties':{'label':{'type':'string','enum':labels}},
                  'required':['label'],'additionalProperties':False}
        response = client.chat(prompt+'\nReturn only JSON: {"label": "one option key"}.',paths,max_tokens=96,schema=schema)
        choice = response['choices'][0]
        if choice['finish_reason'] != 'stop': raise ValueError('Incomplete model decision')
        label = json.loads(choice['message']['content'])['label']
        if label not in labels: raise ValueError('Invalid event-status decision')
    return label,response


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/short_v3/inputs.json'))
    p.add_argument('--backend',choices=['gemma','jev','qwen'],required=True)
    p.add_argument('--mode',choices=['short','timeline'],required=True)
    p.add_argument('--task',choices=['event_validity','vehicle_class','all'],default='event_validity')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--access-file')
    p.add_argument('--case-id',action='append')
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.backend == 'gemma' and not a.access_file: p.error('Gemma requires its private access file')
    manifest = json.loads(a.manifest.read_text())
    cases = [c for c in manifest['cases'] if (a.task=='all' or c['task']==a.task) and (not a.case_id or c['case_id'] in a.case_id)]
    ids = [c['case_id'] for c in cases]
    if not ids or len(ids)!=len(set(ids)) or a.case_id and set(a.case_id)-set(ids): p.error('Invalid case selection')
    if any('/' in key or '\\' in key or key in ('.','..') for key in ids): p.error('Unsafe case identity')
    store = SourceStore(manifest['source_data'])
    client = MeteredClient(access_file=a.access_file,qwen=a.backend!='gemma',timeout=300)
    directory = Path(__file__).parent
    config = {'dataset_id':manifest['dataset_id'],'benchmark_kind':manifest['benchmark_kind'],'backend':a.backend,
        'mode':a.mode+'_status','requested_case_ids':ids,'manifest_sha256':digest(a.manifest),
        'source_manifest_sha256':digest(store.data_dir/'source_events.json'),'track_bank_sha256':store.track_bank_sha256,
        'code_sha256':{str(f.relative_to(directory.parent)):digest(f) for f in
            [directory/n for n in ('short_review.py','timeline.py','transport.py','evidence.py','prepare.py')]+[directory.parent/'qwen_client.py']}}
    a.output.mkdir(parents=True,exist_ok=True)
    cf = a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config: p.error('Preserve the existing run; choose a new output or exact resume')
    else: cf.write_text(json.dumps(config,indent=2)+'\n')
    result_file = a.output/'results.jsonl'
    done = {json.loads(line)['case_id'] for line in result_file.read_text().splitlines()} if result_file.exists() else set()
    with result_file.open('a') as stream:
        for case in cases:
            if case['case_id'] in done: continue
            started = time.perf_counter(); before = len(client.http_attempts); evidence = None
            row = {'case_id':case['case_id'],'event_id':case['event_id'],'task':case['task'],
                'backend':a.backend,'mode':config['mode'],'prediction':None,'same_vehicle_event_id':None,
                'prediction_is_validated':False,'model_calls':0,'calls':[],'tool_calls':0}
            try:
                evidence = TimelineEvidence(store,case['event_id'],a.output/'evidence'/case['case_id'],case,allow_video=a.mode=='timeline')
                if a.mode == 'timeline':
                    evidence.timeline()
                    prompt = timeline_prompt(evidence,case['options'],case['task'])
                else: prompt = case['short_prompt']
                row['model_calls'] = 1
                label,response = decide(client,a.backend,prompt,evidence.paths(),case['options'])
                row.update(prediction=label,calls=[{'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                    'options':case['options'],'response':response,'visible_ids':list(evidence.visible)}])
            except Exception as error:
                row['error'] = f'{type(error).__name__}: {error}'
            if evidence:
                row.update(tool_calls=len(evidence.trace),tool_trace=evidence.trace,evidence=list(evidence.items.values()),
                    candidate_events={key:event['event_id'] for key,event in evidence.neighbour_aliases.items()})
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','prediction','model_calls','http_requests','tool_calls','error')}),flush=True)
            if row.get('error'): raise SystemExit(1)


if __name__=='__main__': main()
