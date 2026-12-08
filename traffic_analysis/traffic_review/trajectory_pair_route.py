"""Compare whole-event pair decisions after source-only anomaly routing."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_point_review import render
from .event_trajectory_audit import observations
from .evidence import SourceStore
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient

DATA=Path('traffic_analysis/traffic_review_data/trajectory_pair_route_v1')
RUNS=Path('traffic_analysis/traffic_review_runs')
CONDITIONS=('anchors','trajectory')
BACKENDS=('gemma','qwen','jev')
OPTIONS={'same_unit':'The two source event trajectories represent the SAME physical road-going vehicle unit.',
    'different_units':'The two source event trajectories represent DIFFERENT independently moving physical vehicle units.',
    'unknown':'The available evidence does not establish a reliable same-unit or different-unit association.'}


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def image(path,pixels,meta):
    path.parent.mkdir(parents=True,exist_ok=True)
    assert cv2.imwrite(str(path),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
    return dict(meta,path=str(path),sha256=digest(path),width=pixels.shape[1],height=pixels.shape[0])


def options(pair_id):
    return dict(sorted(OPTIONS.items(),key=lambda item:hashlib.sha256((pair_id+'|'+item[0]).encode()).hexdigest()))


def prompt(case,choices):
    text=('Decide whether WHOLE SOURCE EVENTS A and B represent the same physical traffic unit. '
        'Images 1-4 show each event at an earlier context time and its anchor time, labelled A or B. '
        'A cross is an approximate FIXED road coordinate; it does not track a vehicle. '
        'A source event can represent a vehicle even if its marked pixel lies on nearby pavement, a shadow, or reflected light. '
        'Use the actual passing body and its motion to associate the event, not exact-pixel membership. '
        'When images 5-6 are supplied, each contains three chronological native video crops for event A or B. '
        'Crops follow an AUTOMATIC detector box when available; otherwise they show a fixed road region at motion-observation times. '
        'Boxes and track IDs are proposals, not proof of physical identity; check for switches and neighbouring vehicles. '
        'A cab, trailer, carried load, and identifiable illumination from the same vehicle belong to one traffic unit. '
        'Adjacent or following vehicles remain different units. Similar lights and closeness alone do not prove identity. '
        'Choose unknown if an event cannot be linked to a physical unit or the relationship remains unclear. '
        'Do not decide which event to delete, classify vehicle type, or assume a previous model is correct.\n')
    for label,key in [('A','event_a'),('B','event_b')]:
        event=case[key+'_source']
        text+=f'Event {label}: t={event["session_time_s"]:.6f}s, approximate point {event["target_xy"]}.\n'
    return text+'\n'.join(f'{k}: {v}' for k,v in choices.items())


def evidence(store,pair,folder):
    anchors=[];strips=[]
    for name,key in [('A','event_a'),('B','event_b')]:
        event=store.events[pair[key]];target=event['target_xy']
        for role,offset in [('CONTEXT',-.3),('ANCHOR',0.)]:
            pixels,meta=store.frame(event['session'],max(0.,event['session_time_s']+offset))
            raw=image(folder/f'{name}_{role}_source.png',pixels,meta)
            title=f'EVENT {name} {role} t={meta["session_time_s"]:.3f}s'
            view=render(pixels,target,[0,0,640,480],title)
            anchors.append(image(folder/f'{name}_{role}.png',view,dict(operation='event_bound_full_frame',
                source_frame=raw,bound_event_id=event['event_id'],bound_event_name=name,bound_event_role=role,
                target_xy=target,title=title,header_height=24,source_box_pixels=[0,0,640,480])))
        panels=[];frames=[];selected=observations(event)
        if not selected:selected=[{'session_time_s':event['session_time_s'],'kind':'no_nearby_observation_context'}]
        for i,obs in enumerate(selected):
            if not 0<=obs['session_time_s']<store.session_durations[event['session']]:continue
            pixels,meta=store.frame(event['session'],obs['session_time_s'])
            raw=image(folder/f'{name}_trajectory_{i}_source.png',pixels,meta)
            box=obs.get('box_pixels')
            center=[(box[0]+box[2])/2,(box[1]+box[3])/2] if box else target
            left=min(480,max(0,round(center[0])-80));top=min(320,max(0,round(center[1])-80))
            region=[left,top,left+160,top+160];crop=pixels[top:top+160,left:left+160].copy()
            if box:
                cv2.rectangle(crop,(round(box[0]-left),round(box[1]-top)),(round(box[2]-left),round(box[3]-top)),(255,255,0),1)
            title=f'{name} {meta["session_time_s"]:.3f}s';header=np.zeros((24,160,3),np.uint8)
            cv2.putText(header,title,(3,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
            panels.append(np.concatenate([header,crop],axis=0))
            frames.append(dict(raw,automatic_observation=obs,source_box_pixels=region,title=title,
                crop_binding='automatic_box_center' if box else 'fixed_event_region',identity_verified=False))
        assert panels
        strips.append(image(folder/f'{name}_trajectory.png',np.concatenate(panels,axis=1),
            {'operation':'native_trajectory_strip','bound_event_id':event['event_id'],'bound_event_name':name,
             'source_frames':frames,'panel_width':160,'header_height':24,'identity_verified':False,'resize_applied':False}))
    return anchors,strips


def prepare():
    if DATA.exists():raise ValueError('Preserve existing experiment')
    prior=read(Path('traffic_analysis/traffic_review_data/negative_confirmation_v1/inputs.json'))['cohorts']
    prior['v7']={'point_run':str(RUNS/'presence_holdout_point_v7'),
        'source_data':'traffic_analysis/traffic_review_data/live_holdout_v7/review',
        'parent_ledger':str(RUNS/'presence_holdout_qwen_combined_v7/accounting')}
    cohorts={};cases=[]
    for name,spec in prior.items():
        data=Path(spec['source_data']);store=SourceStore(data);run=Path(spec['point_run']);raw=rows(run/'results.jsonl')
        ledger=Path(spec['parent_ledger']);graph=read(ledger/'identity_graph.json');cfg=read(ledger/'config.json')
        assert {r['event_id'] for r in raw}==set(store.events)
        groups={key:g['canonical_event_id'] for g in graph['components'] for key in g['members']}
        for key in store.events:groups.setdefault(key,key)
        merged={key for g in graph['components'] for key in g['members']};routing=[];pairs={}
        for row in raw:
            if row.get('error') or row['prediction']!='nonvehicle':continue
            key=row['event_id'];event=store.events[key]
            if key in merged:routing.append({'event_id':key,'status':'already_in_accepted_parent_group','pairs':[]});continue
            by_group={}
            for other in event['nearby_event_ids'][:6]:
                neighbour=store.events[other]
                if neighbour['session']!=event['session'] or abs(neighbour['session_time_s']-event['session_time_s'])>3:continue
                by_group.setdefault(groups[other],[]).append(other)
            pair_ids=[]
            for root,partners in sorted(by_group.items()):
                other=min(partners,key=lambda p:(abs(store.events[p]['session_time_s']-event['session_time_s']),p))
                a,b=sorted((key,other));identity='pair_'+hashlib.sha256('|'.join((a,b)).encode()).hexdigest()[:12]
                pairs.setdefault(identity,{'pair_id':identity,'event_a':a,'event_b':b,'dataset':name})
                pair_ids.append(identity)
            routing.append({'event_id':key,'status':'routed' if pair_ids else 'no_nearby_candidate_retain_event','pairs':pair_ids})
        for pair in sorted(pairs.values(),key=lambda p:p['pair_id']):
            anchors,strips=evidence(store,pair,DATA/'evidence'/pair['pair_id'])
            sources={k+'_source':{field:store.events[pair[k]][field] for field in ('session_time_s','target_xy','source_evidence')}
                for k in ('event_a','event_b')}
            cases.append(dict(pair,case_id=pair['pair_id'],**sources,anchors=anchors,trajectory_strips=strips))
        cohorts[name]={'source_data':str(data),'source_manifest_sha256':digest(data/'source_events.json'),
            'track_bank_sha256':store.track_bank_sha256,'parent_ledger':str(ledger),'parent_graph_sha256':digest(ledger/'identity_graph.json'),
            'parent_pair_run':cfg['source_pair_run'],'parent_pair_results_sha256':cfg['pair_results_sha256'],
            'point_run':str(run),'point_results_sha256':digest(run/'results.jsonl'),'source_events':len(raw),
            'routing':routing,'candidate_pairs':len(pairs)}
    code=Path(__file__).parent
    files=[code/n for n in ('trajectory_pair_route.py','anchor_point_review.py','event_trajectory_audit.py',
        'evidence.py','prepare.py','short_review.py','transport.py','pair_accounting.py','export.py','fuse_validated_candidates.py')]+[code.parent/'qwen_client.py']
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_reuse_whole_event_canonical_link_route',
        'cohorts':cohorts,'cases':cases,'source_events':sum(c['source_events'] for c in cohorts.values()),
        'selection':'Unmerged successful initial JEV nonvehicle proposals; existing source nearby IDs within three seconds, at most one closest source representative per accepted parent component. No partner means retain the event.',
        'reference_labels_loaded':False,'prior_results_known_to_designer':True,'independent_validation':False,
        'backends':list(BACKENDS),'conditions':list(CONDITIONS),'options':OPTIONS,'planned_http_operations':len(cases)*6,
        'new_false_event_deletions_permitted':False,'type_changes_permitted':False,
        'candidate_policy':'Preserve accepted parent groups. Add a canonical same-unit relation only when both anchor and trajectory decisions agree same_unit, subject to existing graph contradictions and time limits. Never delete an unpaired event.',
        'comparison':'Same cases, prompt and choice order across views/backends. Evaluate anchor alone, trajectory alone and conditional dual-view agreement. New views are not independent model proof.',
        'code_sha256':{str(p.relative_to(code.parent)):digest(p) for p in files}}
    save(DATA/'inputs.json',manifest)
    for p in files:
        target=DATA/'source'/p.relative_to(code.parent);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    print(json.dumps({'source_events':manifest['source_events'],'pairs':len(cases),'planned_http_operations':manifest['planned_http_operations'],
        'cohort_pairs':{k:v['candidate_pairs'] for k,v in cohorts.items()}}))


def run(args):
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    for relative,sha in manifest['code_sha256'].items():assert digest(code.parent/relative)==sha
    config={'backend':args.backend,'condition':args.condition,'manifest_sha256':digest(DATA/'inputs.json'),
        'requested_case_ids':[r['case_id'] for r in manifest['cases']],'code_sha256':manifest['code_sha256'],
        'benchmark_kind':'development_reuse'}
    output=args.output;output.mkdir(parents=True,exist_ok=True);cf=output/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=config:raise ValueError('Require exact resume or a new output')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for relative in config['code_sha256']:
        path=output/'source'/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((DATA/'source'/relative).read_bytes())
    journal=output/'http_journal.jsonl';journal.touch(exist_ok=True)
    client=MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300,audit_file=journal)
    path=output/'results.jsonl';previous=rows(path) if path.exists() else [];done={r['case_id'] for r in previous};assert len(done)==len(previous)
    with path.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            start=time.perf_counter();before=len(client.http_attempts)
            row={k:case[k] for k in ('case_id','pair_id','event_a','event_b','dataset')}
            row.update(backend=args.backend,condition=args.condition,prediction=None,prediction_is_validated=False,
                started_utc=datetime.now(timezone.utc).isoformat(),model_calls=0,tool_calls=0,tool_trace=[],evidence=[],calls=[])
            try:
                images=case['anchors']+(case['trajectory_strips'] if args.condition=='trajectory' else [])
                for frame in images:assert digest(Path(frame['path']))==frame['sha256']
                row['evidence']=[dict(frame,id=f'v{i}') for i,frame in enumerate(images)]
                if args.condition=='trajectory':
                    row['tool_calls']=2;row['tool_trace']=[{'action':'retrieve_event_trajectory_crops','status':'complete',
                        'event_id':f['bound_event_id'],'source_ids':[s['source_id'] for s in f['source_frames']],
                        'identity_verified':False} for f in case['trajectory_strips']]
                choices=options(case['pair_id']);text=prompt(case,choices);row['model_calls']=1
                label,response=decide(client,args.backend,text,[f['path'] for f in images],choices)
                row.update(prediction=label,calls=[{'prompt':text,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'options':choices,'visible_ids':[f'v{i}' for i in range(len(images))],'response':response}])
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('pair_id','prediction','http_requests','error')}),flush=True)
            if row.get('error'):raise SystemExit('Recorded error; inspect before continuing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--backend',choices=BACKENDS);p.add_argument('--condition',choices=CONDITIONS)
    p.add_argument('--output',type=Path);p.add_argument('--access-file');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    else:
        if not a.backend or not a.condition or not a.output or a.backend=='gemma' and not a.access_file:p.error('Missing run options')
        run(a)
