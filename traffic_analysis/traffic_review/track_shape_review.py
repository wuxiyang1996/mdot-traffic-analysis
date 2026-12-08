"""Use a target-time track anchor before classifying retrieved candidate crops."""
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
from .shape_review import SHAPES, TYPE_BY_SHAPE
from .transport import MeteredClient


def selected_points(points, center):
    nearby=[p for p in points if abs(p['session_time_s']-center)<=.6]
    chosen=[]
    for offset in (0,-.25,.35):
        eligible=[p for p in nearby if all(abs(p['session_time_s']-q['session_time_s'])>=.12 for q in chosen)]
        if eligible:chosen.append(min(eligible,key=lambda p:(abs(p['session_time_s']-center-offset),-p['detector_score'])))
    return sorted(chosen,key=lambda p:p['session_time_s'])


def support_type(answer):
    if answer['target_match']!='same_target':return 'unknown'
    return TYPE_BY_SHAPE[answer['shape']]


def retrieve(evidence):
    store=evidence.store;event=evidence.event;center=event['session_time_s']
    before=list(evidence.visible)
    candidate=next((c for c in evidence.tracks if c['automatic_association']),None)
    if candidate is None:candidate=next(iter(evidence.tracks),None)
    points=selected_points(store.tracks[candidate['track_id']],center) if candidate else []
    fallback_reason='no_candidate_track'
    if candidate is not None and len(points)<2:
        candidate=None;fallback_reason='insufficient_distinct_source_observations'
    if candidate is None:
        limit=store.session_durations[event['session']]
        offsets=[o for o in (-.25,0,.25,.5) if 0<=center+o<limit]
        evidence.sample_offsets(offsets)
        action='near_target_source_frames'
        meta={'candidate_track':None,'identity_verified':False,'fallback_reason':fallback_reason}
    else:
        pixels,source=store.frame(event['session'],center)
        box,geometry=store.track_box(candidate['track_id'],source['session_time_s'])
        marked=pixels.copy();left,top,right,bottom=[round(v) for v in box]
        cv2.rectangle(marked,(left,top),(right,bottom),(255,255,0),1)
        anchor=evidence._save(marked,dict(source,operation='target_time_with_candidate_box',
                                         candidate_track=candidate['track_id'],candidate_box_pixels=box,
                                         identity_verified=False,track_geometry=geometry))
        visible=[anchor]
        for point in points:
            pixels,source=store.frame(event['session'],point['session_time_s'])
            box,geometry=store.track_box(candidate['track_id'],source['session_time_s'])
            x1,y1,x2,y2=box
            px,py=max(10,(x2-x1)*.18),max(8,(y2-y1)*.18)
            left,top=max(0,math.floor(x1-px)),max(0,math.floor(y1-py))
            right,bottom=min(640,math.ceil(x2+px)),min(480,math.ceil(y2+py))
            crop=pixels[top:bottom,left:right].copy()
            if not crop.size:raise ValueError('Empty source crop')
            cv2.rectangle(crop,(round(x1-left),round(y1-top)),(round(x2-left),round(y2-top)),(255,255,0),1)
            scale=min(3,640/crop.shape[1],480/crop.shape[0])
            crop=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)),interpolation=cv2.INTER_CUBIC)
            visible.append(evidence._save(crop,dict(source,operation='bounded_candidate_track_crop',
                source_box_pixels=[left,top,right,bottom],candidate_box_pixels=box,
                candidate_track=candidate['track_id'],resize_scale=scale,
                identity_verified=False,track_geometry=geometry),mark=False))
        evidence.visible=visible;action='bounded_track_context'
        meta={'candidate_track':candidate['track_id'],'automatic_association':candidate['automatic_association'],
              'identity_verified':False,'maximum_source_offset_s':.6}
    evidence.trace.append({'action':action,'previous_ids':before,'returned_ids':list(evidence.visible),**meta})
    return action


def prompt(evidence,action):
    event=evidence.event
    if action=='bounded_track_context':
        description=('Image 1 is the FULL FRAME at the event time: the yellow cross is the target road position; '
                     'the cyan rectangle is an AUTOMATIC candidate vehicle box and can be wrong. '
                     'The remaining images are chronological crops of that candidate close to the event time. '
                     'First check that the boxed vehicle is the target vehicle at the yellow cross in image 1, '
                     'and the crops continue that same physical unit. Do not classify a neighbouring truck or a carried car.')
    else:
        description=('These are closely spaced full source frames around the target time. The yellow cross is a fixed road position. '
                     'Follow the physical unit there at the target time, not a neighbouring vehicle.')
    return (f"Target event at session {event['session_time_s']:.3f}s, original position {event['target_xy']}. "
            "Near traffic moves down and right. "+description+
            '\nViews in the supplied order: '+json.dumps(evidence.describe())+
            '\nDescribe the body form of the whole target unit, regardless of commercial use.\n'+
            '\n'.join(f'{k}: {v}' for k,v in SHAPES.items())+
            '\nReturn JSON with target_match (same_target, different_target, or unresolved) and shape. '
            'Use unresolved if target identity is unclear; no model confidence score is requested.')


def review(client,store,case,initial,output):
    started=time.perf_counter();before=len(client.http_attempts)
    evidence=EventEvidence(store,case['event_id'],output,case)
    row={k:case[k] for k in ('case_id','event_id','task')}
    row.update(backend='gemma',mode='shape_with_target_bound_context',
               direct_prediction=initial['prediction'],direct_shape=initial['shape'],
               prediction=None,prediction_is_validated=False,model_calls=0,calls=[])
    try:
        action=retrieve(evidence);question=prompt(evidence,action)
        schema={'type':'object','properties':{'target_match':{'type':'string','enum':['same_target','different_target','unresolved']},
                                            'shape':{'type':'string','enum':list(SHAPES)}},
                'required':['target_match','shape'],'additionalProperties':False}
        row['model_calls']=1;response=client.chat(question,evidence.paths(),max_tokens=96,schema=schema)
        choice=response['choices'][0]
        if choice['finish_reason']!='stop':raise ValueError('Incomplete source-context answer')
        answer=json.loads(choice['message']['content'])
        if answer.get('target_match') not in schema['properties']['target_match']['enum'] or answer.get('shape') not in SHAPES:
            raise ValueError('Invalid source-context answer')
        row.update(prediction=support_type(answer),observation=answer,
                   calls=[{'prompt':question,'prompt_sha256':hashlib.sha256(question.encode()).hexdigest(),
                           'response':response,'visible_ids':list(evidence.visible)}])
    except Exception as error:row.update(error=f'{type(error).__name__}: {error}',prediction=None)
    row.update(evidence=list(evidence.items.values()),tool_trace=evidence.trace,tool_calls=len(evidence.trace),
               http_requests=len(client.http_attempts)-before,http_attempts=client.http_attempts[before:],
               latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/short_v3/inputs.json'))
    p.add_argument('--shape-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--access-file',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());initial_config=json.loads((a.shape_run/'config.json').read_text())
    if initial_config['manifest_sha256']!=digest(a.manifest):raise ValueError('Shape run and source cases disagree')
    allowed=('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources','short_prompt','options')
    cases=[{k:c[k] for k in allowed if k in c} for c in manifest['cases'] if c['task']=='vehicle_class']
    initial={r['case_id']:r for r in [json.loads(s) for s in (a.shape_run/'results.jsonl').read_text().splitlines()]}
    if set(initial)!={c['case_id'] for c in cases} or any(r.get('error') for r in initial.values()):raise ValueError('Require complete original shape decisions')
    store=SourceStore(manifest['source_data']);directory=Path(__file__).parent
    files=[directory/n for n in ('track_shape_review.py','shape_review.py','evidence.py','transport.py','prepare.py')]+[directory.parent/'qwen_client.py']
    config={'backend':'gemma','benchmark_kind':'development','mode':'shape_with_target_bound_context',
            'requested_case_ids':[c['case_id'] for c in cases],'manifest_sha256':digest(a.manifest),
            'initial_shape_results_sha256':digest(a.shape_run/'results.jsonl'),
            'source_manifest_sha256':digest(store.data_dir/'source_events.json'),'track_bank_sha256':store.track_bank_sha256,
            'code_sha256':{str(f.relative_to(directory.parent)):digest(f) for f in files}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:raise ValueError('Preserve existing run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for f in files:
        dest=a.output/'source'/f.relative_to(directory.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    client=MeteredClient(access_file=a.access_file,qwen=False,timeout=180,audit_file=a.output/'http_journal.jsonl')
    result=a.output/'results.jsonl';done={json.loads(s)['case_id'] for s in result.read_text().splitlines()} if result.exists() else set()
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:continue
            row=review(client,store,case,initial[case['case_id']],a.output/'evidence'/case['case_id'])
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','observation','prediction','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
