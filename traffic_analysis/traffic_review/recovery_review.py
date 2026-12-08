"""Compare four frames with conditional extra frame groups for recovery proposals."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .evidence import SourceStore
from .prepare import digest
from .transport import MeteredClient


LABELS=['front_crossing','later_vehicle_part','reflection_or_background','unknown']
OFFSETS=[-.55,-.45,-.35,-.25,-.15,0.,.1,.2,.3,.4,.5,.55]
INITIAL=[0,5,8,11]
FOLLOWUP=[1,3,6,10]
TIEBREAK=[2,4,7,9]


def prepare(variants,output):
    if (output/'inputs.json').exists():raise ValueError('Preserve the frozen source packet')
    data=json.loads(variants.read_text());store=SourceStore('traffic_analysis/traffic_review_data')
    additional=[p for p in data['variants']['relax_dark'] if not p['reproduces_local_original_peak']]
    controls=[]
    for clip in ('005','010','020'):
        choices=[p for p in data['variants']['local_original'] if p['clip_id']==clip]
        controls += sorted(choices,key=lambda p:hashlib.sha256(p['candidate_id'].encode()).hexdigest())[:3]
    selected=sorted(additional+controls,key=lambda p:(p['clip_id'],p['clip_time_s'],p['gate_x']))
    assert len({p['candidate_id'] for p in selected})==len(selected)
    output.mkdir(parents=True,exist_ok=True);cases=[]
    for point in selected:
        clip=store.clips[point['clip_id']];folder=output/point['clip_id']/point['candidate_id']/'images'
        folder.mkdir(parents=True,exist_ok=True);frames=[];cards=[]
        x=point['gate_x'];left=max(80,min(x-110,260));top,right,bottom=140,left+240,430
        for i,offset in enumerate(OFFSETS):
            target=point['session_time_s']+offset
            pixels,meta=store.frame(clip['session'],target)
            if meta['clip_id'] in ('006','019','022','025'):raise ValueError('Reserved source exposure refused')
            view=pixels.copy()
            cv2.line(view,(125,300),(420,300),(0,180,0),1)
            cv2.drawMarker(view,(x,294),(0,160,255),cv2.MARKER_CROSS,13,1)
            text=f"v{i} t={meta['session_time_s']:.3f}s target={point['session_time_s']:.3f}s"
            cv2.putText(view,text,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,255,255),1,cv2.LINE_AA)
            path=folder/f'v{i:02d}.jpg';assert cv2.imwrite(str(path),view,[cv2.IMWRITE_JPEG_QUALITY,96])
            frames.append(dict(meta,id=f'v{i}',path=str(path.resolve()),sha256=digest(path)))
            crop=view[top:bottom,left:right].copy();header=np.zeros((24,240,3),np.uint8)
            cv2.putText(header,f"v{i} {meta['clip_time_s']:.3f}s",(4,17),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
            cards.append(np.concatenate([header,crop],axis=0))
        sheet=np.concatenate([np.concatenate(cards[i:i+4],axis=1) for i in (0,4,8)],axis=0)
        sheet_path=folder/'contact.jpg';assert cv2.imwrite(str(sheet_path),sheet,[cv2.IMWRITE_JPEG_QUALITY,96])
        case={'candidate_id':point['candidate_id'],'clip_id':point['clip_id'],'session':clip['session'],
              'clip_time_s':point['clip_time_s'],'session_time_s':point['session_time_s'],
              'target_xy':[x,294],'gate_y_px':300,'gate_x_extent':[125,420],
              'frames':frames,'initial_frame_indices':INITIAL,'contact_sheet':str(sheet_path.resolve()),
              'contact_sheet_sha256':digest(sheet_path),'contact_sheet_crop_xyxy':[left,top,right,bottom],
              'nearby_source_event_ids':point['nearby_source_event_ids']}
        cases.append(case)
        (folder.parent/'source_packet.json').write_text(json.dumps(case,indent=2)+'\n')
    manifest={'dataset_id':'recovery_relax_dark_development_v1','benchmark_kind':'development',
              'source_manifest_sha256':data['source_manifest_sha256'],'variants_sha256':digest(variants),
              'additional_proposals':len(additional),'original_peak_controls':len(controls),
              'source_only':True,'selection_labels_excluded_from_case_packets':True,
              'frames_per_case':12,'cases':cases}
    (output/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for clip in ('005','010','020'):
        packet={'clip_id':clip,'task':'Reference source candidate identity and front-crossing status; no candidate model answers.',
                'cases':[{k:v for k,v in c.items() if k!='nearby_source_event_ids'} for c in cases if c['clip_id']==clip]}
        (output/clip/'review_packet.json').write_text(json.dumps(packet,indent=2)+'\n')
    print(json.dumps({'cases':len(cases),'additional':len(additional),'controls':len(controls)}))


def ask_views(client,case,frames):
    for f in frames:
        if digest(Path(f['path']))!=f['sha256']:raise ValueError('Source image changed')
    question=f'''Inspect {len(frames)} chronological original source images. Vehicles on the near carriageway move down and right.
The orange cross marks a FIXED road position {case['target_xy']}, associated with a candidate at session time {case['session_time_s']:.3f}s. It is NOT a tracked vehicle.
The green counting segment is y=300, x=125..420. Follow the physical object producing the signal at the cross near the target time.
Does this candidate correspond to a distinct vehicle FRONT crossing the segment near the target time, or a later part/reflection?
front_crossing: the leading end of a real traffic unit crosses near the candidate time. This says nothing about whether another record already counted it.
later_vehicle_part: the target signal belongs to a trailer, roof/rear lights or carried cargo after its unit's front already passed. Cab, trailer and carried cars form one unit.
reflection_or_background: road glare, light beam or static feature, with no separate vehicle body at the target.
unknown: cannot bind the signal to a physical unit or distinguish these possibilities.
Do not infer a new vehicle merely because a bright patch moves or some vehicle is visible nearby. Trace its body through the images.
Available frame IDs/times: {json.dumps([{'id':f['id'],'session_time_s':f['session_time_s']} for f in frames])}
If front_crossing, select the visible frame nearest its FRONT reaching the green line; otherwise use none.
Return only JSON with label and front_frame_id.'''
    schema={'type':'object','properties':{'label':{'type':'string','enum':LABELS},
            'front_frame_id':{'type':'string','enum':['none']+[f['id'] for f in frames]}},
            'required':['label','front_frame_id'],'additionalProperties':False}
    response=client.chat(question,[f['path'] for f in frames],max_tokens=96,schema=schema)
    choice=response['choices'][0]
    if choice['finish_reason']!='stop':raise ValueError('Incomplete candidate decision')
    answer=json.loads(choice['message']['content'])
    if answer['label'] not in LABELS or answer['front_frame_id'] not in schema['properties']['front_frame_id']['enum']:raise ValueError('Invalid candidate decision')
    chosen=next((f for f in frames if f['id']==answer['front_frame_id']),None)
    answer['front_session_time_s']=chosen['session_time_s'] if chosen else None
    return answer,{'prompt':question,'response':response,'decision':answer,'visible_ids':[f['id'] for f in frames]}


def verified_answer(answers):
    first=answers[0]
    if first['label'] not in ('front_crossing','unknown'):return first
    if len(answers)>=2:
        a,b=answers[-2:]
        if (a['label']==b['label']=='front_crossing' and a['front_session_time_s'] is not None
                and b['front_session_time_s'] is not None and abs(a['front_session_time_s']-b['front_session_time_s'])<=.35):return b
    return {'label':'unknown','front_frame_id':'none','front_session_time_s':None}


def infer(manifest,output,access_file,mode,resume):
    data=json.loads(manifest.read_text());output.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_name('transport.py'),Path(__file__).parents[1]/'qwen_client.py']
    config={'backend':'gemma','mode':mode,'manifest_sha256':digest(manifest),
            'requested_candidate_ids':[c['candidate_id'] for c in data['cases']],
            'code_sha256':{str(p.relative_to(Path(__file__).parents[1])):digest(p) for p in files}}
    cf=output/'config.json'
    if cf.exists():
        if not resume or json.loads(cf.read_text())!=config:raise ValueError('Use fresh output or an exact resume')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for path in files:
        dest=output/'source'/path.relative_to(Path(__file__).parents[1]);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    client=MeteredClient(access_file=access_file,qwen=False,timeout=180,audit_file=output/'http_journal.jsonl')
    result=output/'results.jsonl'
    done={r['candidate_id'] for r in [json.loads(s) for s in result.read_text().splitlines()]} if result.exists() else set()
    with result.open('a') as stream:
        for case in data['cases']:
            if case['candidate_id'] in done:continue
            started=time.perf_counter();before=len(client.http_attempts)
            frames=[case['frames'][i] for i in INITIAL]
            row={'candidate_id':case['candidate_id'],'backend':'gemma','mode':mode,'prediction':None,
                 'prediction_is_validated':False,'model_calls':1,'frames':list(frames),'calls':[],
                 'tool_trace':[],'tool_calls':0}
            try:
                answer,call=ask_views(client,case,frames);row['calls'].append(call);answers=[answer]
                row['direct_prediction']=answer['label']
                if mode=='verified_frames' and answer['label'] in ('front_crossing','unknown'):
                    for indices in (FOLLOWUP,TIEBREAK):
                        next_frames=[case['frames'][i] for i in indices]
                        row['tool_trace'].append({'action':'retrieve_predecoded_source_frames','returned_ids':[f['id'] for f in next_frames]})
                        row['tool_calls']+=1;row['model_calls']+=1;row['frames']+=next_frames
                        observed,call=ask_views(client,case,next_frames);row['calls'].append(call);answers.append(observed)
                        if not (len(answers)==2 and answers[0]['label']=='unknown' and observed['label']=='front_crossing'):break
                    answer=verified_answer(answers)
                row.update(prediction=answer['label'],front_frame_id=answer['front_frame_id'])
                row['suggested_front_session_time_s']=answer['front_session_time_s']
            except Exception as failure:
                row['prediction']=None;row['error']=f'{type(failure).__name__}: {failure}'
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,latency_s=time.perf_counter()-started)
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('candidate_id','prediction','http_requests','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','infer']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/recovery_development_v1/variants.json'))
    p.add_argument('--access-file');p.add_argument('--mode',choices=['initial4','verified_frames']);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.manifest,a.output)
    else:
        if not a.access_file or not a.mode:p.error('Inference requires an access file and mode')
        infer(a.manifest,a.output,a.access_file,a.mode,a.resume)
