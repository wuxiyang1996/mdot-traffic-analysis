"""Matched identity review on saved anchors or newly retrieved road-region bridges."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .evidence import SourceStore
from .pair_review import ordered_options
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient


ROOT=Path('traffic_analysis')
DATA=ROOT/'traffic_review_data/bridge_identity_v1'
RUNS=ROOT/'traffic_review_runs'
SOURCES={
    'astra':('astra_holdout_pair_accounting_v1','traffic_analysis/traffic_review_data'),
    'confirmation':('astra_confirmation_pair_accounting_v2','traffic_analysis/traffic_review_data'),
    'live_v3':('live_pair_accounting_v3','traffic_analysis/traffic_review_data/live_holdout_v3/review'),
    'live_v4':('whole_unit_holdout_pair_accounting_v4','traffic_analysis/traffic_review_data/live_holdout_v4/review')}
ROI=(100,140,460,440)


def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]


def prepare():
    if DATA.exists():raise ValueError('Preserve the existing selection')
    groups={};cases=[]
    for name,(ledger_path,data_path) in SOURCES.items():
        ledger=RUNS/ledger_path;config=read(ledger/'config.json');run=Path(config['source_pair_run'])
        graph=read(ledger/'identity_graph.json');source=Path(data_path)
        assert config['source_manifest_sha256']==digest(source/'source_events.json')
        accepted={p for c in graph['components'] for p in c['supporting_pair_ids']}
        selected=[r for r in rows(run/'results.jsonl') if r['prediction']=='same_unit']
        groups[name]={'source_data':data_path,'pair_run':str(run),'pair_ledger':str(ledger),
            'source_manifest_sha256':config['source_manifest_sha256'],'track_bank_sha256':config['track_bank_sha256'],
            'pair_results_sha256':digest(run/'results.jsonl'),'pair_graph_sha256':digest(ledger/'identity_graph.json'),
            'accepted_supporting_pair_ids':sorted(accepted)}
        for row in selected:
            assert not row.get('error') and row['calls'][-1]['stage']=='verification'
            by_id={v['id']:v for v in row['evidence']}
            images=[by_id[k] for k in row['calls'][-1]['visible_ids']]
            assert len(images)==4
            for f in images:assert digest(Path(f['path']))==f['sha256']
            cases.append({'case_id':name+'__'+row['pair_id'],'dataset':name,'pair_id':row['pair_id'],
                'event_a':row['event_a'],'event_b':row['event_b'],'saved_anchors':images,
                'applied_component_support':row['pair_id'] in accepted})
    DATA.mkdir(parents=True)
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'benchmark_kind':'development_reuse',
        'selection':'All final same_unit pairs from four retained comparisons. Applied-component edges are the prospective route; edges in rejected components are additional diagnostic controls.',
        'policy_scope':'Review every support edge of an already structurally accepted component. Retain the whole component only if all reviewed support edges return same_unit. Do not activate previously rejected components.',
        'conditions':['saved_anchors','bridge_roi'],'backends':['gemma','qwen','jev'],
        'maximum_new_calls_per_pair_per_condition':1,'roi_xyxy':list(ROI),'reference_labels_loaded':False,
        'timing_rule':'Anchor times plus one-third and two-thirds bridge points for gaps >=0.45s; otherwise two anchors and 0.3s outside context within the session.',
        'datasets':groups,'cases':cases,'code_sha256':digest(Path(__file__))}
    (DATA/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'cases':len(cases),'applied_edges':sum(c['applied_component_support'] for c in cases),
                      'planned_http_requests':len(cases)*6}))


def source_times(a,b,duration):
    if a['session']!=b['session']:raise ValueError('Cross-session pair')
    first,last=sorted([a['session_time_s'],b['session_time_s']]);gap=last-first
    if gap>3.001:raise ValueError('Pair outside the frozen three-second window')
    if gap>=.45:times=[first,first+gap/3,first+gap*2/3,last]
    else:times=[max(0.,first-.3),first,last,min(duration-.04,last+.3)]
    if len(set(times))!=4:raise ValueError('Four distinct source times unavailable')
    return sorted(times)


def retrieve(store,case,output):
    a,b=(store.events[case[k]] for k in ('event_a','event_b'))
    times=source_times(a,b,store.session_durations[a['session']]);result=[]
    output.mkdir(parents=True,exist_ok=True)
    for i,t in enumerate(times):
        pixels,meta=store.frame(a['session'],t)
        if pixels.shape[:2]!=(480,640):raise ValueError('Unexpected camera geometry')
        names=[]
        for name,event,color in [('A',a,(0,255,255)),('B',b,(255,255,0))]:
            if abs(t-event['session_time_s'])<.0001:
                names.append(name)
                cv2.drawMarker(pixels,tuple(round(x) for x in event['target_xy']),color,cv2.MARKER_CROSS,14,1)
        x1,y1,x2,y2=ROI;view=pixels[y1:y2,x1:x2].copy()
        role='ANCHOR '+','.join(names) if names else 'BRIDGE / CONTEXT'
        # Place text outside the source pixels; no synthetic detail or tracking.
        import numpy as np
        header=np.zeros((28,view.shape[1],3),dtype=np.uint8)
        cv2.putText(header,f'{role}  {meta["session_time_s"]:.3f}s',(4,19),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
        image=np.concatenate([header,view],axis=0);path=output/f'v{i}.jpg'
        if not cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,96]):raise IOError('Cannot save actual source bridge')
        result.append(dict(meta,id=f'v{i}',path=str(path),sha256=digest(path),
            operation='pair_bridge_road_region',bound_event_names=names,bound_event_role=role,
            source_box_pixels=list(ROI),header_height_px=28,width=image.shape[1],height=image.shape[0],
            identity_verified=False))
    if len({f['source_id'] for f in result})!=4:raise ValueError('Repeated decoded source frames')
    return result


def prompt(store,case,images,options):
    events={name:{'time_s':store.events[case[k]]['session_time_s'],'original_xy':store.events[case[k]]['target_xy']}
            for name,k in [('A','event_a'),('B','event_b')]}
    views=[{'time_s':f['session_time_s'],'role':f.get('bound_event_role'),
            'event':f.get('bound_event_names',f.get('bound_event_name')),
            'original_region':f.get('source_box_pixels',[0,0,640,480])} for f in images]
    return ('Identify each target at its own ANCHOR time and cross. Follow its body through these chronological source views. '
        'A cross is a fixed road position, not a tracker. Near traffic moves down and right. '
        'Check whether the vehicle later at B is separately visible while the vehicle at A passes; similar body type or lights do not establish identity. '
        'A tractor and trailer, or a carrier and its carried cars, are one traffic unit. '
        'Two independently moving vehicles are different units. If the targets or their continuity are unclear, use unknown. '
        'Return the relationship of the two marked targets, not their vehicle class.\n'
        'Targets: '+json.dumps(events)+'\nViews: '+json.dumps(views)+'\n'+
        '\n'.join(f'{k}: {v}' for k,v in options.items()))


def run(args):
    manifest=read(DATA/'inputs.json')
    assert digest(Path(__file__))==manifest['code_sha256']
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    code=Path(__file__).parent
    files=[code/n for n in ('bridge_identity_review.py','evidence.py','pair_review.py','short_review.py','prepare.py','transport.py')]+[code.parent/'qwen_client.py']
    config={'backend':args.backend,'condition':args.condition,'benchmark_kind':'development_reuse',
        'requested_case_ids':[c['case_id'] for c in manifest['cases']],'manifest_sha256':digest(DATA/'inputs.json'),
        'code_sha256':{str(f.relative_to(code.parent)):digest(f) for f in files}}
    cf=output/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=config:raise ValueError('Preserve run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for f in files:
        dest=output/'source'/f.relative_to(code.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    stores={}
    for name,group in manifest['datasets'].items():
        stores[name]=SourceStore(group['source_data'])
        assert digest(Path(group['source_data'])/'source_events.json')==group['source_manifest_sha256']
        assert stores[name].track_bank_sha256==group['track_bank_sha256']
    client=MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300,audit_file=output/'http_journal.jsonl')
    result=output/'results.jsonl';done={r['case_id'] for r in rows(result)} if result.exists() else set()
    with result.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            start=time.perf_counter();before=len(client.http_attempts);images=[];text=None
            row={k:case[k] for k in ('case_id','dataset','pair_id','event_a','event_b','applied_component_support')}
            row.update(prediction=None,model_calls=0,tool_calls=0,tool_trace=[],calls=[],prediction_is_validated=False)
            try:
                store=stores[case['dataset']]
                if args.condition=='bridge_roi':
                    images=retrieve(store,case,output/'evidence'/case['case_id'])
                    row.update(tool_calls=1,tool_trace=[{'action':'retrieve_pair_bridge_road_region',
                        'source_ids':[i['source_id'] for i in images],'roi_xyxy':list(ROI),'identity_verified':False}])
                else:
                    images=case['saved_anchors']
                    for frame in images:assert digest(Path(frame['path']))==frame['sha256']
                options=ordered_options(case['pair_id']);text=prompt(store,case,images,options);row['model_calls']=1
                label,response=decide(client,args.backend,text,[f['path'] for f in images],options)
                row.update(prediction=label,calls=[{'prompt':text,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'options':options,'response':response}])
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row.update(evidence=images,http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                       latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','prediction','http_requests','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--backend',choices=['gemma','qwen','jev']);p.add_argument('--condition',choices=['saved_anchors','bridge_roi'])
    p.add_argument('--access-file');p.add_argument('--output',type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    else:
        if not a.backend or not a.condition or not a.output or a.backend=='gemma' and not a.access_file:p.error('Backend, condition, output, and private Gemma access when needed are required')
        run(a)
