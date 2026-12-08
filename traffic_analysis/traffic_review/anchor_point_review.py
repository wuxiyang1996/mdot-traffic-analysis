"""Paired source-point review: exact frame alone versus an actual local crop."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .prepare import digest
from .short_review import decide
from .transport import MeteredClient
from .type_taxonomy import EXTENDED_OPTIONS

DATA=Path('traffic_analysis/traffic_review_data/anchor_point_v1')
PARENT=Path('traffic_analysis/traffic_review_data/anchor_holdout_v6/anchor_inputs/inputs.json')
CONDITIONS=('full_anchor','anchor_crop')
BACKENDS=('gemma','qwen','jev')
OPTIONS={**{k:v for k,v in EXTENDED_OPTIONS.items() if k!='unknown'},
    'vehicle_unknown':'A physical vehicle occupies the marked point, but its body type or van use is unclear.',
    'nonvehicle':'The marked point is on road, a reflection, shadow or background, outside any physical vehicle.',
    'unresolved':'It is unclear whether the marked point belongs to a physical vehicle.'}
CROP_SIDE=160
HEADER=24


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def ordered_options(key):
    return dict(sorted(OPTIONS.items(),key=lambda item:hashlib.sha256((key+'|'+item[0]).encode()).hexdigest()))


def render(pixels,target,region,title):
    """Crop actual pixels and point to them without covering the center 5x5 area."""
    x,y=(round(v) for v in target);x1,y1,x2,y2=region
    h,w=pixels.shape[:2]
    if pixels.dtype!=np.uint8 or not 0<=x1<=x<x2<=w or not 0<=y1<=y<y2<=h:
        raise ValueError('Point must lie inside an actual source region')
    view=pixels[y1:y2,x1:x2].copy();cx,cy=x-x1,y-y1
    for a,b in [((-10,0),(-3,0)),((3,0),(10,0)),((0,-10),(0,-3)),((0,3),(0,10))]:
        cv2.line(view,(cx+a[0],cy+a[1]),(cx+b[0],cy+b[1]),(0,255,255),1,cv2.LINE_8)
    header=np.zeros((HEADER,x2-x1,3),dtype=np.uint8)
    cv2.putText(header,title,(3,17),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
    return np.concatenate([header,view],axis=0)


def crop_region(shape,target):
    h,w=shape[:2];x,y=(round(v) for v in target)
    if min(h,w)<CROP_SIDE or not 0<=x<w or not 0<=y<h:raise ValueError('Invalid source point')
    x1=min(max(0,x-CROP_SIDE//2),w-CROP_SIDE)
    y1=min(max(0,y-CROP_SIDE//2),h-CROP_SIDE)
    return [x1,y1,x1+CROP_SIDE,y1+CROP_SIDE]


def retrieve(case,condition,output):
    frame=case['source_frame'];path=Path(frame['path'])
    if digest(path)!=frame['sha256']:raise ValueError('Source frame changed')
    pixels=cv2.imread(str(path));assert pixels.shape==(480,640,3)
    output.mkdir(parents=True,exist_ok=True)
    views=[([0,0,640,480],'FULL ANCHOR')]
    if condition=='anchor_crop':views.append((crop_region(pixels.shape,case['target_xy']),'SAME FRAME CROP'))
    result=[]
    for i,(region,title) in enumerate(views):
        rendered=render(pixels,case['target_xy'],region,title)
        file=output/f'v{i}.png'
        if not cv2.imwrite(str(file),rendered,[cv2.IMWRITE_PNG_COMPRESSION,3]):raise IOError('Cannot save point evidence')
        result.append(dict(frame,path=str(file),sha256=digest(file),id=f'v{i}',source_box_pixels=region,
            operation='actual_point_crop' if i else 'exact_frame_point_marker',header_height_px=HEADER,
            target_xy=case['target_xy'],target_display_xy=[round(case['target_xy'][0])-region[0],round(case['target_xy'][1])-region[1]+HEADER],
            unannotated_source_path=frame['path'],unannotated_source_sha256=frame['sha256'],
            resize_applied=False,width=rendered.shape[1],height=rendered.shape[0]))
    return result


def prompt(case,options):
    return ('What occupies the exact CENTER of the yellow broken cross in this source frame? '
        'The center pixels are uncovered. Judge that point now, not a nearby vehicle or one that reaches the point later. '
        'A headlamp physically attached to a vehicle is vehicle; its reflection on pavement is not. '
        'If a second image is supplied, it is a native local crop of this SAME frame and SAME point, not a later time. '
        'For a physical vehicle, classify the whole traffic unit containing that point; cab, trailer and carried cars form one unit. '
        'Use vehicle_unknown when a vehicle is visible but type or van use cannot be determined. '
        'Use unresolved when physical presence at the point itself is unclear.\n'
        f'Actual source time {case["source_frame"]["session_time_s"]:.6f}s; original point {case["target_xy"]}.\n'+
        '\n'.join(f'{key}: {value}' for key,value in options.items()))


def prepare():
    if DATA.exists():raise ValueError('Preserve the existing experiment')
    parent=read(PARENT);cases=[]
    for row in parent['cases']:
        assert digest(Path(row['source_frame']['path']))==row['source_frame']['sha256']
        cases.append({**row,'case_id':'point_'+row['event_id'].replace(':','_')})
    code=Path(__file__).parent
    files=[code/n for n in ('anchor_point_review.py','short_review.py','transport.py','prepare.py','type_taxonomy.py')]+[code.parent/'qwen_client.py']
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'benchmark_kind':'development_reuse',
        'selection':'All 58 source anchors from the completed v6 acquisition, without selecting by reference or model outcome.',
        'selection_reads_reference_labels':False,'prior_results_known_to_experiment_designer':True,
        'parent_manifest':str(PARENT),'parent_manifest_sha256':digest(PARENT),
        'source_data':parent['source_data'],'source_manifest_sha256':parent['source_manifest_sha256'],
        'cases':cases,'conditions':list(CONDITIONS),'backends':list(BACKENDS),'primary_condition':'anchor_crop',
        'crop_side_px':CROP_SIDE,'options':OPTIONS,'maximum_operations_per_case_condition_backend':1,
        'planned_model_operations':len(cases)*len(CONDITIONS)*len(BACKENDS),
        'independent_validation':False,'human_review_required':False,
        'evaluation':'Report physical/nonvehicle/unresolved separately from class; compare both views on identical cases. No automatic exclusion or class update from this development run.',
        'code_sha256':{str(f.relative_to(code.parent)):digest(f) for f in files}}
    DATA.mkdir(parents=True);(DATA/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for f in files:
        dest=DATA/'source'/f.relative_to(code.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    print(json.dumps({'cases':len(cases),'planned_model_operations':manifest['planned_model_operations']}))


def run(args):
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    for name,sha in manifest['code_sha256'].items():assert digest(code.parent/name)==sha
    assert digest(Path(manifest['parent_manifest']))==manifest['parent_manifest_sha256']
    assert digest(Path(manifest['source_data'])/'source_events.json')==manifest['source_manifest_sha256']
    config={'backend':args.backend,'condition':args.condition,'benchmark_kind':'development_reuse',
        'manifest_sha256':digest(DATA/'inputs.json'),'requested_case_ids':[c['case_id'] for c in manifest['cases']],
        'code_sha256':manifest['code_sha256']}
    output=args.output;output.mkdir(parents=True,exist_ok=True);cf=output/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=config:raise ValueError('Preserve run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for name in config['code_sha256']:
        dest=output/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((DATA/'source'/name).read_bytes())
    journal=output/'http_journal.jsonl';journal.touch(exist_ok=True)
    client=MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300,audit_file=journal)
    path=output/'results.jsonl';previous=rows(path) if path.exists() else []
    done={r['case_id'] for r in previous};assert len(previous)==len(done)
    with path.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            start=time.perf_counter();before=len(client.http_attempts)
            row={'case_id':case['case_id'],'event_id':case['event_id'],'backend':args.backend,'condition':args.condition,
                'prediction':None,'prediction_is_validated':False,'model_calls':0,'tool_calls':0,'tool_trace':[],
                'evidence':[],'calls':[],'started_utc':datetime.now(timezone.utc).isoformat()}
            try:
                if args.condition=='anchor_crop':row.update(tool_calls=1,tool_trace=[{'action':'retrieve_actual_point_crop','status':'started'}])
                evidence=retrieve(case,args.condition,output/'evidence'/case['case_id']);row['evidence']=evidence
                if row['tool_trace']:row['tool_trace'][0].update(status='complete',source_id=case['source_frame']['source_id'],region_xyxy=evidence[-1]['source_box_pixels'])
                options=ordered_options(case['case_id']);text=prompt(case,options);row['model_calls']=1
                label,response=decide(client,args.backend,text,[e['path'] for e in evidence],options)
                row.update(prediction=label,calls=[{'prompt':text,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'options':options,'visible_ids':[e['id'] for e in evidence],'response':response}])
            except Exception as error:
                row['error']=f'{type(error).__name__}: {error}'
                if row['tool_trace'] and row['tool_trace'][-1]['status']=='started':row['tool_trace'][-1]['status']='failed'
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','prediction','http_requests','error')}),flush=True)
            if any(code in row.get('error','') for code in ('HTTP 401','HTTP 403','HTTP 429')):
                raise SystemExit('Access/quota failure recorded; stop additional requests')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','run'))
    parser.add_argument('--backend',choices=BACKENDS);parser.add_argument('--condition',choices=CONDITIONS)
    parser.add_argument('--output',type=Path);parser.add_argument('--access-file');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:
        if not args.backend or not args.condition or not args.output or args.backend=='gemma' and not args.access_file:
            parser.error('Backend, condition, output and private Gemma access when applicable are required')
        run(args)
