"""Matched single-frame/temporal confirmation of every JEV deletion proposal."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import anchor_point_review as point
from .evidence import SourceStore
from .point_presence import verify_selected
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient

DATA=Path('traffic_analysis/traffic_review_data/negative_confirmation_v1')
RUNS=Path('traffic_analysis/traffic_review_runs')
OFFSETS=(-.3,.3,.6)
CONDITIONS=('anchor_only','temporal')
BACKENDS=('gemma','qwen','jev')
OPTIONS={
    'physical_vehicle':'The target feature belongs to a physical vehicle, including a wheel, lamp, cab, trailer, rear or carried load.',
    'nonvehicle':'The target feature is pavement, reflection, shadow or background and is not a physical part of a vehicle.',
    'unresolved':'The target feature cannot be reliably distinguished or associated; physical presence remains unresolved.'}


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def ordered_options(case_id):
    return dict(sorted(OPTIONS.items(),key=lambda item:hashlib.sha256((case_id+'|'+item[0]).encode()).hexdigest()))


def prompt(case,options):
    return ('Identify the target feature at the broken yellow cross in the ANCHOR frame. '
        'Image 1 is the full anchor frame; image 2 is its native local crop. '
        'If image 3 is present, its three panels are chronological video crops of the SAME FIXED region '
        'at offsets -0.3, +0.3 and +0.6 seconds. Read those panels left to right. '
        'The region is fixed in road coordinates, not an object tracker. '
        'Follow the feature seen at the anchor through the sequence; a different vehicle arriving later is not that feature. '
        'Is the target feature physically part of a vehicle, nonvehicle, or unresolved? '
        'A trailer wheel, rear, side, cab light or carried car is part of its physical traffic unit even after the front passed. '
        'Pavement illumination or a moving shadow is not a physical vehicle part. '
        'The presence of another vehicle nearby is insufficient to associate the target. '
        'If the target boundary or association cannot be established, choose unresolved. '
        'Do not classify vehicle type, count a new vehicle, or infer that any earlier model answer is correct.\n'
        f'ANCHOR time {case["source_frame"]["session_time_s"]:.6f}s; original pixel point {case["target_xy"]}.\n'+
        '\n'.join(f'{k}: {v}' for k,v in options.items()))


def temporal_panel(pixels,region,time_s):
    x0,y0,x1,y1=region;crop=pixels[y0:y1,x0:x1].copy()
    if crop.shape!=(160,160,3):raise ValueError('Require native 160-pixel region')
    header=np.zeros((point.HEADER,160,3),dtype=np.uint8)
    cv2.putText(header,f'{time_s:.3f}s',(3,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
    return np.concatenate([header,crop],axis=0)


def retrieve(store,case,condition,output):
    images=point.retrieve(case,'anchor_crop',output)
    if condition=='anchor_only':return images,[]
    region=images[1]['source_box_pixels'];frames=[];panels=[]
    for i,offset in enumerate(OFFSETS):
        t=case['source_frame']['session_time_s']+offset
        pixels,meta=store.frame(case['session'],t)
        path=output/f'context_source_{i}.png'
        if not cv2.imwrite(str(path),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3]):raise IOError('Cannot store source')
        frames.append(dict(meta,path=str(path),sha256=digest(path),offset_s=offset,
            source_box_pixels=region,marker_applied=False,resize_applied=False))
        panels.append(temporal_panel(pixels,region,meta['session_time_s']))
    if len({f['source_id'] for f in frames} | {case['source_frame']['source_id']})!=4:
        raise ValueError('Require four distinct actual source frames')
    strip=np.concatenate(panels,axis=1);path=output/'v2.png'
    if not cv2.imwrite(str(path),strip,[cv2.IMWRITE_PNG_COMPRESSION,3]):raise IOError('Cannot store temporal strip')
    images.append({'id':'v2','path':str(path),'sha256':digest(path),'operation':'native_temporal_crop_strip',
        'source_frames':frames,'source_box_pixels':region,'panel_order':'left_to_right',
        'panel_width_px':160,'header_height_px':point.HEADER,'width':480,'height':184,
        'identity_verified':False,'resize_applied':False})
    return images,[{'action':'retrieve_three_actual_temporal_crops','status':'complete',
        'source_ids':[f['source_id'] for f in frames],'offsets_s':list(OFFSETS),'region_xyxy':region,
        'actual_decoded_frames':len(frames),'identity_verified':False}]


def prepare():
    verify_selected()
    if DATA.exists():raise ValueError('Preserve existing experiment')
    regression=read(Path('traffic_analysis/traffic_review_data/point_presence_regression_v1/inputs.json'))
    cohorts={name:dict(spec) for name,spec in regression['datasets'].items()}
    source=Path('traffic_analysis/traffic_review_data/anchor_point_v1/inputs.json');v6=read(source)
    ledger=RUNS/'anchor_holdout_qwen_combined_v6/accounting';cfg=read(ledger/'config.json')
    cohorts['v6']={'inputs':str(source),'inputs_sha256':digest(source),'source_data':v6['source_data'],
        'source_manifest_sha256':v6['source_manifest_sha256'],'point_run':str(RUNS/'anchor_point_jev_anchor_crop_v1'),
        'parent_ledger':str(ledger),'parent_pair_run':cfg['source_pair_run'],
        'type_run':str(RUNS/'anchor_holdout_direct_v6'),
        'reference_package_for_later_scoring':'traffic_analysis/traffic_review_data/anchor_holdout_v6'}
    cases=[];total=0
    for name,spec in cohorts.items():
        inputs=Path(spec['inputs']);assert digest(inputs)==spec['inputs_sha256']
        local=read(inputs);run=Path(spec['point_run']);raw=rows(run/'results.jsonl')
        config=read(run/'config.json');assert config['backend']=='jev' and config['condition']=='anchor_crop'
        assert config['manifest_sha256']==digest(inputs)
        source_cases={r['case_id']:r for r in local['cases']}
        assert set(source_cases)=={r['case_id'] for r in raw} and len(raw)==len(source_cases)
        total+=len(raw);spec['point_results_sha256']=digest(run/'results.jsonl')
        for row in raw:
            if row.get('error') or row['prediction']!='nonvehicle':continue
            case=source_cases[row['case_id']]
            cases.append(dict(case,dataset=name,case_id='confirm_'+case['event_id'].replace(':','_'),
                point_case_id=row['case_id']))
    code=Path(__file__).parent
    files=[code/n for n in ('negative_confirmation.py','anchor_point_review.py','point_presence.py',
        'short_review.py','transport.py','evidence.py','protocol.py','prepare.py','type_taxonomy.py')]+[code.parent/'qwen_client.py']
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_conditional_negative_confirmation',
        'selection':'Every error-free JEV anchor_crop nonvehicle proposal across all four complete source cohorts.',
        'reference_labels_loaded':False,'prior_results_known_to_designer':True,
        'cohorts':cohorts,'parent_source_events':total,'cases':cases,'backends':list(BACKENDS),'conditions':list(CONDITIONS),
        'primary_condition':'temporal','offsets_s':list(OFFSETS),'options':OPTIONS,
        'maximum_new_requests_per_routed_case_backend_condition':1,'planned_model_operations':len(cases)*6,
        'decision_rule':'Only a successful nonvehicle confirmation preserves a prior nonvehicle proposal; every other answer or error retains the event. No new negative proposals, type decisions, groups or canonical identities.',
        'predeclared_checks':['No reference physical-body record excluded.','No unresolved-reference record excluded.',
            'Report retained versus lost nonvehicle proposals and the complete cohort denominator, including upstream misses.',
            'Retain all prior genuine groups and do not increase missed-unit bounds.',
            'Compare matched anchor-only and temporal views before attributing benefit to retrieval.'],
        'human_review_required':False,'independent_validation':False,
        'code_sha256':{str(f.relative_to(code.parent)):digest(f) for f in files}}
    DATA.mkdir(parents=True);(DATA/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for path in files:
        dest=DATA/'source'/path.relative_to(code.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    print(json.dumps({'parent_events':total,'routed_cases':len(cases),'model_operations':manifest['planned_model_operations']}))


def run(args):
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    for relative,sha in manifest['code_sha256'].items():assert digest(code.parent/relative)==sha
    stores={}
    for name,spec in manifest['cohorts'].items():
        assert digest(Path(spec['point_run'])/'results.jsonl')==spec['point_results_sha256']
        assert digest(Path(spec['source_data'])/'source_events.json')==spec['source_manifest_sha256']
        stores[name]=SourceStore(spec['source_data'])
    config={'backend':args.backend,'condition':args.condition,'benchmark_kind':'development_reuse',
        'manifest_sha256':digest(DATA/'inputs.json'),'requested_case_ids':[c['case_id'] for c in manifest['cases']],
        'code_sha256':manifest['code_sha256']}
    output=args.output;output.mkdir(parents=True,exist_ok=True);cf=output/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=config:raise ValueError('Preserve run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for relative in config['code_sha256']:
        dest=output/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((DATA/'source'/relative).read_bytes())
    journal=output/'http_journal.jsonl';journal.touch(exist_ok=True)
    client=MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300,audit_file=journal)
    path=output/'results.jsonl';previous=rows(path) if path.exists() else [];done={r['case_id'] for r in previous}
    assert len(previous)==len(done)
    with path.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            started=time.perf_counter();before=len(client.http_attempts)
            row={k:case[k] for k in ('case_id','event_id','dataset')}
            row.update(backend=args.backend,condition=args.condition,prediction=None,prediction_is_validated=False,
                model_calls=0,tool_calls=0,tool_trace=[],evidence=[],calls=[],started_utc=datetime.now(timezone.utc).isoformat())
            try:
                row['tool_calls']=int(args.condition=='temporal')
                if row['tool_calls']:row['tool_trace']=[{'action':'retrieve_three_actual_temporal_crops','status':'started'}]
                images,trace=retrieve(stores[case['dataset']],case,args.condition,output/'evidence'/case['case_id'])
                row.update(evidence=images,tool_trace=trace)
                options=ordered_options(case['case_id']);text=prompt(case,options);row['model_calls']=1
                label,response=decide(client,args.backend,text,[e['path'] for e in images],options)
                row.update(prediction=label,calls=[{'prompt':text,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'options':options,'visible_ids':[e['id'] for e in images],'response':response}])
            except Exception as error:
                row['error']=f'{type(error).__name__}: {error}'
                if row['tool_trace'] and row['tool_trace'][-1]['status']=='started':row['tool_trace'][-1]['status']='failed'
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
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
