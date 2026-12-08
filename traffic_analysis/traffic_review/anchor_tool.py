"""Reference-free segmentation and accounting wrapper for the frozen anchor policy."""
import argparse
import ast
import hashlib
import inspect
import json
import os
import time
from datetime import datetime,timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_conflict import classify,guard_groups
from .anchor_support import measure,supported
from .evidence import SourceStore
from .prepare import digest

POLICY=Path('traffic_analysis/traffic_review_data/anchor_contradiction_policy_v1/frozen_policy.json')


def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]


def verify_policy():
    from .identity_guard import verify_policy as verify_identity
    from .identity_guard import POLICY as identity_policy
    verify_identity();policy=read(POLICY);code=Path(__file__).parent
    assert digest(identity_policy)==policy['prior_identity_policy_sha256']
    for name,sha in policy['runtime_code_sha256'].items():assert digest(code/name)==sha
    for f in [classify,guard_groups,measure,supported]:
        sha=hashlib.sha256(ast.dump(ast.parse(inspect.getsource(f)).body[0],include_attributes=False).encode()).hexdigest()
        assert sha==policy['core_function_ast_sha256'][f.__name__]
    assert digest(Path('.models/yolo11s-seg.pt'))==policy['tool']['weights_sha256']
    return policy


def prepare(data,output):
    verify_policy();store=SourceStore(data)
    if output.exists():raise ValueError('Preserve existing input packet')
    output.mkdir(parents=True);(output/'source_frames').mkdir();cases=[]
    for key,event in store.events.items():
        case_id='anchor_'+key.replace(':','_');pixels,meta=store.frame(event['session'],event['session_time_s'])
        assert pixels.shape==(480,640,3)
        path=output/'source_frames'/f'{case_id}.png'
        assert cv2.imwrite(str(path),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
        cases.append({'case_id':case_id,'event_id':key,'session':event['session'],
            'requested_session_time_s':event['session_time_s'],'target_xy':event['target_xy'],
            'source_frame':dict(meta,path=str(path),sha256=digest(path)),'source_pixels_unannotated':True})
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'source_data':str(data),
        'source_manifest_sha256':digest(data/'source_events.json'),'track_bank_sha256':store.track_bank_sha256,
        'selection_policy_sha256':digest(POLICY),'wrapper_code_sha256':digest(Path(__file__)),
        'cases':cases,'reference_labels_loaded':False,'selection':'Every source event, including unmerged and already-definite events.'}
    (output/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def infer(args):
    policy=verify_policy();manifest=read(args.inputs);code=Path(__file__).parent
    assert manifest['wrapper_code_sha256']==digest(Path(__file__)) and manifest['selection_policy_sha256']==digest(POLICY)
    store=SourceStore(manifest['source_data']);assert store.track_bank_sha256==manifest['track_bank_sha256']
    assert digest(store.data_dir/'source_events.json')==manifest['source_manifest_sha256']
    os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('.runtime/detector-settings').resolve()))
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    import torch,ultralytics
    from ultralytics import YOLO,settings
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    native=inspect.getsource(SegmentationPredictor)+'\n'
    assert hashlib.sha256(native.encode()).hexdigest()==policy['native_mask_implementation_sha256']
    assert ultralytics.__version__==policy['tool']['ultralytics']
    if args.device!='cpu' and not torch.cuda.is_available():raise ValueError('No allocated CUDA device')
    settings.update({'sync':False});torch.set_num_threads(4);cv2.setNumThreads(1)
    names=['anchor_tool.py','anchor_conflict.py','anchor_support.py','evidence.py','prepare.py']
    config={'manifest_sha256':digest(args.inputs),'selection_policy_sha256':digest(POLICY),
        'source_manifest_sha256':manifest['source_manifest_sha256'],'track_bank_sha256':manifest['track_bank_sha256'],
        'requested_case_ids':[c['case_id'] for c in manifest['cases']],'tool_parameters':policy['tool'],
        'ultralytics':ultralytics.__version__,'torch':torch.__version__,'opencv':cv2.__version__,
        'cuda_runtime':torch.version.cuda,'device':args.device,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
        'gpu_name':torch.cuda.get_device_name(0) if args.device!='cpu' else None,
        'code_sha256':{n:digest(code/n) for n in names},'native_mask_implementation_sha256':policy['native_mask_implementation_sha256']}
    output=args.output;output.mkdir(parents=True,exist_ok=True);cf=output/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=config:raise ValueError('Require exact resume or a fresh output')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    (output/'source').mkdir(exist_ok=True)
    for n in names:(output/'source'/n).write_bytes((code/n).read_bytes())
    (output/'source/ultralytics_segmentation_predictor.py').write_text(native)
    classes={2:'car',3:'motorcycle',5:'bus',7:'truck'};model=YOLO('.models/yolo11s-seg.pt',task='segment')
    assert all(model.names[k]==v for k,v in classes.items())
    result=output/'results.jsonl';done={r['case_id'] for r in rows(result)} if result.exists() else set()
    with result.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            begin=time.perf_counter();row={k:case[k] for k in ['case_id','event_id']}
            row.update(started_utc=datetime.now(timezone.utc).isoformat(),conditions={},local_image_inferences=0,reference_labels_loaded=False,identity_verified=False)
            try:
                frame=case['source_frame'];assert digest(Path(frame['path']))==frame['sha256']
                crop=cv2.imread(frame['path']);assert crop.shape==(480,640,3)
                row['local_image_inferences']=1
                pred=model.predict(crop,imgsz=960,conf=.10,iou=.55,agnostic_nms=True,rect=True,
                    classes=list(classes),device=args.device,half=args.device!='cpu',retina_masks=True,
                    max_det=120,verbose=False,save=False)[0]
                boxes=[{'box_pixels':[x1,y1,x2,y2],'class':classes[int(category)],'confidence':confidence}
                    for x1,y1,x2,y2,confidence,category in pred.boxes.data.cpu().tolist()]
                masks=pred.masks.data.cpu().numpy().astype(np.uint8) if pred.masks is not None else np.zeros((0,480,640),dtype=np.uint8)
                measured=measure(boxes,masks,case['target_xy'],[0,0,640,480],False)
                path=output/'masks'/f'{case["case_id"]}.npz';path.parent.mkdir(exist_ok=True);np.savez_compressed(path,masks=masks)
                row['conditions']['full960']=dict(measured,mask_file={'path':str(path),'sha256':digest(path)},source_frame=frame)
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row.update(state=classify(row),latency_s=time.perf_counter()-begin,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ['case_id','state','local_image_inferences','error']}),flush=True)
    raw=rows(result)
    (output/'environment.json').write_text(json.dumps(dict(config,results_sha256=digest(result),
        local_image_inferences=sum(r['local_image_inferences'] for r in raw),case_errors=sum(bool(r.get('error')) for r in raw)),indent=2)+'\n')


def assemble(inputs,tool_run,parent_ledger,type_run,output):
    from .export import export
    from .pair_accounting import build
    from .fuse_validated_candidates import fuse
    verify_policy();manifest=read(inputs);tool_cfg=read(tool_run/'config.json');raw=rows(tool_run/'results.jsonl')
    assert tool_cfg['manifest_sha256']==digest(inputs)
    assert len(raw)==len(manifest['cases']) and {r['case_id'] for r in raw}==set(tool_cfg['requested_case_ids'])
    data=Path(manifest['source_data']);store=SourceStore(data);cfg=read(parent_ledger/'config.json');parent=Path(cfg['source_pair_run'])
    assert cfg['source_manifest_sha256']==manifest['source_manifest_sha256']==digest(data/'source_events.json')
    assert cfg['track_bank_sha256']==manifest['track_bank_sha256']==store.track_bank_sha256
    assert cfg['pair_results_sha256']==digest(parent/'results.jsonl')
    states={r['event_id']:classify(r) for r in raw};assert set(states)==set(store.events)
    graph=read(parent_ledger/'identity_graph.json');derived,rejected=guard_groups(graph,rows(parent/'results.jsonl'),states)
    pair=output/'pairs';pair.mkdir(parents=True,exist_ok=True)
    config=dict(read(parent/'config.json'),benchmark_kind='prospective_anchor_contradiction',
        anchor_tool_run=str(tool_run),anchor_tool_results_sha256=digest(tool_run/'results.jsonl'),
        parent_results_sha256=digest(parent/'results.jsonl'),rejected_anchor_groups=rejected,
        derivation_code_sha256=digest(Path(__file__)),selection_policy_sha256=digest(POLICY))
    text=''.join(json.dumps(r)+'\n' for r in derived)
    if (pair/'config.json').exists():assert read(pair/'config.json')==config and (pair/'results.jsonl').read_text()==text
    else:
        (pair/'config.json').write_text(json.dumps(config,indent=2)+'\n');(pair/'results.jsonl').write_text(text)
    accounting=output/'accounting'
    if not (accounting/'dashboard_review.json').exists():build(pair,store,accounting)
    retained=read(accounting/'identity_graph.json')['components']
    assert {tuple(g['members']) for g in retained}=={tuple(g['members']) for g in graph['components']}-{tuple(g['members']) for g in rejected}
    assembly=output/'before_false_trigger'
    if not (assembly/'dashboard_review.json').exists():fuse(type_run,pair,accounting,assembly,data_dir=data)
    base=read(assembly/'dashboard_review.json');original=rows(assembly/'results.jsonl');decisions=[]
    for r in raw:
        if states[r['event_id']]!='spatial_conflict':continue
        assert not any(s['event_id']==r['event_id'] and s['task']=='event_validity' for s in original)
        evidence=r['conditions']['full960'];decisions.append({'case_id':'mask_conflict_'+r['event_id'].replace(':','_'),
            'event_id':r['event_id'],'task':'event_validity','prediction':'false_trigger',
            'decision_origin':'experimental_box_mask_spatial_conflict','model_calls':0,'tool_calls':1,'http_requests':0,
            'http_attempts':[],'calls':[],'identity_verified':False,'prediction_is_validated':False,
            'evidence':[dict(evidence['source_frame'],id='actual_anchor'),dict(evidence['mask_file'],id='native_masks')],
            'local_tool_source':{'path':str(tool_run/'results.jsonl'),'sha256':digest(tool_run/'results.jsonl'),'case_id':r['case_id']}})
    combined=output/'combined';combined.mkdir(exist_ok=True);entries=original+decisions
    cfg=dict(read(assembly/'config.json'),mode='combined_with_local_anchor_contradiction',
        benchmark_kind='prospective_anchor_contradiction',policy_selection='predeclared_anchor_policy_before_acquisition',
        requested_case_ids=[r['case_id'] for r in entries],selection_policy_sha256=digest(POLICY),
        source_runs={**read(assembly/'config.json')['source_runs'],str(tool_run):digest(tool_run/'results.jsonl')},
        contradiction_code_sha256=digest(Path(__file__)))
    if (combined/'config.json').exists():assert read(combined/'config.json')==cfg
    else:
        (combined/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        (combined/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in entries));(combined/'source').mkdir(exist_ok=True)
        for file in ['fuse_validated_candidates.py','export.py','anchor_conflict.py','anchor_support.py','anchor_tool.py']:
            (combined/'source'/file).write_bytes(Path(__file__).with_name(file).read_bytes())
    if not (combined/'dashboard_review.json').exists():
        payload=export(combined,store,data/'geometry_audit.json',combined/'dashboard_review.json')
        payload['pair_review']=base['pair_review'];payload['selected_policy_resource_usage']=dict(base['selected_policy_resource_usage'],
            local_segmentation_images=sum(r['local_image_inferences'] for r in raw),new_http_requests_for_this_derivation=0)
        payload['anchor_contradiction_review']={'states':states,'rejected_groups':rejected,
            'proposed_false_triggers':[r['event_id'] for r in decisions],'new_groups_activated':False,
            'benchmark_kind':'prospective_anchor_contradiction','unresolved_is_not_false_trigger':True,
            'tool_results_sha256':digest(tool_run/'results.jsonl'),'selection_policy_sha256':digest(POLICY)}
        (combined/'dashboard_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    return read(combined/'dashboard_review.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','infer','assemble'])
    p.add_argument('--data-dir',type=Path);p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true')
    p.add_argument('--tool-run',type=Path);p.add_argument('--parent-ledger',type=Path);p.add_argument('--type-run',type=Path);a=p.parse_args()
    if a.action=='prepare':print(json.dumps({'cases':len(prepare(a.data_dir,a.output)['cases'])}))
    elif a.action=='infer':infer(a)
    else:print(json.dumps(assemble(a.inputs,a.tool_run,a.parent_ledger,a.type_run,a.output)['anchor_contradiction_review'],indent=2))
