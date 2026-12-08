"""Source-only, paired box/mask grounding experiment on three retained acquisitions."""
import argparse
import json
import os
import time
from datetime import datetime,timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_support import measure
from .evidence import SourceStore
from .prepare import digest

DATA=Path('traffic_analysis/traffic_review_data/anchor_grounding_v1')
RUNS=Path('traffic_analysis/traffic_review_runs')
OUTPUT=RUNS/'anchor_grounding_v1'
SOURCES={
    'v3':('live_holdout_v3/review','bridge_identity_qwen_bridge_roi_v1_live_v3/accounting','live_direct_gemma_v3','astra_live_v3'),
    'v4':('live_holdout_v4/review','bridge_identity_qwen_bridge_roi_v1_live_v4/accounting','whole_unit_holdout_gemma_v4','whole_unit_holdout_v4'),
    'v5':('live_holdout_v5/review','guard_qwen_combined_v5/accounting','guard_holdout_gemma_v5','guard_holdout_v5')}
CLASSES={2:'car',3:'motorcycle',5:'bus',7:'truck'}
REGIONS={'full960':[0,0,640,480],'road960':[100,140,460,440]}


def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]


def prepare():
    if (DATA/'inputs.json').exists():raise ValueError('Selection already frozen')
    weights=read(DATA/'weights_receipt.json');assert digest(Path(weights['path']))==weights['sha256']
    groups={};cases=[];code=Path(__file__).parent
    for name,(source,ledger,type_run,package) in SOURCES.items():
        data=DATA.parent/source;store=SourceStore(data);ledger=RUNS/ledger;cfg=read(ledger/'config.json')
        parent=Path(cfg['source_pair_run']);graph=read(ledger/'identity_graph.json')
        assert cfg['source_manifest_sha256']==digest(data/'source_events.json')
        assert cfg['pair_results_sha256']==digest(parent/'results.jsonl')
        groups[name]={'source_data':str(data),'source_manifest_sha256':digest(data/'source_events.json'),
            'track_bank_sha256':store.track_bank_sha256,'parent_ledger':str(ledger),'parent_pair_run':str(parent),
            'pair_results_sha256':digest(parent/'results.jsonl'),'pair_graph_sha256':digest(ledger/'identity_graph.json'),
            'type_run':str(RUNS/type_run),'type_results_sha256':digest(RUNS/type_run/'results.jsonl'),
            'reference_package_for_later_scoring':str(DATA.parent/package),'events':len(store.events),
            'prior_accepted_groups':len(graph['components'])}
        for key,e in store.events.items():
            case_id=name+'__'+key.replace(':','_');pixels,meta=store.frame(e['session'],e['session_time_s'])
            assert pixels.shape==(480,640,3)
            dest=DATA/'source_frames'/f'{case_id}.png';dest.parent.mkdir(exist_ok=True)
            assert cv2.imwrite(str(dest),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
            cases.append({'case_id':case_id,'dataset':name,'event_id':key,'session':e['session'],
                'requested_session_time_s':e['session_time_s'],'target_xy':e['target_xy'],
                'source_frame':dict(meta,path=str(dest),sha256=digest(dest)),
                'source_pixels_unannotated':True})
    config={'frozen_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_reuse',
        'selection':'All source events in three previously reviewed acquisitions, before loading reference labels; no false-anchor-only subset.',
        'reference_labels_loaded_during_preparation':False,'datasets':groups,'cases':cases,
        'model':'YOLO11s-seg','weights':weights,'regions':REGIONS,'imgsz':960,'confidence':.10,'iou':.55,
        'retina_masks':True,'agnostic_nms':True,'radii_source_pixels':[0,3],'footprints':['box','mask'],
        'primary_condition':{'view':'full960','footprint':'mask','radius':3},
        'anchor_rounding':'Nearest integer source pixel at nearest actual decoded source PTS.',
        'application':'Require all member anchors of an already accepted Qwen-guarded component to have support; otherwise restore the whole group as separate source records. Never add groups or delete unsupported anchors as false triggers.',
        'non_support_means':'Unverified anchor, not proof of background or a false trigger.',
        'code_sha256':{f:digest(code/f) for f in ['anchor_grounding.py','anchor_support.py','evidence.py','prepare.py']},
        'original_32_evaluated':False,'source_retrieval_operations':len(cases)}
    (DATA/'inputs.json').write_text(json.dumps(config,indent=2)+'\n');(DATA/'source').mkdir(exist_ok=True)
    for f in config['code_sha256']:(DATA/'source'/f).write_bytes((code/f).read_bytes())
    print(json.dumps({'events':len(cases),'datasets':groups,'planned_local_image_inferences':len(cases)*len(REGIONS)},indent=2))


def infer(args):
    os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('.runtime/detector-settings').resolve()))
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    import torch
    import ultralytics
    from ultralytics import YOLO,settings
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    import inspect
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    for name,sha in manifest['code_sha256'].items():assert digest(code/name)==sha
    weights=Path(manifest['weights']['path']);assert digest(weights)==manifest['weights']['sha256']
    assert ultralytics.__version__=='8.3.200'
    if args.device!='cpu' and not torch.cuda.is_available():raise ValueError('No allocated CUDA device')
    settings.update({'sync':False});torch.set_num_threads(4);cv2.setNumThreads(1)
    cfg={'manifest_sha256':digest(DATA/'inputs.json'),'requested_case_ids':[c['case_id'] for c in manifest['cases']],
        'ultralytics':ultralytics.__version__,'torch':torch.__version__,'opencv':cv2.__version__,
        'device':args.device,'code_sha256':manifest['code_sha256'],'frozen_utc':manifest['frozen_utc'],
        'weights_sha256':digest(weights),'cuda_runtime':torch.version.cuda,
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'gpu_name':torch.cuda.get_device_name(0) if args.device!='cpu' else None}
    OUTPUT.mkdir(exist_ok=True);cf=OUTPUT/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=cfg:raise ValueError('Use exact resume or preserve this run')
    else:cf.write_text(json.dumps(cfg,indent=2)+'\n')
    (OUTPUT/'source').mkdir(exist_ok=True)
    for name in cfg['code_sha256']:(OUTPUT/'source'/name).write_bytes((code/name).read_bytes())
    (OUTPUT/'source/ultralytics_segmentation_predictor.py').write_text(inspect.getsource(SegmentationPredictor)+'\n')
    model=YOLO(str(weights),task='segment');assert all(model.names[k]==v for k,v in CLASSES.items())
    dest=OUTPUT/'results.jsonl';done={r['case_id'] for r in rows(dest)} if dest.exists() else set()
    with dest.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            started=time.perf_counter();row={k:case[k] for k in ['case_id','dataset','event_id']}
            row.update(conditions={},local_image_inferences=0,reference_labels_loaded=False,identity_verified=False)
            try:
                frame=case['source_frame'];assert digest(Path(frame['path']))==frame['sha256']
                pixels=cv2.imread(frame['path']);assert pixels.shape==(480,640,3)
                for condition,region in REGIONS.items():
                    left,top,right,bottom=region;crop=pixels[top:bottom,left:right].copy();begin=time.perf_counter()
                    row['local_image_inferences']+=1
                    pred=model.predict(crop,imgsz=960,conf=.10,iou=.55,agnostic_nms=True,rect=True,
                        classes=list(CLASSES),device=args.device,half=args.device!='cpu',retina_masks=True,
                        max_det=120,verbose=False,save=False)[0]
                    boxes=[{'box_pixels':[x1+left,y1+top,x2+left,y2+top],'class':CLASSES[int(category)],'confidence':confidence}
                           for x1,y1,x2,y2,confidence,category in pred.boxes.data.cpu().tolist()]
                    masks=pred.masks.data.cpu().numpy().astype(np.uint8) if pred.masks is not None else np.zeros((0,bottom-top,right-left),dtype=np.uint8)
                    measured=measure(boxes,masks,case['target_xy'],region,condition=='road960')
                    mask_path=OUTPUT/'masks'/f'{case["case_id"]}_{condition}.npz';mask_path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(mask_path,masks=masks)
                    row['conditions'][condition]=dict(measured,mask_file={'path':str(mask_path),'sha256':digest(mask_path)},
                        inference_latency_s=time.perf_counter()-begin,source_frame=frame)
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row.update(latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            print(json.dumps({'case_id':case['case_id'],'image_inferences':row['local_image_inferences'],'error':row.get('error')}),flush=True)
    raw=rows(dest)
    (OUTPUT/'environment.json').write_text(json.dumps(dict(cfg,results_sha256=digest(dest),
        local_image_inferences=sum(r['local_image_inferences'] for r in raw),case_errors=sum(bool(r.get('error')) for r in raw)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','infer'])
    p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    else:infer(a)
