"""Local detector tool: compare full frames with target-centered native-pixel crops."""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('.runtime/detector-settings').resolve()))
os.environ.setdefault('YOLO_AUTOINSTALL','false')

import cv2
import torch
import ultralytics
from ultralytics import YOLO, settings

from .evidence import SourceStore
from .detector_support import body_support
from .prepare import digest


WEIGHT_SHA='85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'
CLASSES={2:'car',3:'motorcycle',5:'bus',7:'truck'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/recovery_packets_v1/inputs.json'))
    p.add_argument('--weights',type=Path,default=Path('.models/yolo11s.pt'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    assert digest(a.weights)==WEIGHT_SHA
    if a.device!='cpu' and not torch.cuda.is_available():raise RuntimeError('Allocated CUDA device is unavailable')
    settings.update({'sync':False})
    torch.set_num_threads(4);cv2.setNumThreads(1)
    manifest=json.loads(a.manifest.read_text());store=SourceStore('traffic_analysis/traffic_review_data')
    files=[Path(__file__)]+[Path(__file__).with_name(n) for n in ('detector_support.py','evidence.py','prepare.py')]
    config={'model':'YOLO11s','weights_sha256':WEIGHT_SHA,'manifest_sha256':digest(a.manifest),
            'source_manifest_sha256':digest(store.data_dir/'source_events.json'),'device':a.device,
            'requested_candidate_ids':[c['candidate_id'] for c in manifest['cases']],
            'conditions':['full960','roi960'],'imgsz':960,'confidence':.10,'iou':.55,'agnostic_nms':True,
            'body_support_rule':{'source_pixel_margin':8,'minimum_distinct_frames':2,'target_time_window_s':.205,'reject_crop_boundary_boxes':True},
            'ultralytics':ultralytics.__version__,'torch':torch.__version__,'opencv':cv2.__version__,
            'code_sha256':{f.name:digest(f) for f in files}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:raise ValueError('Use fresh output or exact resume')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    (a.output/'source').mkdir(exist_ok=True)
    for f in files:(a.output/'source'/f.name).write_bytes(f.read_bytes())
    model=YOLO(str(a.weights),task='detect');assert all(model.names[k]==v for k,v in CLASSES.items())
    results=a.output/'results.jsonl'
    done={json.loads(s)['candidate_id'] for s in results.read_text().splitlines()} if results.exists() else set()
    with results.open('a') as stream:
        for case in manifest['cases']:
            if case['candidate_id'] in done:continue
            started=time.perf_counter();images=[];metadata=[]
            for source in case['frames']:
                # Decode original pixels; the VLM packet's crosses and text must
                # never become detector input features.
                pixels,meta=store.frame(case['session'],source['session_time_s'])
                if meta['source_id']!=source['source_id']:raise ValueError('Source timestamp binding changed')
                images.append(pixels);metadata.append(dict(meta,id=source['id']))
            row={'candidate_id':case['candidate_id'],'conditions':{},'local_image_inferences':0,
                 'new_vehicle_count_authorized':False}
            for condition in config['conditions']:
                crop=[0,0,640,480] if condition=='full960' else case['contact_sheet_crop_xyxy']
                left,top,right,bottom=crop
                inputs=[image[top:bottom,left:right].copy() for image in images]
                begin=time.perf_counter()
                predicted=model.predict(inputs,imgsz=960,conf=.10,iou=.55,agnostic_nms=True,rect=True,
                                        classes=list(CLASSES),device=a.device,half=a.device!='cpu',max_det=120,verbose=False,save=False)
                assert len(predicted)==len(inputs)
                frames=[]
                for meta,prediction in zip(metadata,predicted):
                    boxes=[]
                    for x1,y1,x2,y2,confidence,category in prediction.boxes.data.cpu().tolist():
                        boundary=(x1<2 or y1<2 or x2>right-left-2 or y2>bottom-top-2) if condition=='roi960' else False
                        box=[x1+left,y1+top,x2+left,y2+top];x,y=case['target_xy']
                        distance=math.hypot(max(box[0]-x,0,x-box[2]),max(box[1]-y,0,y-box[3]))
                        boxes.append({'box_pixels':box,'class':CLASSES[int(category)],'confidence':confidence,
                                      'distance_to_target_px':distance,'crop_boundary_touch':boundary})
                    frames.append(dict(meta,input_crop_xyxy=crop,boxes=boxes))
                row['conditions'][condition]={'frames':frames,'inference_latency_s':time.perf_counter()-begin,
                                              **body_support(frames,case['session_time_s'])}
                row['local_image_inferences']+=len(inputs)
            row['latency_s']=time.perf_counter()-started
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({'candidate_id':case['candidate_id'],**{c:v['body_supported'] for c,v in row['conditions'].items()}}),flush=True)
    resource={'device':a.device,'gpu_name':torch.cuda.get_device_name(0) if a.device!='cpu' else None,
              'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'cuda_runtime':torch.version.cuda,
              'results_sha256':digest(results)}
    (a.output/'environment.json').write_text(json.dumps(resource,indent=2)+'\n')


if __name__=='__main__':main()
