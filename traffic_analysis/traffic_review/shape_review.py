"""Development ablation: separate visible body form from car/truck/unknown policy."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient


SHAPES = {
    'car_or_suv': 'A normal low passenger car or SUV body.',
    'pickup': 'A pickup with a separate cab and open load bed.',
    'heavy_truck': 'A tractor, tractor-trailer, box truck, other large truck or car carrier. Include its trailer and carried vehicles as one unit.',
    'enclosed_van': 'A boxy enclosed van or minivan body, regardless of passenger/cargo use.',
    'body_not_resolved': 'Only lights, an indistinct or obscured body, or the target cannot be identified.'}
TYPE_BY_SHAPE = {'car_or_suv': 'passenger_car', 'pickup': 'truck',
                 'heavy_truck': 'truck', 'enclosed_van': 'unknown',
                 'body_not_resolved': 'unknown'}


def shape_prompt(case):
    context=case['short_prompt'].split('\nClassify the target vehicle body.',1)[0]
    return (context+'\nDescribe the visible body form of that target traffic unit. '
            'Judge body shape, not commercial use. Select one option.\n'+
            '\n'.join(f'{key}: {value}' for key,value in SHAPES.items()))


def review(client,backend,store,case,output):
    start=time.perf_counter();before=len(client.http_attempts)
    evidence=EventEvidence(store,case['event_id'],output,case,allow_video=False)
    question=shape_prompt(case)
    row={k:case[k] for k in ('case_id','event_id','task')}
    row.update(backend=backend,mode='shape_taxonomy_same_frames',prediction=None,
               prediction_is_validated=False,model_calls=1,tool_calls=0)
    try:
        shape,response=decide(client,backend,question,evidence.paths(),SHAPES)
        row.update(shape=shape,prediction=TYPE_BY_SHAPE[shape],
                   calls=[{'prompt':question,'prompt_sha256':hashlib.sha256(question.encode()).hexdigest(),
                           'options':SHAPES,'visible_ids':list(evidence.visible),'response':response}])
    except Exception as error:row['error']=f'{type(error).__name__}: {error}'
    row.update(evidence=list(evidence.items.values()),tool_trace=[],
               http_requests=len(client.http_attempts)-before,http_attempts=client.http_attempts[before:],
               latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/short_v3/inputs.json'))
    p.add_argument('--backend',choices=['gemma','jev','qwen'],default='gemma')
    p.add_argument('--access-file');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    allowed=('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources','short_prompt','options')
    cases=[{k:c[k] for k in allowed if k in c} for c in manifest['cases'] if c['task']=='vehicle_class']
    ids=[c['case_id'] for c in cases]
    if not ids or len(ids)!=len(set(ids)) or any('/' in x or '\\' in x or x in ('.','..') for x in ids):p.error('Invalid IDs')
    store=SourceStore(manifest['source_data'])
    directory=Path(__file__).parent
    files=[directory/n for n in ('shape_review.py','evidence.py','short_review.py','transport.py','prepare.py')]+[directory.parent/'qwen_client.py']
    config={'backend':a.backend,'benchmark_kind':'development','mode':'shape_taxonomy_same_frames',
            'requested_case_ids':ids,'manifest_sha256':digest(a.manifest),
            'source_manifest_sha256':digest(store.data_dir/'source_events.json'),
            'track_bank_sha256':store.track_bank_sha256,'shape_to_type':TYPE_BY_SHAPE,
            'code_sha256':{str(f.relative_to(directory.parent)):digest(f) for f in files}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:raise ValueError('Preserve the existing run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for f in files:
        dest=a.output/'source'/f.relative_to(directory.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    client=MeteredClient(access_file=a.access_file,qwen=a.backend!='gemma',timeout=180,audit_file=a.output/'http_journal.jsonl')
    result=a.output/'results.jsonl'
    done={json.loads(s)['case_id'] for s in result.read_text().splitlines()} if result.exists() else set()
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:continue
            row=review(client,a.backend,store,case,a.output/'evidence'/case['case_id'])
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','shape','prediction','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
