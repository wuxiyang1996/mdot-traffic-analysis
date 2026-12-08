"""Frozen candidate: retrieve target context only when type and shape disagree."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .candidate_run import review as direct_review
from .evidence import SourceStore
from .prepare import digest
from .shape_review import review as shape_review
from .track_shape_review import review as context_review
from .transport import MeteredClient


def needs_context(direct,shape):
    return direct != shape


def review(client,store,case,output):
    started=time.perf_counter();before=len(client.http_attempts);stages={}
    row={k:case[k] for k in ('case_id','event_id','task')}
    row.update(backend='gemma',mode='type_shape_disagreement_context',prediction=None,prediction_is_validated=False)
    try:
        stages['direct']=direct_review(client,'gemma',store,case,output/'direct')
        if stages['direct'].get('error'):raise RuntimeError(stages['direct']['error'])
        stages['shape']=shape_review(client,'gemma',store,case,output/'shape')
        if stages['shape'].get('error'):raise RuntimeError(stages['shape']['error'])
        direct=stages['direct']['prediction'];shape=stages['shape']['prediction']
        row.update(direct_prediction=direct,shape_prediction=shape,direct_shape=stages['shape']['shape'])
        row['retrieval_requested']=needs_context(direct,shape)
        if row['retrieval_requested']:
            stages['context']=context_review(client,store,case,stages['shape'],output/'context')
            if stages['context'].get('error'):raise RuntimeError(stages['context']['error'])
            row.update(prediction=stages['context']['prediction'],context_prediction=stages['context']['prediction'],
                       context_observation=stages['context']['observation'])
        else:row['prediction']=direct
    except Exception as error:row['error']=f'{type(error).__name__}: {error}'
    evidence={}
    for name,stage in stages.items():
        for frame in stage.get('evidence',[]):evidence.setdefault(frame['sha256'],frame)
    row.update(stages=stages,evidence=list(evidence.values()),
               calls=[dict(call,stage=name) for name,stage in stages.items() for call in stage.get('calls',[])],
               model_calls=sum(r.get('model_calls',0) for r in stages.values()),
               tool_calls=sum(r.get('tool_calls',0) for r in stages.values()),
               tool_trace=[t for r in stages.values() for t in r.get('tool_trace',[])],
               http_requests=len(client.http_attempts)-before,http_attempts=client.http_attempts[before:],
               latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--access-file',required=True)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());policy=json.loads(a.policy.read_text())
    assert digest(a.manifest)==policy['candidate_input_sha256']
    assert policy['type_policy_id']=='type_shape_disagreement_context_v1'
    allowed=('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources','short_prompt','options')
    cases=[{k:c[k] for k in allowed if k in c} for c in manifest['cases'] if c['task']=='vehicle_class']
    ids=[c['case_id'] for c in cases]
    if not ids or len(ids)!=len(set(ids)) or any('/' in k or '\\' in k or k in ('.','..') for k in ids):p.error('Invalid case IDs')
    store=SourceStore(manifest['source_data']);directory=Path(__file__).parent
    files=[directory/name for name in policy['runtime_code_sha256']]
    for f in files:
        if digest(f)!=policy['runtime_code_sha256'][f.name]:raise ValueError('Policy code changed after freezing: '+f.name)
    client_file=directory.parent/'qwen_client.py'
    if digest(client_file)!=policy['client_code_sha256']:raise ValueError('Model transport changed after freezing')
    files.append(client_file)
    config={'dataset_id':manifest['dataset_id'],'backend':'gemma','benchmark_kind':'heldout_astra_model_reference',
            'mode':'type_shape_disagreement_context','requested_case_ids':ids,'manifest_sha256':digest(a.manifest),
            'frozen_policy_sha256':digest(a.policy),'source_manifest_sha256':digest(store.data_dir/'source_events.json'),
            'track_bank_sha256':store.track_bank_sha256,'code_sha256':{f.name:digest(f) for f in files}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:raise ValueError('Preserve run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    (a.output/'source').mkdir(exist_ok=True)
    for f in files:(a.output/'source'/f.name).write_bytes(f.read_bytes())
    client=MeteredClient(access_file=a.access_file,qwen=False,timeout=180,audit_file=a.output/'http_journal.jsonl')
    result=a.output/'results.jsonl';done={json.loads(s)['case_id'] for s in result.read_text().splitlines()} if result.exists() else set()
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:continue
            row=review(client,store,case,a.output/'evidence'/case['case_id'])
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','direct_prediction','shape_prediction','prediction','retrieval_requested','http_requests','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
