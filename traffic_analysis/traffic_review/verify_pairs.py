"""Reinspect every definite same-unit proposal using event-specific source anchors."""
import argparse
import hashlib
import json
import time
from datetime import datetime,timezone
from pathlib import Path

from .evidence import SourceStore
from .pair_review import ordered_options,pair_prompt
from .prepare import digest
from .short_review import decide
from .timeline import TimelineEvidence
from .transport import MeteredClient


def review_pair(store,pair,output,primary,verifier,primary_backend,verifier_backend):
    started=time.perf_counter()
    clients={id(client):client for client in (primary,verifier)}
    offsets={key:len(client.http_attempts) for key,client in clients.items()}
    evidence=TimelineEvidence(store,pair['event_a'],output,{'images':[],'image_sha256':[],'frame_times_s':[]})
    alias=next(key for key,event in evidence.neighbour_aliases.items() if event['event_id']==pair['event_b'])
    calls=[];label=None
    try:
        evidence.timeline(alias)
        options=ordered_options(pair['pair_id'])
        def ask(client,backend,view,stage):
            prompt=pair_prompt(evidence,alias,view)+'\n'.join(f'{k}: {v}' for k,v in options.items())
            call={'stage':stage,'backend':backend,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                  'visible_ids':list(evidence.visible)}
            calls.append(call)
            prediction,response=decide(client,backend,prompt,evidence.paths(),options)
            call.update(prediction=prediction,response=response)
            return prediction
        proposal=ask(primary,primary_backend,'timeline','proposal')
        label=proposal
        if proposal=='same_unit':
            evidence.pair_anchors(alias)
            verification=ask(verifier,verifier_backend,'anchors','verification')
            if verification!='same_unit':label='unknown'
        error=None
    except Exception as failure:
        error=f'{type(failure).__name__}: {failure}'
    requests=[record for key,client in clients.items() for record in client.http_attempts[offsets[key]:]]
    row=dict(pair,prediction=label if not error else None,prediction_is_validated=False,
        backend=primary_backend,verifier_backend=verifier_backend,policy='verify_every_same_unit_proposal_with_event_bound_frames',
        calls=calls,model_calls=len(calls),tool_calls=len(evidence.trace),tool_trace=evidence.trace,
        evidence=list(evidence.items.values()),http_attempts=sorted(requests,key=lambda r:r.get('started_utc','')),
        http_requests=len(requests),latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
    if error:row['error']=error
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('traffic_analysis/traffic_review_data/pairs_v1'))
    p.add_argument('--backend',choices=['gemma','qwen','jev'],required=True)
    p.add_argument('--verifier',choices=['gemma','qwen','jev'])
    p.add_argument('--access-file')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();a.verifier=a.verifier or a.backend
    if 'gemma' in (a.backend,a.verifier) and not a.access_file:p.error('Gemma requires its private access file')
    manifest=json.loads((a.data/'inputs.json').read_text())
    store=SourceStore(manifest['source_data'])
    if digest(store.data_dir/'source_events.json')!=manifest['source_manifest_sha256']:raise ValueError('Source manifest changed')
    def client(backend):return MeteredClient(access_file=a.access_file if backend=='gemma' else None,qwen=backend!='gemma',timeout=300,
                                            audit_file=a.output/'http_journal.jsonl')
    primary=client(a.backend);verifier=primary if a.backend==a.verifier else client(a.verifier)
    directory=Path(__file__).parent
    config={'dataset_id':manifest['dataset_id'],'backend':a.backend,'verifier_backend':a.verifier,
        'policy':'verify_every_same_unit_proposal_with_event_bound_frames','requested_pair_ids':[r['pair_id'] for r in manifest['pairs']],
        'manifest_sha256':digest(a.data/'inputs.json'),'source_manifest_sha256':manifest['source_manifest_sha256'],
        'track_bank_sha256':store.track_bank_sha256,'code_sha256':{name:digest(directory/name) for name in
            ('verify_pairs.py','pair_review.py','short_review.py','timeline.py','evidence.py','transport.py')}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:raise ValueError('Use a new output or exact resume')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    snapshot=a.output/'source';snapshot.mkdir(exist_ok=True)
    for name,expected in config['code_sha256'].items():
        content=(directory/name).read_bytes()
        if hashlib.sha256(content).hexdigest()!=expected:raise ValueError('Source changed while freezing the run')
        (snapshot/name).write_bytes(content)
    result_file=a.output/'results.jsonl'
    done={json.loads(line)['pair_id'] for line in result_file.read_text().splitlines()} if result_file.exists() else set()
    with result_file.open('a') as stream:
        for pair in manifest['pairs']:
            if pair['pair_id'] in done:continue
            row=review_pair(store,pair,a.output/'evidence'/pair['pair_id'],primary,verifier,a.backend,a.verifier)
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('pair_id','prediction','model_calls','http_requests','tool_calls','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
