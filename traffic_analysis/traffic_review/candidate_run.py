"""Frozen held-out candidate policy: short type prompt and required-context status."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .protocol import Reviewer
from .short_review import decide
from .transport import MeteredClient
from .type_taxonomy import TYPE_TO_LEDGER


def review(client, backend, store, case, output):
    started = time.perf_counter()
    before = len(client.http_attempts)
    reviewer = Reviewer(client, backend)
    evidence = None
    row = {k:case[k] for k in ('case_id','event_id','task')}
    row.update(backend=backend, prediction=None, prediction_is_validated=False,
               same_vehicle_event_id=None, model_calls=0, tool_calls=0, calls=[])
    try:
        if case['task'] == 'event_validity':
            row = reviewer.run(store, case, output, mode='context')
        else:
            evidence = EventEvidence(store, case['event_id'], output, case, allow_video=False)
            row['model_calls'] = 1
            label, response = decide(client, backend, case['short_prompt'], evidence.paths(), case['options'])
            row.update(prediction=label, mode='short_type', calls=[{
                'prompt_sha256':hashlib.sha256(case['short_prompt'].encode()).hexdigest(),
                'options':case['options'], 'response':response, 'visible_ids':list(evidence.visible)}],
                evidence=list(evidence.items.values()), candidate_events={
                    key:event['event_id'] for key,event in evidence.neighbour_aliases.items()},
                tool_trace=[])
    except Exception as failure:
        row['error'] = f'{type(failure).__name__}: {failure}'
        if case['task'] == 'event_validity':
            row.update(model_calls=reviewer.call_attempts, calls=reviewer.calls)
            evidence = reviewer.evidence
        if evidence:
            row.update(evidence=list(evidence.items.values()), tool_trace=evidence.trace,
                       tool_calls=len(evidence.trace))
    row.update(http_attempts=client.http_attempts[before:],
               http_requests=len(client.http_attempts)-before,
               latency_s=time.perf_counter()-started, completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/astra_validation_v1/candidate_inputs.json'))
    p.add_argument('--backend',choices=['gemma','jev','qwen'],required=True)
    p.add_argument('--access-file')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.backend=='gemma' and not a.access_file:p.error('Gemma requires its private access file')
    manifest=json.loads(a.manifest.read_text())
    allowed=('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources','short_prompt','options')
    cases=[{k:c[k] for k in allowed if k in c} for c in manifest['cases']]
    ids=[c['case_id'] for c in cases]
    if not ids or len(set(ids))!=len(ids) or any('/' in x or '\\' in x or x in ('.','..') for x in ids):
        p.error('Invalid requested identities')
    store=SourceStore(manifest['source_data'])
    type_labels=sorted({label for case in cases if case['task']=='vehicle_class' for label in case['options']})
    if set(type_labels)-set(TYPE_TO_LEDGER):
        raise ValueError('Unsupported type taxonomy')
    if digest(store.data_dir/'source_events.json')!=manifest['source_manifest_sha256']:
        raise ValueError('Source ledger changed')
    client=MeteredClient(access_file=a.access_file,qwen=a.backend!='gemma',timeout=300,
                         audit_file=a.output/'http_journal.jsonl')
    directory=Path(__file__).parent
    files=[directory/name for name in ('candidate_run.py','type_taxonomy.py','protocol.py','short_review.py','timeline.py','transport.py','evidence.py','track_bank.py','prepare.py')]
    files += [directory.parent/'qwen_client.py', directory.parent/'measure.py']
    config={'dataset_id':manifest['dataset_id'],'benchmark_kind':manifest['benchmark_kind'],'backend':a.backend,
        'mode':'frozen_short_type_context_status','requested_case_ids':ids,'manifest_sha256':digest(a.manifest),
        'source_manifest_sha256':manifest['source_manifest_sha256'],'track_bank_sha256':store.track_bank_sha256,
        'type_labels':type_labels,
        'code_sha256':{str(path.relative_to(directory.parent)):digest(path) for path in files},
        'candidate_outputs_are_reference_blind':True}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:
            raise ValueError('Select a fresh output or an exact resume')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for path in files:
        dest=a.output/'source'/path.relative_to(directory.parent);dest.parent.mkdir(parents=True,exist_ok=True)
        content=path.read_bytes()
        if hashlib.sha256(content).hexdigest()!=config['code_sha256'][str(path.relative_to(directory.parent))]:
            raise ValueError('Source changed while snapshotting')
        dest.write_bytes(content)
    result=a.output/'results.jsonl'
    done={json.loads(line)['case_id'] for line in result.read_text().splitlines()} if result.exists() else set()
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:continue
            row=review(client,a.backend,store,case,a.output/'evidence'/case['case_id'])
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','prediction','http_requests','tool_calls','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
