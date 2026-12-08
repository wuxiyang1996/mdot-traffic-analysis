"""Source-only synchronized guard preparation and inference for any source ledger."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import SourceStore
from .local_pipeline_overlay import accepted_pairs
from .prepare import digest
from .short_review import decide
from .synchronized_pair_evidence import support,evidence,prompt
from .trajectory_pair_route import options,read,rows,save
from .transport import MeteredClient


def prepare(source,parent_run,graph_path,output):
    assert not output.exists()
    store,graph = SourceStore(source),read(graph_path)
    cfg = read(parent_run/'config.json')
    assert cfg['source_manifest_sha256'] == digest(source/'source_events.json') and cfg['track_bank_sha256'] == store.track_bank_sha256
    selected,cases,unsupported = accepted_pairs(graph),[],[]
    for row in rows(parent_run/'results.jsonl'):
        if row['pair_id'] not in selected:
            continue
        pair = {key:row[key] for key in ('pair_id','event_a','event_b')}
        binding = support(store,pair)
        if not binding['supported']:
            unsupported.append(dict(pair,support=binding));continue
        frames = evidence(store,pair,output/'evidence'/pair['pair_id'],binding)
        events = [{key:store.events[pair[field]][key] for key in ('event_id','session','session_time_s','target_xy')} for field in ('event_a','event_b')]
        cases.append(dict(pair,case_id=pair['pair_id'],support=binding,events=events,evidence=frames))
    assert len(cases)+len(unsupported)==len(selected)
    code = Path(__file__).parent.parent
    files = [Path(__file__)] + [Path(__file__).with_name(n) for n in ('synchronized_pair_evidence.py','evidence.py','short_review.py','transport.py','prepare.py','trajectory_pair_route.py','local_pipeline_overlay.py')] + [code/'qwen_client.py']
    manifest = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),source_data=str(source),
        source_manifest_sha256=digest(source/'source_events.json'),track_bank_sha256=store.track_bank_sha256,
        parent_run=str(parent_run),parent_results_sha256=digest(parent_run/'results.jsonl'),
        graph_path=str(graph_path),graph_sha256=digest(graph_path),selected_pairs=len(selected),cases=cases,unsupported_pairs=unsupported,
        reference_labels_loaded=False,code_sha256={str(p.relative_to(code)):digest(p) for p in files})
    save(output/'inputs.json',manifest)
    for path in files:
        target=output/'source'/path.relative_to(code);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    return manifest


def complete_reviews(manifest,raw):
    indexed = {r['pair_id']:r for r in raw}
    assert len(indexed)==len(raw) and set(indexed)=={c['pair_id'] for c in manifest['cases']}
    complete=list(raw)
    for item in manifest['unsupported_pairs']:
        complete.append(dict(pair_id=item['pair_id'],event_a=item['event_a'],event_b=item['event_b'],
            prediction='unknown',prediction_is_validated=False,decision_origin='no_shared_source_support',
            unsupported_source_evidence=item['support'],evidence=[],calls=[],http_attempts=[],tool_trace=[],
            model_calls=0,tool_calls=0,http_requests=0,latency_s=0))
    assert len(complete)==manifest['selected_pairs']
    return sorted(complete,key=lambda r:r['pair_id'])


def run(data,backend,output):
    assert not output.exists()
    manifest=read(data/'inputs.json');code=Path(__file__).parent.parent
    for name,sha in manifest['code_sha256'].items():
        assert digest(code/name)==digest(data/'source'/name)==sha
    assert digest(Path(manifest['source_data'])/'source_events.json')==manifest['source_manifest_sha256']
    assert digest(Path(manifest['parent_run'])/'results.jsonl')==manifest['parent_results_sha256']
    assert digest(Path(manifest['graph_path']))==manifest['graph_sha256']
    save(output/'config.json',dict(backend=backend,mode='synchronized_native_pair_guard',
        source_manifest_sha256=manifest['source_manifest_sha256'],track_bank_sha256=manifest['track_bank_sha256'],
        requested_case_ids=[c['case_id'] for c in manifest['cases']],manifest_sha256=digest(data/'inputs.json'),code_sha256=manifest['code_sha256']))
    for name in manifest['code_sha256']:
        path=output/'source'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((data/'source'/name).read_bytes())
    (output/'http_journal.jsonl').touch()
    client=MeteredClient(qwen=True,timeout=300,audit_file=output/'http_journal.jsonl')
    with (output/'results.jsonl').open('x') as stream:
        for case in manifest['cases']:
            start,before=time.perf_counter(),len(client.http_attempts)
            row={key:case[key] for key in ('case_id','pair_id','event_a','event_b')}
            row.update(backend=backend,prediction=None,prediction_is_validated=False,started_utc=datetime.now(timezone.utc).isoformat(),
                model_calls=0,tool_calls=1,tool_trace=[dict(action='retrieve_simultaneous_track_proposals',support=case['support'],identity_verified=False)],
                evidence=[dict(frame,id=f'v{i}') for i,frame in enumerate(case['evidence'])],calls=[])
            try:
                assert all(digest(Path(f['path']))==f['sha256'] for f in row['evidence'])
                choices=options(case['pair_id']);text=prompt(case,choices);row['model_calls']=1
                label,response=decide(client,backend,text,[f['path'] for f in row['evidence']],choices)
                row.update(prediction=label,calls=[dict(prompt=text,prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    options=choices,visible_ids=[f['id'] for f in row['evidence']],response=response)])
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print({k:row.get(k) for k in ('pair_id','prediction','http_requests','error')},flush=True)
            if row.get('error'):raise SystemExit('Recorded model error; inspect before continuing')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='action',required=True)
    p=commands.add_parser('prepare');p.add_argument('--source',type=Path,required=True);p.add_argument('--parent-run',type=Path,required=True);p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('run');p.add_argument('--data',type=Path,required=True);p.add_argument('--backend',choices=('qwen','jev'),required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.source,args.parent_run,args.graph,args.output)
    else:run(args.data,args.backend,args.output)
