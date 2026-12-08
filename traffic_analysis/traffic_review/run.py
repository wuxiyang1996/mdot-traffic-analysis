"""Run source-only class and event-validity tasks; labels are scored separately."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import SourceStore
from .prepare import digest
from .protocol import CLASS_OPTIONS, Reviewer
from .transport import MeteredClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('traffic_analysis/traffic_review_data/benchmark_v1/inputs.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',choices=['qwen','gemma','jev'],required=True)
    parser.add_argument('--mode',choices=['baseline','context','agent'],required=True)
    parser.add_argument('--access-file')
    parser.add_argument('--max-tools',type=int,default=2)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--case-id',action='append',help='Select explicit IDs for protocol smoke checks')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not 0<=args.max_tools<=3 or (args.backend=='gemma' and not args.access_file):
        parser.error('Use max-tools 0..3 and supply the private access file for Gemma')
    manifest = json.loads(args.manifest.read_text())
    allowed = ('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources','options')
    cases = [{k:c[k] for k in allowed if k in c} for c in manifest['cases']
             if not args.case_id or c['case_id'] in args.case_id][:args.limit]
    ids = [c['case_id'] for c in cases]
    if not ids or len(ids)!=len(set(ids)) or any('/' in x or '\\' in x or x in ('.','..') for x in ids):
        parser.error('Choose nonempty unique safe case IDs')
    if args.case_id and set(args.case_id)-set(ids):
        parser.error('One or more requested case IDs are absent')
    store = SourceStore(manifest['source_data'])
    client = MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300,
                           audit_file=args.output/'http_journal.jsonl')
    source_dir = Path(__file__).parent
    code = list(source_dir.glob('*.py'))+[source_dir.parent/'qwen_client.py',source_dir.parent/'measure.py']
    config = {'dataset_id':manifest['dataset_id'],'benchmark_kind':manifest['benchmark_kind'],
              'manifest_sha256':digest(args.manifest),'source_manifest_sha256':digest(Path(manifest['source_data'])/'source_events.json'),
              'track_bank_sha256':store.track_bank_sha256,'backend':args.backend,
              'model':'jev-decision' if args.backend=='jev' else client.model,'mode':args.mode,
              'max_tools':args.max_tools,'requested_case_ids':ids,
              'type_labels':sorted({k for c in cases if c['task']=='vehicle_class'
                                    for k in c.get('options',dict(CLASS_OPTIONS))}),
              'code_sha256':{str(p.relative_to(source_dir.parent)):digest(p) for p in code}}
    args.output.mkdir(parents=True,exist_ok=True)
    config_file = args.output/'config.json'
    if config_file.exists():
        if not args.resume or json.loads(config_file.read_text())!=config:
            parser.error('Existing run differs or --resume missing; use a new output directory')
    else:
        config_file.write_text(json.dumps(config,indent=2)+'\n')
    for path in code:
        dest=args.output/'source'/path.relative_to(source_dir.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if digest(path)!=config['code_sha256'][str(path.relative_to(source_dir.parent))]:
            raise ValueError('Source changed while snapshotting')
        dest.write_bytes(path.read_bytes())
    results = args.output/'results.jsonl'
    done = {json.loads(line)['case_id'] for line in results.read_text().splitlines()} if results.exists() else set()
    reviewer = Reviewer(client,args.backend,args.max_tools)
    with results.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:
                continue
            started = time.perf_counter()
            before = len(client.http_attempts)
            try:
                result = reviewer.run(store,case,args.output/'evidence'/case['case_id'],args.mode)
            except Exception as error:
                result = {'case_id':case['case_id'],'event_id':case['event_id'],'task':case['task'],
                          'prediction':None,'error':f'{type(error).__name__}: {error}',
                          'model_calls':reviewer.call_attempts,'calls':reviewer.calls,
                          'latency_s':time.perf_counter()-started,
                          'tool_trace':reviewer.evidence.trace if reviewer.evidence else []}
            result['completed_utc']=datetime.now(timezone.utc).isoformat()
            result.update(http_requests=len(client.http_attempts)-before,
                          http_attempts=client.http_attempts[before:])
            stream.write(json.dumps(result)+'\n');stream.flush()
            print(json.dumps({k:result.get(k) for k in ('case_id','prediction','same_vehicle_event_id','model_calls','tool_calls','error')}),flush=True)
            if 'error' in result:
                raise SystemExit(1)


if __name__ == '__main__':
    main()
