"""Source-only identity guard for new datasets, using the frozen review functions."""
import argparse
import ast
import copy
import hashlib
import inspect
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .bridge_identity_review import read, rows, retrieve, prompt, source_times, ROI
from .evidence import SourceStore
from .pair_review import ordered_options
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient


POLICY=Path('traffic_analysis/traffic_review_data/identity_guard_policy_v1/frozen_policy.json')


def guard_components(graph, original, reviews):
    """One failed edge rejects its original component; never revive rejected groups."""
    accepted={p for c in graph['components'] for p in c['supporting_pair_ids']}
    if not accepted<=set(reviews):raise ValueError('Every applied edge needs its guard result')
    rejected=[];suppressed=set()
    for group in graph['components']:
        failed=[p for p in group['supporting_pair_ids'] if reviews[p].get('error') or reviews[p].get('prediction')!='same_unit']
        if failed:
            rejected.append(dict(group,failed_supporting_pair_ids=failed))
            suppressed.update(group['supporting_pair_ids'])
    output=[]
    for source in original:
        row=copy.deepcopy(source);key=row['pair_id']
        if key in accepted:
            check=copy.deepcopy(reviews[key]);row['identity_guard']=check
            row['calls']+= [dict(c,stage='additional_identity_guard',prediction=check['prediction']) for c in check['calls']]
            row['evidence'] += [dict(f,id='guard_'+f['id']) for f in check['evidence']]
            row['tool_trace'] += check['tool_trace'];row['http_attempts']+=check['http_attempts']
            for name in ('model_calls','tool_calls','http_requests','latency_s'):row[name]+=check[name]
            row['latency_note']='Sum of saved prior stages and new guard; not a newly timed full pipeline.'
            if key in suppressed:
                row['prediction']='unknown'
                row['decision_origin']='whole_original_component_rejected_by_at_least_one_guard_edge'
        output.append(row)
    return output,rejected


def verify_policy():
    policy=read(POLICY);code=Path(__file__).parent
    for name,sha in policy['guard_code_sha256'].items():
        if digest(code/name)!=sha:raise ValueError('Frozen source changed: '+name)
    if digest(code.parent/'qwen_client.py')!=policy['client_code_sha256']:raise ValueError('Client changed')
    for function in (source_times,retrieve,prompt,guard_components):
        tree=ast.parse(inspect.getsource(function)).body[0]
        sha=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()
        if sha!=policy['core_function_ast_sha256'][function.__name__]:raise ValueError('Frozen function changed')
    return policy


def prepare(pair_ledger,data_dir,output,selection_file=None):
    verify_policy()
    if output.exists():raise ValueError('Preserve prior guard inputs')
    store=SourceStore(data_dir);config=read(pair_ledger/'config.json');parent=Path(config['source_pair_run'])
    if config['source_manifest_sha256']!=digest(data_dir/'source_events.json') or config['track_bank_sha256']!=store.track_bank_sha256:
        raise ValueError('Pair and source ledgers differ')
    source=rows(parent/'results.jsonl');parent_config=read(parent/'config.json')
    if len(source)!=len(parent_config['requested_pair_ids']) or any(r.get('error') for r in source):raise ValueError('Require complete base pair run')
    if digest(parent/'results.jsonl')!=config['pair_results_sha256']:raise ValueError('Pair decisions changed')
    graph=read(pair_ledger/'identity_graph.json');accepted={p for c in graph['components'] for p in c['supporting_pair_ids']}
    cases=[]
    for row in source:
        if row['pair_id'] not in accepted:continue
        if row['prediction']!='same_unit' or row['calls'][-1]['stage']!='verification':raise ValueError('Unexpected applied pair')
        images={f['id']:f for f in row['evidence']};anchors=[images[k] for k in row['calls'][-1]['visible_ids']]
        if len(anchors)!=4:raise ValueError('Expected four bound event images')
        for f in anchors:
            if digest(Path(f['path']))!=f['sha256']:raise ValueError('Source image changed')
        cases.append(dict(case_id='guard_'+row['pair_id'],pair_id=row['pair_id'],event_a=row['event_a'],
                          event_b=row['event_b'],saved_anchors=anchors))
    if {c['pair_id'] for c in cases}!=accepted:raise ValueError('Missing accepted edge')
    result={'frozen_utc':datetime.now(timezone.utc).isoformat(),'source_data':str(data_dir),
        'source_manifest_sha256':config['source_manifest_sha256'],'track_bank_sha256':store.track_bank_sha256,
        'pair_run':str(parent),'pair_results_sha256':digest(parent/'results.jsonl'),
        'pair_ledger':str(pair_ledger),'pair_graph_sha256':digest(pair_ledger/'identity_graph.json'),
        'selection_policy_sha256':digest(POLICY),'reference_labels_loaded':False,
        'selection':'Every support edge of every already accepted component; no extra diagnostic controls.',
        'cases':cases,'wrapper_code_sha256':digest(Path(__file__)),
        'test_selection_file':str(selection_file) if selection_file else None,
        'test_selection_sha256':digest(selection_file) if selection_file else None}
    output.mkdir(parents=True);(output/'inputs.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def review(args):
    verify_policy();manifest=read(args.inputs);store=SourceStore(manifest['source_data'])
    if manifest['wrapper_code_sha256']!=digest(Path(__file__)):raise ValueError('Wrapper changed after input freeze')
    if digest(store.data_dir/'source_events.json')!=manifest['source_manifest_sha256']:raise ValueError('Source changed')
    if store.track_bank_sha256!=manifest['track_bank_sha256']:raise ValueError('Tracks changed')
    code=Path(__file__).parent
    files=[code/n for n in ('identity_guard.py','bridge_identity_review.py','evidence.py','pair_review.py','short_review.py','prepare.py','transport.py')]+[code.parent/'qwen_client.py']
    config={'backend':args.backend,'condition':args.condition,'benchmark_kind':'prospective_selected_identity_guard',
        'source_manifest_sha256':manifest['source_manifest_sha256'],'track_bank_sha256':manifest['track_bank_sha256'],
        'requested_case_ids':[c['case_id'] for c in manifest['cases']],'manifest_sha256':digest(args.inputs),
        'selection_policy_sha256':digest(POLICY),'code_sha256':{str(f.relative_to(code.parent)):digest(f) for f in files}}
    args.output.mkdir(parents=True,exist_ok=True);cf=args.output/'config.json'
    if cf.exists():
        if not args.resume or read(cf)!=config:raise ValueError('Preserve run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for f in files:
        dest=args.output/'source'/f.relative_to(code.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    journal=args.output/'http_journal.jsonl';journal.touch(exist_ok=True)
    client=MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300,audit_file=journal)
    result=args.output/'results.jsonl';done={r['case_id'] for r in rows(result)} if result.exists() else set()
    with result.open('a') as stream:
        for case in manifest['cases']:
            if case['case_id'] in done:continue
            start=time.perf_counter();before=len(client.http_attempts);images=[]
            row={k:case[k] for k in ('case_id','pair_id','event_a','event_b')}
            row.update(backend=args.backend,condition=args.condition,prediction=None,model_calls=0,tool_calls=0,tool_trace=[],calls=[],prediction_is_validated=False)
            try:
                if args.condition=='bridge_roi':
                    row.update(tool_calls=1,tool_trace=[{'action':'retrieve_pair_bridge_road_region',
                        'status':'started','source_ids':[],'roi_xyxy':list(ROI),'identity_verified':False}])
                    images=retrieve(store,case,args.output/'evidence'/case['case_id'])
                    row['tool_trace'][0].update(status='complete',source_ids=[f['source_id'] for f in images])
                else:
                    images=case['saved_anchors']
                    for f in images:
                        if digest(Path(f['path']))!=f['sha256']:raise ValueError('Saved anchor changed')
                options=ordered_options(case['pair_id']);text=prompt(store,case,images,options);row['model_calls']=1
                label,response=decide(client,args.backend,text,[f['path'] for f in images],options)
                row.update(prediction=label,calls=[{'backend':args.backend,'prompt':text,
                    'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),'options':options,'response':response}])
            except Exception as error:
                row['error']=f'{type(error).__name__}: {error}'
                if row['tool_trace'] and row['tool_trace'][-1].get('status')=='started':
                    row['tool_trace'][-1]['status']='failed'
            row.update(evidence=images,http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                       latency_s=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','prediction','http_requests','error')}),flush=True)
            # A failed guard remains a failed/unknown result; continue the frozen
            # workload so failures cannot disappear from the denominator.


def assemble(inputs,guard_run,type_run,output):
    from .pair_accounting import build
    from .fuse_validated_candidates import fuse
    verify_policy();manifest=read(inputs);config=read(guard_run/'config.json');checks=rows(guard_run/'results.jsonl')
    if config['manifest_sha256']!=digest(inputs):raise ValueError('Guard used other inputs')
    if len(checks)!=len(manifest['cases']) or {r['case_id'] for r in checks}!=set(config['requested_case_ids']):raise ValueError('Require all guard results, including errors')
    parent=Path(manifest['pair_run']);ledger=Path(manifest['pair_ledger']);data=Path(manifest['source_data'])
    if digest(parent/'results.jsonl')!=manifest['pair_results_sha256'] or digest(ledger/'identity_graph.json')!=manifest['pair_graph_sha256']:raise ValueError('Original pair decisions changed')
    graph=read(ledger/'identity_graph.json');derived,rejected=guard_components(graph,rows(parent/'results.jsonl'),{r['pair_id']:r for r in checks})
    pair_run=output/'pairs';pair_run.mkdir(parents=True,exist_ok=True)
    cfg=dict(read(parent/'config.json'),benchmark_kind='prospective_selected_identity_guard',
             original_pair_results_sha256=manifest['pair_results_sha256'],guard_results_sha256=digest(guard_run/'results.jsonl'),
             guard_run=str(guard_run),guard_backend=config['backend'],guard_condition=config['condition'],
             guard_rejected_components=rejected,derivation_code_sha256=digest(Path(__file__)))
    if (pair_run/'config.json').exists() and read(pair_run/'config.json')!=cfg:raise ValueError('Preserve prior assembly')
    (pair_run/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (pair_run/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in derived))
    store=SourceStore(data);accounting=output/'accounting'
    if not (accounting/'dashboard_review.json').exists():build(pair_run,store,accounting)
    expected={tuple(c['members']) for c in graph['components']}-{tuple(c['members']) for c in rejected}
    if {tuple(c['members']) for c in read(accounting/'identity_graph.json')['components']}!=expected:raise ValueError('Unexpected group activation or partial acceptance')
    selected=Path(manifest['test_selection_file']) if manifest['test_selection_file'] else None
    if selected and digest(selected)!=manifest['test_selection_sha256']:raise ValueError('Test policy changed')
    if not (output/'dashboard_review.json').exists():
        payload=fuse(type_run,pair_run,accounting,output,selected,data)
        payload['identity_guard_review']={'backend':config['backend'],'condition':config['condition'],
            'source_run':str(guard_run),'results_sha256':digest(guard_run/'results.jsonl'),
            'rejected_components':rejected,'new_components_activated':False,'source_policy_sha256':digest(POLICY),
            'wrapper_code_sha256':digest(Path(__file__))}
        (output/'dashboard_review.json').write_text(json.dumps(payload,indent=2)+'\n')
        (output/'source/identity_guard.py').write_bytes(Path(__file__).read_bytes())
    return read(output/'dashboard_review.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','assemble'])
    p.add_argument('--pair-ledger',type=Path);p.add_argument('--data-dir',type=Path);p.add_argument('--selection-file',type=Path)
    p.add_argument('--inputs',type=Path);p.add_argument('--backend',choices=['gemma','qwen','jev']);p.add_argument('--condition',choices=['saved_anchors','bridge_roi'])
    p.add_argument('--access-file');p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--guard-run',type=Path);p.add_argument('--type-run',type=Path);a=p.parse_args()
    if a.action=='prepare':
        if not a.pair_ledger or not a.data_dir:p.error('prepare requires pair-ledger and data-dir')
        print(json.dumps({'cases':len(prepare(a.pair_ledger,a.data_dir,a.output,a.selection_file)['cases'])}))
    elif a.action=='run':
        if not a.inputs or not a.backend or not a.condition or a.backend=='gemma' and not a.access_file:p.error('run requires inputs, backend, condition and private Gemma access when used')
        review(a)
    else:
        if not a.inputs or not a.guard_run or not a.type_run:p.error('assemble requires inputs, guard-run and type-run')
        print(json.dumps(assemble(a.inputs,a.guard_run,a.type_run,a.output)['identity_guard_review'],indent=2))
