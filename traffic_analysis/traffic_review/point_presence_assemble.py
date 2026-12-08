"""Generic-cohort replay; frozen point decisions retain the separate type backend."""
import argparse
import json
from pathlib import Path

from .anchor_conflict import guard_groups
from .evidence import SourceStore
from .export import export
from .fuse_validated_candidates import fuse
from .pair_accounting import build
from .prepare import digest


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def withhold_nonvehicle_groups(graph,original,point_rows):
    points={r['event_id']:r for r in point_rows}
    states={k:'spatial_conflict' if not r.get('error') and r['prediction']=='nonvehicle' else 'unresolved'
            for k,r in points.items()}
    derived,rejected=guard_groups(graph,original,states)
    rejected_pairs={p for g in rejected for p in g['supporting_pair_ids']}
    for row in derived:
        spatial=row.pop('anchor_contradiction',None)
        if spatial is not None:
            row['point_presence_guard']={'member_predictions':{k:{'prediction':points[k]['prediction'],
                'error':points[k].get('error'),'case_id':points[k]['case_id']} for k in spatial['member_states']},
                'identity_verified':False,'unresolved_is_not_negative':True}
        if row['pair_id'] in rejected_pairs:
            row['decision_origin']='whole_group_withheld_for_point_nonvehicle_proposal'
    return derived,rejected


def assemble(inputs,point_run,parent_ledger,type_run,output):
    manifest=read(inputs);config=read(point_run/'config.json');raw=rows(point_run/'results.jsonl')
    assert config['manifest_sha256']==digest(inputs)
    assert len(raw)==len(manifest['cases']) and {r['case_id'] for r in raw}==set(config['requested_case_ids'])
    data=Path(manifest['source_data']);store=SourceStore(data)
    assert digest(data/'source_events.json')==manifest['source_manifest_sha256']
    assert {r['event_id'] for r in raw}==set(store.events)
    parent_cfg=read(parent_ledger/'config.json');parent=Path(parent_cfg['source_pair_run'])
    assert parent_cfg['source_manifest_sha256']==manifest['source_manifest_sha256']
    assert parent_cfg['pair_results_sha256']==digest(parent/'results.jsonl')
    negative={r['event_id'] for r in raw if not r.get('error') and r['prediction']=='nonvehicle'}
    graph=read(parent_ledger/'identity_graph.json')
    derived,rejected=withhold_nonvehicle_groups(graph,rows(parent/'results.jsonl'),raw)
    pairs=output/'pairs';pairs.mkdir(parents=True,exist_ok=True)
    cfg=dict(read(parent/'config.json'),benchmark_kind='development_point_nonvehicle_replay',
        point_run=str(point_run),point_results_sha256=digest(point_run/'results.jsonl'),
        parent_results_sha256=digest(parent/'results.jsonl'),rejected_point_groups=rejected,
        derivation_code_sha256=digest(Path(__file__)))
    text=''.join(json.dumps(r)+'\n' for r in derived)
    if (pairs/'config.json').exists():assert read(pairs/'config.json')==cfg and (pairs/'results.jsonl').read_text()==text
    else:
        (pairs/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');(pairs/'results.jsonl').write_text(text)
    ledger=output/'accounting'
    if not (ledger/'dashboard_review.json').exists():build(pairs,store,ledger)
    before=output/'before_exclusions'
    if not (before/'dashboard_review.json').exists():fuse(type_run,pairs,ledger,before,data_dir=data)
    prior=read(before/'dashboard_review.json');original=rows(before/'results.jsonl');decisions=[]
    for row in raw:
        if row['event_id'] not in negative:continue
        decisions.append({'case_id':'point_nonvehicle_'+row['event_id'].replace(':','_'),
            'event_id':row['event_id'],'task':'event_validity','prediction':'false_trigger',
            'prediction_is_validated':False,'identity_verified':False,
            'decision_origin':'experimental_point_nonvehicle_proposal',
            'model_calls':0,'tool_calls':0,'http_requests':0,'http_attempts':[],'calls':[],
            'evidence':row['evidence'],'decision_source':{'path':str(point_run/'results.jsonl'),
                'sha256':digest(point_run/'results.jsonl'),'case_id':row['case_id']},
            'accounting_note':f'Reuses the recorded point call; all {len(raw)} point calls are counted once in policy resources.'})
    entries=original+decisions;combined=output/'combined';combined.mkdir(exist_ok=True)
    cfg=dict(read(before/'config.json'),mode='types_pairs_and_point_nonvehicle',
        benchmark_kind='development_reuse',policy_selection='posthoc_point_backend_selection',
        requested_case_ids=[r['case_id'] for r in entries],
        source_runs={**read(before/'config.json')['source_runs'],str(point_run):digest(point_run/'results.jsonl')},
        point_derivation_code_sha256=digest(Path(__file__)))
    text=''.join(json.dumps(r)+'\n' for r in entries)
    if (combined/'config.json').exists():assert read(combined/'config.json')==cfg and (combined/'results.jsonl').read_text()==text
    else:
        (combined/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');(combined/'results.jsonl').write_text(text)
        (combined/'source').mkdir(exist_ok=True)
        for name in ('point_presence_assemble.py','anchor_conflict.py','fuse_validated_candidates.py','export.py'):
            (combined/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    if not (combined/'dashboard_review.json').exists():
        payload=export(combined,store,data/'geometry_audit.json',combined/'dashboard_review.json')
        payload['pair_review']=prior['pair_review']
        previous={e['event_id']:e for e in prior['events']}
        for event in payload['events']:
            for field in ('class_identity_binding','crossing_time_status'):
                if field in previous[event['event_id']]['scenario']:
                    event['scenario'][field]=previous[event['event_id']]['scenario'][field]
        usage=dict(prior['selected_policy_resource_usage']);usage.update(
            point_model_operations=sum(r['model_calls'] for r in raw),point_http_requests=sum(r['http_requests'] for r in raw),
            http_requests=usage['http_requests']+sum(r['http_requests'] for r in raw),
            new_http_requests_for_this_derivation=0,
            note='Reuses complete prior type/pair/point runs; no new inference. Backend selection is post-hoc development.')
        payload['selected_policy_resource_usage']=usage
        payload['point_review']={'backend':config['backend'],'condition':config['condition'],
            'point_results_sha256':digest(point_run/'results.jsonl'),'proposed_false_triggers':sorted(negative),
            'rejected_groups':rejected,'new_groups_activated':False,'point_types_applied':False,
            'unresolved_is_not_false_trigger':True,'independent_validation':False}
        (combined/'dashboard_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    return read(combined/'dashboard_review.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','point-run','parent-ledger','type-run','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=assemble(a.inputs,a.point_run,a.parent_ledger,a.type_run,a.output)
    print(json.dumps({'point_review':r['point_review'],'count':r['scenario_aggregates']['vehicles']},indent=2))
