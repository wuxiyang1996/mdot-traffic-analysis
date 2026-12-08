"""Apply new same-unit evidence without allowing point-only event deletion."""
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from .evidence import SourceStore
from .export import export
from .pair_accounting import build, components
from .prepare import digest
from .trajectory_pair_route_v2 import DATA, RUNS, read, rows, save

RULE=DATA/'accounting_rule.json'
MODES=('anchors','trajectory','both')


def select_reviews(anchor,trajectory,mode):
    if mode=='anchors':selected=[anchor]
    elif mode=='trajectory':selected=[trajectory]
    elif mode=='both':selected=[anchor]+([trajectory] if not anchor.get('error') and anchor['prediction']=='same_unit' else [])
    else:raise ValueError('Unknown policy condition')
    if any(r.get('error') for r in selected):prediction='unknown'
    elif mode=='both' and anchor['prediction']=='same_unit':
        prediction='same_unit' if trajectory['prediction']=='same_unit' else trajectory['prediction']
    else:prediction=selected[-1]['prediction']
    return selected,prediction


def merge_reviews(events,parent_graph,parent_rows,anchors,trajectories,mode):
    accepted={p for g in parent_graph['components'] for p in g['supporting_pair_ids']}
    output={r['pair_id']:copy.deepcopy(r) for r in parent_rows}
    for key,row in output.items():
        if row['prediction']=='same_unit' and key not in accepted:
            row['previous_rejected_prediction']='same_unit';row['prediction']='unknown'
    reviewed=set(anchors);assert reviewed==set(trajectories) and not reviewed&accepted
    for key in sorted(reviewed):
        selected,prediction=select_reviews(anchors[key],trajectories[key],mode)
        row=output.get(key,{'pair_id':key,'event_a':selected[0]['event_a'],'event_b':selected[0]['event_b'],
            'model_calls':0,'tool_calls':0,'http_requests':0,'http_attempts':[],'tool_trace':[],'evidence':[],'calls':[],'latency_s':0})
        row['prior_pair_prediction']=row.get('prediction');row['prediction']=prediction
        row['decision_origin']='whole_event_pair_route_'+mode;row['route_reviews']=copy.deepcopy(selected)
        row['prediction_is_validated']=False
        for review in selected:
            prefix='route_'+review['condition']+'_'
            row.setdefault('evidence',[]).extend(dict(e,id=prefix+e['id']) for e in review['evidence'])
            row.setdefault('calls',[]).extend(dict(c,stage=prefix.rstrip('_'),visible_ids=[prefix+i for i in c['visible_ids']]) for c in review['calls'])
            row.setdefault('http_attempts',[]).extend(review['http_attempts'])
            row.setdefault('tool_trace',[]).extend(review['tool_trace'])
            for field in ('model_calls','tool_calls','http_requests','latency_s'):row[field]=row.get(field,0)+review[field]
        row['latency_note']='Sum of retained saved operations; not a newly timed end-to-end service.'
        output[key]=row
    trial=components(events,list(output.values()));rejected=[]
    for group in trial['rejected_components']:
        members=set(group['members'])
        keys=[k for k in reviewed if output[k]['prediction']=='same_unit' and
              output[k]['event_a'] in members and output[k]['event_b'] in members]
        for key in keys:output[key]['prediction']='unknown';output[key]['route_group_rejection']=group['reasons']
        if keys:rejected.append(dict(group,new_pairs_withheld=sorted(keys)))
    final=components(events,list(output.values()))
    for group in parent_graph['components']:
        assert len({final['canonical'][k] for k in group['members']})==1,'New route may not break a parent group'
    return sorted(output.values(),key=lambda r:r['pair_id']),rejected


def freeze():
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    value={'frozen_utc':datetime.now(timezone.utc).isoformat(),'inputs_sha256':digest(DATA/'inputs.json'),
        'modes':list(MODES),'primary_mode':'both','runtime_code_sha256':{
            str(p.relative_to(code.parent)):digest(p) for p in [code/n for n in
                ('trajectory_pair_assemble_v2.py','pair_accounting.py','export.py','evidence.py','prepare.py')]},
        'rule':'Both views must independently return same_unit for a new positive link. Other answers do not remove events. Preserve parent accepted groups; reject new edges in contradictory or overlong components. Previously rejected parent positives cannot reactivate.',
        'point_nonvehicle_is_event_false':False,'no_partner_action':'retain_event',
        'no_type_change':True,'new_link_invalidates_speed':True,'earliest_representative_not_verified_front_time':True,
        'conditional_resource_rule':'In both mode, trajectory review is selected only after an error-free anchor same_unit. Actual matched comparison still executes all views.'}
    save(RULE,value)
    for relative in value['runtime_code_sha256']:
        path=DATA/'accounting_source'/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((code.parent/relative).read_bytes())
    print({'pairs':len(manifest['cases']),'accounting_rule_frozen':str(RULE)})


def assemble(name,backend,mode):
    manifest=read(DATA/'inputs.json');rule=read(RULE);code=Path(__file__).parent
    assert rule['inputs_sha256']==digest(DATA/'inputs.json')
    for relative,sha in rule['runtime_code_sha256'].items():assert digest(code.parent/relative)==sha
    spec=manifest['cohorts'][name];store=SourceStore(spec['source_data']);ledger=Path(spec['parent_ledger'])
    assert digest(ledger/'identity_graph.json')==spec['parent_graph_sha256']
    parent_run=Path(spec['parent_pair_run']);assert digest(parent_run/'results.jsonl')==spec['parent_pair_results_sha256']
    source_runs={condition:RUNS/f'trajectory_pair_{backend}_{condition}_v2' for condition in ('anchors','trajectory')}
    decisions={condition:{r['pair_id']:r for r in rows(run/'results.jsonl') if r['dataset']==name} for condition,run in source_runs.items()}
    merged,rejected=merge_reviews(store.events,read(ledger/'identity_graph.json'),rows(parent_run/'results.jsonl'),
        decisions['anchors'],decisions['trajectory'],mode)
    output=RUNS/f'trajectory_pair_candidate_{backend}_{mode}_{name}_v2';pair=output/'pairs';pair.mkdir(parents=True,exist_ok=True)
    config=dict(read(parent_run/'config.json'),backend='parent_plus_'+backend,benchmark_kind='development_event_pair_route',
        requested_pair_ids=[r['pair_id'] for r in merged],parent_results_sha256=digest(parent_run/'results.jsonl'),
        route_backend=backend,route_mode=mode,route_rule_sha256=digest(RULE),route_manifest_sha256=digest(DATA/'inputs.json'),
        route_source_runs={str(p):digest(p/'results.jsonl') for p in source_runs.values()},new_rejected_components=rejected)
    text=''.join(json.dumps(r)+'\n' for r in merged)
    if (pair/'config.json').exists():assert read(pair/'config.json')==config and (pair/'results.jsonl').read_text()==text
    else:save(pair/'config.json',config);(pair/'results.jsonl').write_text(text)
    accounting=output/'accounting';pair_payload=build(pair,store,accounting)
    if name=='v7':type_run=RUNS/'presence_holdout_gemma_v7';parent_dashboard=RUNS/'presence_holdout_qwen_combined_v7/dashboard_review.json'
    else:
        old=read(Path('traffic_analysis/traffic_review_data/negative_confirmation_v1/inputs.json'))['cohorts'][name]
        type_run=Path(old['type_run']) if name!='v6' else RUNS/'anchor_holdout_gemma_v6'
        parent_dashboard=RUNS/f'negative_confirm_parent_{name}_v1/dashboard_review.json'
    typed=[r for r in rows(type_run/'results.jsonl') if r['task']=='vehicle_class'];identity=rows(accounting/'results.jsonl')
    combined=output/'combined';combined.mkdir(parents=True,exist_ok=True)
    cfg={'dataset_id':read(type_run/'config.json')['dataset_id'],'benchmark_kind':'development_event_pair_route',
        'backend':'gemma_types_plus_'+backend+'_event_pairs','mode':mode,
        'source_manifest_sha256':spec['source_manifest_sha256'],'track_bank_sha256':store.track_bank_sha256,
        'requested_case_ids':[r['case_id'] for r in typed+identity],'route_rule_sha256':digest(RULE),
        'source_runs':{str(p):digest(p/'results.jsonl') for p in (type_run,pair,accounting)}}
    if (combined/'config.json').exists():assert read(combined/'config.json')==cfg
    else:save(combined/'config.json',cfg)
    (combined/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in typed+identity))
    payload=export(combined,store,store.data_dir/'geometry_audit.json',combined/'dashboard_review.json')
    payload['pair_review']=pair_payload['pair_review']
    binding={e['event_id']:e['scenario'] for e in pair_payload['events']}
    for event in payload['events']:
        for field in ('class_identity_binding','crossing_time_status'):
            if field in binding[event['event_id']]:event['scenario'][field]=binding[event['event_id']][field]
    selected=[r for key in decisions['anchors'] for r in select_reviews(decisions['anchors'][key],decisions['trajectory'][key],mode)[0]]
    point_run=Path(spec['point_run']);point_journal=rows(point_run/'http_journal.jsonl')
    initial_attempts=sum(r['event']=='started' for r in point_journal)
    usage=dict(read(parent_dashboard)['selected_policy_resource_usage'])
    usage.update(initial_presence_http_attempts=initial_attempts,event_pair_http_requests=sum(r['http_requests'] for r in selected),
        parent_http_requests=usage['http_requests'],http_requests=usage['http_requests']+initial_attempts+sum(r['http_requests'] for r in selected),
        note='Saved-policy replay: retained parent, complete initial point routing, and selected pair calls; not a newly executed full service. Initial point attempts include recorded interruptions.')
    payload['selected_policy_resource_usage']=usage
    payload['event_pair_route']={'backend':backend,'mode':mode,'rule_sha256':digest(RULE),
        'inputs_sha256':digest(DATA/'inputs.json'),'routing':spec['routing'],'new_rejected_components':rejected,
        'point_based_false_event_deletions':0,'type_answers_changed':False,'independent_validation':False}
    (combined/'dashboard_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload


if __name__=='__main__':freeze()
