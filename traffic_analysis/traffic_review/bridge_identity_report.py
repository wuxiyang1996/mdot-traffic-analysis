"""Score matched bridge experiments and replay only already accepted components."""
import copy
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import evaluate, references
from .bridge_identity_review import DATA, RUNS, read, rows
from .evidence import SourceStore
from .fuse_validated_candidates import fuse
from .live_report import audit_ledger, audit_run
from .pair_accounting import build
from .prepare import digest


REFERENCES={
    'astra':('astra_validation_v1','astra_holdout_gemma_v1','astra_posthoc_selected_gemma_v1'),
    'confirmation':('astra_confirmation_v2','astra_confirmation_gemma_v2','astra_confirmation_combined_v2'),
    'live_v3':('astra_live_v3','live_direct_gemma_v3','live_direct_combined_v3'),
    'live_v4':('whole_unit_holdout_v4','whole_unit_holdout_gemma_v4','whole_unit_holdout_direct_v4')}
PRIOR_SCORES={
    'astra':'astra_posthoc_selected_gemma_v1/astra_identity_evaluation.json',
    'confirmation':'astra_confirmation_identity_v2.json',
    'live_v3':'live_direct_identity_v3.json',
    'live_v4':'whole_unit_holdout_direct_identity_v4.json'}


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


def export_condition(name, run, raw, manifest):
    dataset=manifest['datasets'][name];label=run.name;output=RUNS/(label+'_'+name)
    parent=Path(dataset['pair_run']);ledger=Path(dataset['pair_ledger']);source=Path(dataset['source_data'])
    assert digest(parent/'results.jsonl')==dataset['pair_results_sha256']
    assert digest(ledger/'identity_graph.json')==dataset['pair_graph_sha256']
    graph=read(ledger/'identity_graph.json');checks={r['pair_id']:r for r in raw if r['dataset']==name}
    derived,rejected=guard_components(graph,rows(parent/'results.jsonl'),checks)
    pair_run=output/'pairs';pair_run.mkdir(parents=True,exist_ok=True)
    config=dict(read(parent/'config.json'),benchmark_kind='development_reuse',
        source_parent_pair_results_sha256=digest(parent/'results.jsonl'),guard_run=str(run),
        guard_results_sha256=digest(run/'results.jsonl'),guard_policy='all_support_edges_of_previously_accepted_components',
        guard_rejected_components=rejected,derivation_code_sha256=digest(Path(__file__)))
    if (pair_run/'config.json').exists() and read(pair_run/'config.json')!=config:raise ValueError('Preserve old guarded assembly')
    (pair_run/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    text=''.join(json.dumps(r)+'\n' for r in derived)
    if (pair_run/'results.jsonl').exists() and (pair_run/'results.jsonl').read_text()!=text:raise ValueError('Preserve prior results')
    (pair_run/'results.jsonl').write_text(text)
    accounting=output/'accounting';store=SourceStore(source)
    if not (accounting/'dashboard_review.json').exists():build(pair_run,store,accounting)
    after=read(accounting/'identity_graph.json')
    original_members={tuple(c['members']) for c in graph['components']}
    assert {tuple(c['members']) for c in after['components']}<=original_members
    expected={tuple(c['members']) for c in graph['components']}-{tuple(c['members']) for c in rejected}
    assert {tuple(c['members']) for c in after['components']}==expected
    package,type_name,previous_name=REFERENCES[name]
    package=Path('traffic_analysis/traffic_review_data')/package
    combined=output/'combined'
    if not (combined/'dashboard_review.json').exists():fuse(RUNS/type_name,pair_run,accounting,combined,data_dir=source)
    payload=audit_ledger(combined/'dashboard_review.json',source)
    score=evaluate(package,combined/'dashboard_review.json',output/'identity_scores.json')
    previous=read(RUNS/previous_name/'dashboard_review.json')
    assert digest(RUNS/previous_name/'dashboard_review.json')==read(RUNS/PRIOR_SCORES[name])['overlay_sha256']
    from .astra_identity_evaluate import score_units
    _,clips,units,segments,associations,_,_=references(package)
    before=score_units(previous['events'],units,associations,clips,segments,'scenario')
    return {'previous_overlay_sha256':digest(RUNS/previous_name/'dashboard_review.json'),
        'original_components':len(graph['components']),'retained_components':len(after['components']),
        'rejected_components':rejected,'automatic':score['conditions']['baseline'],
        'previous_policy':before,'guarded_policy':score['conditions']['scenario'],
        'new_policy_route_requests':sum(checks[p]['http_requests'] for p in dataset['accepted_supporting_pair_ids']),
        'extra_diagnostic_control_requests':sum(r['http_requests'] for p,r in checks.items() if p not in dataset['accepted_supporting_pair_ids']),
        'dashboard':str(combined/'dashboard_review.json'),'dashboard_sha256':digest(combined/'dashboard_review.json'),
        'new_components_activated':False,'scenario_aggregates':payload['scenario_aggregates']}


def main():
    manifest=read(DATA/'inputs.json');evidence={};labels={}
    for name,(package,_,_) in REFERENCES.items():
        _,_,_,_,associations,_,_=references(Path('traffic_analysis/traffic_review_data')/package)
        for case in [c for c in manifest['cases'] if c['dataset']==name]:
            a,b=[associations.get(case[k],{}) for k in ('event_a','event_b')]
            ua,ub=a.get('unit_reference_id'),b.get('unit_reference_id')
            label=None
            if ua and ub:label='same_unit' if ua==ub else 'different_units'
            elif any(x.get('association_status')=='no_physical_vehicle' for x in (a,b)):label='not_two_vehicles'
            labels[case['case_id']]={'reference':label,'units':[ua,ub],'applied':case['applied_component_support']}
    result={};decisions={}
    for backend in manifest['backends']:
        for condition in manifest['conditions']:
            run=RUNS/f'bridge_identity_{backend}_{condition}_v1';config=read(run/'config.json')
            assert config['manifest_sha256']==digest(DATA/'inputs.json')
            resources=audit_run(run,manifest,evidence);raw=rows(run/'results.jsonl')
            detail=[dict(case_id=r['case_id'],prediction=r['prediction'],**labels[r['case_id']]) for r in raw]
            eligible=[r for r in detail if r['reference'] is not None]
            stats={group:{'n':sum(r['reference']==group for r in eligible),
                'correct':sum(r['reference']==group and r['prediction']==group for r in eligible),
                'called_same_unit':sum(r['reference']==group and r['prediction']=='same_unit' for r in eligible)}
                for group in ('same_unit','different_units','not_two_vehicles')}
            applied=[r for r in eligible if r['applied']]
            key=backend+'_'+condition
            result[key]={'resources':resources,'reference_evaluable':len(eligible),
                'correct':sum(r['prediction']==r['reference'] for r in eligible),'groups':stats,
                'known_wrong_same_unit_answers':[r['case_id'] for r in eligible if r['prediction']=='same_unit' and r['reference']!='same_unit'],
                'applied_true_edges_retained':sum(r['reference']=='same_unit' and r['prediction']=='same_unit' for r in applied),
                'applied_true_edges':sum(r['reference']=='same_unit' for r in applied),
                'unscored':[r['case_id'] for r in detail if r['reference'] is None],
                'details':detail,'datasets':{name:export_condition(name,run,raw,manifest) for name in manifest['datasets']}}
            decisions[key]={r['case_id']:r['prediction'] for r in raw}
    comparisons={}
    for backend in manifest['backends']:
        a,b=(decisions[backend+'_'+k] for k in manifest['conditions'])
        comparisons[backend]={'changed':[k for k in a if a[k]!=b[k]],
            'improved':[k for k in a if labels[k]['reference'] is not None and a[k]!=labels[k]['reference'] and b[k]==labels[k]['reference']],
            'regressed':[k for k in a if labels[k]['reference'] is not None and a[k]==labels[k]['reference'] and b[k]!=labels[k]['reference']]}
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_reuse_of_four_prior_comparisons',
        'reference_kind':'astra_model_reference_not_human_gold','selection_manifest_sha256':digest(DATA/'inputs.json'),
        'selection_reference_blind':True,'evaluation_is_independent':False,'cases':len(manifest['cases']),
        'applied_support_edges':sum(c['applied_component_support'] for c in manifest['cases']),
        'experiments':result,'same_prompt_paired_view_changes':comparisons,
        'actual_new_http_requests':sum(x['resources']['http_requests'] for x in result.values()),
        'candidate_evidence_files_verified':len(evidence),'new_astra_calls':0,'runtime_policy_changed':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,
        'view_effect_note':'Same short identity prompt and choice order; bridge condition changes source times and crops together. It does not isolate cropping alone.',
        'report_code_sha256':digest(Path(__file__))}
    (RUNS/'bridge_identity_report_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{'groups':x['groups'],'applied_true_edges_retained':x['applied_true_edges_retained'],
        'live_v4':{q:x['datasets']['live_v4']['guarded_policy'][q] for q in ('missed_unit_lower_bound','extra_anchor_lower_bound','known_false_merge_components')}} for k,x in result.items()},indent=2))


if __name__=='__main__':main()
