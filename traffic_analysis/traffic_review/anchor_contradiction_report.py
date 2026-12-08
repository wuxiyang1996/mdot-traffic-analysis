"""Explicitly post-hoc development of the selective box/mask contradiction rule."""
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

from .anchor_conflict import classify,guard_groups
from .anchor_grounding import DATA,OUTPUT,RUNS,read,rows
from .astra_identity_evaluate import evaluate,references
from .evidence import SourceStore
from .export import export
from .fuse_validated_candidates import fuse
from .live_report import audit_ledger
from .pair_accounting import build
from .prepare import digest


def replay(name,d,local):
    source=Path(d['source_data']);store=SourceStore(source);parent=Path(d['parent_pair_run']);ledger=Path(d['parent_ledger'])
    assert digest(parent/'results.jsonl')==d['pair_results_sha256']
    assert digest(ledger/'identity_graph.json')==d['pair_graph_sha256']
    graph=read(ledger/'identity_graph.json');states={r['event_id']:classify(r) for r in local}
    assert set(states)==set(store.events)
    derived,rejected=guard_groups(graph,rows(parent/'results.jsonl'),states)
    output=RUNS/f'anchor_contradiction_{name}_v1';pair=output/'pairs';pair.mkdir(parents=True,exist_ok=True)
    cfg=dict(read(parent/'config.json'),benchmark_kind='development_reuse',
        anchor_tool_run=str(OUTPUT),anchor_tool_results_sha256=digest(OUTPUT/'results.jsonl'),
        parent_results_sha256=d['pair_results_sha256'],rejected_anchor_groups=rejected,
        derivation_code_sha256=digest(Path(__file__).with_name('anchor_conflict.py')))
    text=''.join(json.dumps(r)+'\n' for r in derived)
    if (pair/'config.json').exists():assert read(pair/'config.json')==cfg and (pair/'results.jsonl').read_text()==text
    else:
        (pair/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');(pair/'results.jsonl').write_text(text)
    accounting=output/'accounting'
    if not (accounting/'dashboard_review.json').exists():build(pair,store,accounting)
    retained=read(accounting/'identity_graph.json')['components']
    assert {tuple(g['members']) for g in retained}=={tuple(g['members']) for g in graph['components']}-{tuple(g['members']) for g in rejected}
    assembly=output/'before_false_trigger'
    if not (assembly/'dashboard_review.json').exists():fuse(Path(d['type_run']),pair,accounting,assembly,data_dir=source)
    base=read(assembly/'dashboard_review.json');original=rows(assembly/'results.jsonl');decisions=[]
    for line,r in enumerate(local,1):
        if states[r['event_id']]!='spatial_conflict':continue
        assert not any(s['event_id']==r['event_id'] and s['task']=='event_validity' for s in original)
        evidence=r['conditions']['full960'];decisions.append({'case_id':'mask_conflict_'+r['event_id'].replace(':','_'),
            'event_id':r['event_id'],'task':'event_validity','prediction':'false_trigger',
            'decision_origin':'experimental_box_mask_spatial_conflict','model_calls':0,'tool_calls':1,'http_requests':0,
            'http_attempts':[],'calls':[],'identity_verified':False,'prediction_is_validated':False,
            'evidence':[dict(evidence['source_frame'],id='actual_anchor'),dict(evidence['mask_file'],id='native_masks')],
            'local_tool_source':{'path':str(OUTPUT/'results.jsonl'),'sha256':digest(OUTPUT/'results.jsonl'),
                                 'case_id':r['case_id']}})
    combined=output/'combined';combined.mkdir(exist_ok=True);entries=original+decisions
    new_cfg=dict(read(assembly/'config.json'),mode='combined_with_local_anchor_contradiction',
        benchmark_kind='development_reuse',policy_selection='posthoc_spatial_conflict_on_reused_data',
        requested_case_ids=[r['case_id'] for r in entries],
        source_runs={**read(assembly/'config.json')['source_runs'],str(OUTPUT):digest(OUTPUT/'results.jsonl')},
        contradiction_code_sha256=digest(Path(__file__)))
    if (combined/'config.json').exists():assert read(combined/'config.json')==new_cfg
    else:
        (combined/'config.json').write_text(json.dumps(new_cfg,indent=2)+'\n')
        (combined/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in entries))
        (combined/'source').mkdir(exist_ok=True)
        for file in ['fuse_validated_candidates.py','export.py','anchor_conflict.py','anchor_support.py','anchor_contradiction_report.py']:
            (combined/'source'/file).write_bytes(Path(__file__).with_name(file).read_bytes())
    if not (combined/'dashboard_review.json').exists():
        payload=export(combined,store,source/'geometry_audit.json',combined/'dashboard_review.json')
        payload['pair_review']=base['pair_review'];payload['selected_policy_resource_usage']=dict(base['selected_policy_resource_usage'],
            local_segmentation_images=len(local),new_http_requests_for_this_derivation=0,
            local_tool_note='Selected full-image condition from the saved experiment; no new inference during assembly.')
        payload['anchor_contradiction_review']={'states':states,'rejected_groups':rejected,
            'proposed_false_triggers':[r['event_id'] for r in decisions],'new_groups_activated':False,
            'benchmark_kind':'development_reuse','policy_selected_after_seeing_segmentation_results':True,
            'unresolved_is_not_false_trigger':True,'tool_results_sha256':digest(OUTPUT/'results.jsonl')}
        (combined/'dashboard_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    payload=audit_ledger(combined/'dashboard_review.json',source)
    scored=evaluate(Path(d['reference_package_for_later_scoring']),combined/'dashboard_review.json',output/'identity_scores.json')
    assert all(e['scenario']['provisional_mph'] is None for e in payload['events'] if e['event_id'] in {r['event_id'] for r in decisions})
    return {'states':states,'retained_groups':retained,'rejected_groups':rejected,
        'proposed_false_triggers':[r['event_id'] for r in decisions],'scores':scored['conditions']['scenario'],
        'dashboard':str(combined/'dashboard_review.json'),'dashboard_sha256':digest(combined/'dashboard_review.json'),
        'selected_route_local_images':len(local),'no_new_groups':True,'speed_invalidated_for_every_proposed_false_trigger':True}


def main():
    manifest=read(DATA/'inputs.json');raw=rows(OUTPUT/'results.jsonl');prior=read(RUNS/'anchor_grounding_report_v1.json')
    assert digest(OUTPUT/'results.jsonl')==prior['results_sha256'] and not prior['resources']['case_errors']
    assert len(raw)==len(manifest['cases'])
    result={};details=[]
    for name,d in manifest['datasets'].items():
        local=[r for r in raw if r['dataset']==name];out=replay(name,d,local)
        _,_,units,_,associations,_,_=references(Path(d['reference_package_for_later_scoring']))
        for r in local:
            a=associations[r['event_id']];label='vehicle_body' if a['association_status']=='matched_reference' else 'nonvehicle' if a['association_status']=='no_physical_vehicle' else None
            details.append({'case_id':r['case_id'],'dataset':name,'event_id':r['event_id'],'reference':label,
                            'state':out['states'][r['event_id']],'unit_reference_id':a['unit_reference_id']})
        out['known_invalid_retained_groups']=[g for g in out['retained_groups'] if
            any(associations[k]['association_status']=='no_physical_vehicle' for k in g['members']) or
            len({associations[k]['unit_reference_id'] for k in g['members']}-{None})>1]
        out['valid_same_unit_retained_groups']=sum(all(associations[k]['unit_reference_id'] is not None for k in g['members']) and
            len({associations[k]['unit_reference_id'] for k in g['members']})==1 for g in out['retained_groups'])
        before=prior['prior_conditions'][name]['scores'];out['before_scores']=before
        # Explicitly paired denominators: restored canonical identity is not a
        # fresh vehicle-class decision by a VLM.
        a={m['reference_id']:m for m in before['matches'] if m['association_unambiguous']}
        b={m['reference_id']:m for m in out['scores']['matches'] if m['association_unambiguous']};common=set(a)&set(b)
        out['paired_class_comparison']={'same_units':len(common),'before_correct':sum(a[k]['class_agrees'] for k in common),
            'after_correct':sum(b[k]['class_agrees'] for k in common),'new_type_model_calls':0}
        result[name]=out
    groups={label:{'n':sum(r['reference']==label for r in details),
        'flagged_conflict':sum(r['reference']==label and r['state']=='spatial_conflict' for r in details),
        'states':dict(Counter(r['state'] for r in details if r['reference']==label))} for label in ['vehicle_body','nonvehicle',None]}
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'posthoc_development_reuse',
        'reference_kind':'astra_model_reference_not_human_gold','policy_selected_after_results':True,
        'rule':'Use full-image segmentation. Flag a conflict only when a vehicle box is within three source pixels but no vehicle mask is within three. Missing detections remain unresolved. Withhold any whole prior group containing a conflict, then propose excluding the conflicting record. Never revive other groups.',
        'source_report_sha256':digest(RUNS/'anchor_grounding_report_v1.json'),'manifest_sha256':digest(DATA/'inputs.json'),
        'results_sha256':digest(OUTPUT/'results.jsonl'),'reference_groups':groups,'details':details,'datasets':result,
        'new_http_requests':0,'new_local_image_inferences':0,'new_astra_tasks':0,'actual_source_experiment_image_inferences':prior['resources']['local_image_inferences'],
        'selected_route_images':sum(d['selected_route_local_images'] for d in result.values()),
        'independent_validation':False,'runtime_policy_changed':False,'validated_for_automatic_updates':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,'uploaded':False,'pushed':False,'deployed':False,
        'guard_code_sha256':digest(Path(__file__).with_name('anchor_conflict.py')),'report_code_sha256':digest(Path(__file__))}
    (RUNS/'anchor_contradiction_report_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'reference_groups':groups,'datasets':{k:{q:v[q] for q in ['proposed_false_triggers','valid_same_unit_retained_groups','known_invalid_retained_groups']} for k,v in result.items()}},indent=2))


if __name__=='__main__':main()
