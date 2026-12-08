"""Score source-anchor support and replay the predeclared whole-group veto."""
import itertools
import json
import statistics
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from .anchor_grounding import DATA,OUTPUT,RUNS,REGIONS,read,rows
from .anchor_guard import apply_guard
from .anchor_support import measure,supported
from .astra_identity_evaluate import evaluate,references
from .evidence import SourceStore
from .fuse_validated_candidates import fuse
from .live_report import audit_ledger
from .pair_accounting import build
from .prepare import digest


def replay(dataset,definition,support,tag):
    parent=Path(definition['parent_pair_run']);ledger=Path(definition['parent_ledger'])
    graph=read(ledger/'identity_graph.json');original=rows(parent/'results.jsonl')
    assert digest(parent/'results.jsonl')==definition['pair_results_sha256']
    assert digest(ledger/'identity_graph.json')==definition['pair_graph_sha256']
    type_run=Path(definition['type_run']);assert digest(type_run/'results.jsonl')==definition['type_results_sha256']
    derived,rejected=apply_guard(graph,original,support)
    output=RUNS/f'anchor_guard_{tag}_{dataset}';pair=output/'pairs';pair.mkdir(parents=True,exist_ok=True)
    cfg=dict(read(parent/'config.json'),benchmark_kind='development_reuse',
        anchor_tool_results_sha256=digest(OUTPUT/'results.jsonl'),anchor_tool_run=str(OUTPUT),
        parent_results_sha256=definition['pair_results_sha256'],anchor_support_condition=tag,
        rejected_anchor_groups=rejected,derivation_code_sha256=digest(Path(__file__).with_name('anchor_guard.py')))
    cf=pair/'config.json';text=''.join(json.dumps(r)+'\n' for r in derived)
    if cf.exists():
        assert read(cf)==cfg and (pair/'results.jsonl').read_text()==text
    else:
        cf.write_text(json.dumps(cfg,indent=2)+'\n');(pair/'results.jsonl').write_text(text)
    source=Path(definition['source_data']);store=SourceStore(source);accounting=output/'accounting'
    if not (accounting/'dashboard_review.json').exists():build(pair,store,accounting)
    after=read(accounting/'identity_graph.json')
    expected={tuple(g['members']) for g in graph['components']}-{tuple(g['members']) for g in rejected}
    assert {tuple(g['members']) for g in after['components']}==expected
    combined=output/'combined'
    if not (combined/'dashboard_review.json').exists():
        payload=fuse(type_run,pair,accounting,combined,data_dir=source)
        payload['anchor_grounding_review']={'condition':tag,'tool_run':str(OUTPUT),
            'tool_results_sha256':digest(OUTPUT/'results.jsonl'),'rejected_groups':rejected,
            'new_groups_activated':False,'false_trigger_deletions_added':False,'benchmark_kind':'development_reuse'}
        (combined/'dashboard_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    payload=audit_ledger(combined/'dashboard_review.json',source)
    scored=evaluate(Path(definition['reference_package_for_later_scoring']),combined/'dashboard_review.json',output/'identity_scores.json')
    return {'retained_groups':after['components'],'rejected_groups':rejected,
        'scores':scored['conditions']['scenario'],'dashboard':str(combined/'dashboard_review.json'),
        'dashboard_sha256':digest(combined/'dashboard_review.json'),'flow':payload['scenario_aggregates'],
        'selected_route_anchor_inferences':len({k for g in graph['components'] for k in g['members']}),
        'new_candidate_http_requests':0,'new_groups_activated':False,'false_trigger_deletions_added':False}


def main():
    manifest=read(DATA/'inputs.json');cfg=read(OUTPUT/'config.json');raw=rows(OUTPUT/'results.jsonl')
    assert cfg['manifest_sha256']==digest(DATA/'inputs.json')
    assert len(raw)==len(cfg['requested_case_ids']) and {r['case_id'] for r in raw}==set(cfg['requested_case_ids'])
    for name,sha in manifest['code_sha256'].items():assert digest(OUTPUT/'source'/name)==sha==digest(DATA/'source'/name)
    source_by_id={c['case_id']:c for c in manifest['cases']};labels={};originals={};groups={};reference_receipts={}
    for name,d in manifest['datasets'].items():
        _,_,units,_,associations,provenance,receipts=references(Path(d['reference_package_for_later_scoring']))
        reference_receipts[name]={'enumeration':provenance,'associations':receipts}
        graph=read(Path(d['parent_ledger'])/'identity_graph.json');groups[name]=graph['components']
        for c in manifest['cases']:
            if c['dataset']!=name:continue
            a=associations[c['event_id']];status=a['association_status']
            label='vehicle_body' if status=='matched_reference' else 'nonvehicle' if status=='no_physical_vehicle' else None
            front=a.get('anchor_marks_vehicle_front')
            if front is None:front={'vehicle_front':True,'later_vehicle_part':False}.get(a.get('target_feature'))
            labels[c['case_id']]={'reference':label,'unit':a['unit_reference_id'],
                'front':front,'reference_status':status}
        # The prior selected dashboard is retained alongside its parent ledger.
        previous=Path(d['parent_ledger']).parent
        previous=previous/'dashboard_review.json' if (previous/'dashboard_review.json').exists() else previous/'combined/dashboard_review.json'
        scored=evaluate(Path(d['reference_package_for_later_scoring']),previous,OUTPUT/f'prior_{name}_identity_scores.json')
        originals[name]={'dashboard':str(previous),'dashboard_sha256':digest(previous),'scores':scored['conditions']['scenario']}
    files={};counts=Counter()
    for row in raw:
        c=source_by_id[row['case_id']];frame=c['source_frame']
        assert digest(Path(frame['path']))==frame['sha256'];files[frame['path']]=frame['sha256']
        assert row['completed_utc']>manifest['frozen_utc']
        counts['local_image_inferences']+=row['local_image_inferences'];counts['case_errors']+=bool(row.get('error'))
        for condition,pred in row['conditions'].items():
            mf=pred['mask_file'];assert digest(Path(mf['path']))==mf['sha256'];files[mf['path']]=mf['sha256']
            with np.load(mf['path'],allow_pickle=False) as z:
                reproduced=measure(pred['instances'],z['masks'],c['target_xy'],REGIONS[condition],condition=='road960')
            # Recompute every footprint distance from saved native-pixel masks.
            for a,b in zip(pred['instances'],reproduced['instances']):
                for key in ('mask_distance_px','box_distance_px','mask_contains_anchor','crop_boundary_touch'):
                    assert a[key]==b[key]
    result={}
    for view,footprint,radius in itertools.product(manifest['regions'],manifest['footprints'],manifest['radii_source_pixels']):
        tag=f'{view}_{footprint}_r{radius}';detail=[]
        for row in raw:
            detail.append(dict(case_id=row['case_id'],dataset=row['dataset'],event_id=row['event_id'],
                supported=supported(row,view,footprint,radius),error=row.get('error'),**labels[row['case_id']]))
        summary={label:{'n':sum(r['reference']==label for r in detail),
            'supported':sum(r['reference']==label and r['supported'] for r in detail)} for label in ('vehicle_body','nonvehicle')}
        summary['fronts']={'n':sum(r['reference']=='vehicle_body' and r['front'] is True for r in detail),
            'supported':sum(r['reference']=='vehicle_body' and r['front'] is True and r['supported'] for r in detail)}
        summary['later_parts']={'n':sum(r['reference']=='vehicle_body' and r['front'] is False for r in detail),
            'supported':sum(r['reference']=='vehicle_body' and r['front'] is False and r['supported'] for r in detail)}
        datasets={}
        for name,d in manifest['datasets'].items():
            local=[r for r in detail if r['dataset']==name];support={r['event_id']:r['supported'] for r in local}
            applied=replay(name,d,support,tag);by_id={r['event_id']:r for r in local}
            def classify(g):
                refs=[by_id[k] for k in g['members']];units={r['unit'] for r in refs}-{None}
                if any(r['reference']=='nonvehicle' for r in refs):return 'contains_nonvehicle'
                if any(r['reference'] is None for r in refs):return 'unresolved'
                if len(units)>1:return 'different_vehicles'
                return 'same_vehicle'
            retained={tuple(g['members']) for g in applied['retained_groups']}
            group_rows=[dict(g,reference_kind=classify(g),retained=tuple(g['members']) in retained) for g in groups[name]]
            applied.update(group_details=group_rows,true_groups=sum(g['reference_kind']=='same_vehicle' for g in group_rows),
                true_groups_retained=sum(g['reference_kind']=='same_vehicle' and g['retained'] for g in group_rows),
                invalid_groups_retained=sum(g['reference_kind'] in ('contains_nonvehicle','different_vehicles') and g['retained'] for g in group_rows))
            datasets[name]=applied
        result[tag]={'support_summary':summary,'unscored_case_ids':[r['case_id'] for r in detail if r['reference'] is None],
            'details':detail,'datasets':datasets}
    receipt={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_reuse',
        'reference_kind':'astra_model_reference_not_human_gold','selection_reference_blind':True,
        'independent_validation':False,'cases':len(raw),'references':reference_receipts,
        'primary_condition':'full960_mask_r3','experiments':result,'prior_conditions':originals,
        'resources':dict(counts,source_retrieval_operations=manifest['source_retrieval_operations'],
            new_candidate_http_requests=0,new_astra_tasks=0,median_case_latency_s=statistics.median(r['latency_s'] for r in raw)),
        'results_sha256':digest(OUTPUT/'results.jsonl'),'manifest_sha256':digest(DATA/'inputs.json'),
        'source_and_mask_files_verified':len(files),'original_32_evaluated':False,'absolute_speed_validated':False,
        'runtime_policy_changed':False,'uploaded':False,'pushed':False,'deployed':False,
        'report_code_sha256':digest(Path(__file__)),'guard_code_sha256':digest(Path(__file__).with_name('anchor_guard.py'))}
    (RUNS/'anchor_grounding_report_v1.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:{'support':v['support_summary'],'datasets':{d:{q:x[q] for q in ['true_groups','true_groups_retained','invalid_groups_retained']} for d,x in v['datasets'].items()}} for k,v in result.items()},indent=2))


if __name__=='__main__':main()
