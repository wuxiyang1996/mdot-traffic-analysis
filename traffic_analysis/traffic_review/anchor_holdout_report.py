"""Audit and score the frozen six-minute anchor-conflict validation."""
import json
import math
import statistics
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from .anchor_tool import POLICY,assemble,read,rows,verify_policy
from .anchor_support import measure
from .anchor_conflict import classify
from .anchor_holdout_setup import BASE,CAPTURE,PACKAGE
from .astra_identity_evaluate import evaluate,pair_scores,references,task_scores
from .fuse_validated_candidates import fuse
from .identity_guard import assemble as assemble_qwen
from .live_report import audit_ledger
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')
TYPE=RUNS/'anchor_holdout_gemma_v6'
PAIRS=RUNS/'anchor_holdout_pairs_v6'
LEDGER=RUNS/'anchor_holdout_pair_accounting_v6'
DIRECT=RUNS/'anchor_holdout_direct_v6'
QWEN=RUNS/'anchor_holdout_qwen_v6'
QCOMBINED=RUNS/'anchor_holdout_qwen_combined_v6'
SEGMENT=RUNS/'anchor_holdout_segmentation_v6'
COMBINED=RUNS/'anchor_holdout_combined_v6'


def audit_http(run,policy,evidence):
    cfg=read(run/'config.json');raw=rows(run/'results.jsonl')
    key='case_id' if 'requested_case_ids' in cfg else 'pair_id';expected=cfg['requested_case_ids' if key=='case_id' else 'requested_pair_ids']
    assert len(raw)==len(expected) and {r[key] for r in raw}==set(expected)
    for name,sha in cfg['code_sha256'].items():assert digest(run/'source'/name)==sha
    def inspect(v):
        if isinstance(v,dict):
            if 'path' in v and 'sha256' in v:
                evidence[v['path']]=digest(Path(v['path']));assert evidence[v['path']]==v['sha256']
            for x in v.values():inspect(x)
        elif isinstance(v,list):
            for x in v:inspect(x)
    for r in raw:
        inspect(r);assert r['http_requests']==len(r['http_attempts'])
    journal=rows(run/'http_journal.jsonl');starts=[r for r in journal if r['event']=='started'];ends=[r for r in journal if r['event']=='finished']
    ids=[a['attempt_id'] for r in raw for a in r['http_attempts']]
    assert len(starts)==len(ends)==len(ids)==len(set(ids))
    assert {r['attempt_id'] for r in starts}=={r['attempt_id'] for r in ends}==set(ids)
    assert all(r['started_utc']>policy['frozen_utc'] for r in starts)
    latency=sorted(r['latency_s'] for r in raw)
    return {'records':len(raw),'case_errors':sum(bool(r.get('error')) for r in raw),'http_requests':len(ids),
        'unfinished_or_unbound_http_attempts':0,'model_operations':sum(r['model_calls'] for r in raw),
        'tool_calls':sum(r['tool_calls'] for r in raw),'median_latency_s':statistics.median(latency) if latency else None,
        'p95_latency_s':latency[math.ceil(.95*len(latency))-1] if latency else None,'results_sha256':digest(run/'results.jsonl')}


def audit_segmentation(policy,evidence):
    cfg=read(SEGMENT/'config.json');manifest=read(PACKAGE/'anchor_inputs/inputs.json');raw=rows(SEGMENT/'results.jsonl')
    assert cfg['manifest_sha256']==digest(PACKAGE/'anchor_inputs/inputs.json')
    expected={c['case_id']:c for c in manifest['cases']}
    assert len(raw)==len(expected) and {r['case_id'] for r in raw}==set(expected)==set(cfg['requested_case_ids'])
    for name,sha in cfg['code_sha256'].items():assert digest(SEGMENT/'source'/name)==sha
    assert digest(SEGMENT/'source/ultralytics_segmentation_predictor.py')==policy['native_mask_implementation_sha256']
    for row in raw:
        assert row['started_utc']>policy['frozen_utc'];assert row['state']==classify(row)
        c=expected[row['case_id']];f=c['source_frame'];evidence[f['path']]=digest(Path(f['path']));assert evidence[f['path']]==f['sha256']
        assert row['local_image_inferences'] in (0,1)
        if row.get('error'):continue
        p=row['conditions']['full960'];mf=p['mask_file'];evidence[mf['path']]=digest(Path(mf['path']));assert evidence[mf['path']]==mf['sha256']
        with np.load(mf['path'],allow_pickle=False) as z:check=measure(p['instances'],z['masks'],c['target_xy'],[0,0,640,480],False)
        for a,b in zip(p['instances'],check['instances']):
            for key in ['mask_distance_px','box_distance_px','mask_contains_anchor','crop_boundary_touch']:assert a[key]==b[key]
    latency=sorted(r['latency_s'] for r in raw)
    return {'records':len(raw),'case_errors':sum(bool(r.get('error')) for r in raw),
        'local_image_inferences':sum(r['local_image_inferences'] for r in raw),'http_requests':0,
        'median_latency_s':statistics.median(latency) if latency else None,
        'p95_latency_s':latency[math.ceil(.95*len(latency))-1] if latency else None,
        'states':dict(Counter(r['state'] for r in raw)),'results_sha256':digest(SEGMENT/'results.jsonl')}


def group_reference(graph,associations):
    result=[]
    for g in graph['components']:
        values=[associations[k] for k in g['members']];units={v['unit_reference_id'] for v in values}-{None}
        if any(v['association_status']=='no_physical_vehicle' for v in values):kind='contains_nonvehicle'
        elif len(units)>1:kind='different_real_vehicles'
        elif any(v['unit_reference_id'] is None for v in values):kind='unresolved'
        else:kind='same_vehicle'
        result.append(dict(g,reference_kind=kind,reference_units=sorted(units)))
    return result


def main():
    verify_policy();policy=read(PACKAGE/'frozen_policy.json');plan=read(PACKAGE/'pre_acquisition_plan.json');capture=read(CAPTURE/'capture.json')
    assert digest(POLICY)==plan['selection_policy_sha256']==policy['selection_policy_sha256']
    assert plan['created_utc']<capture['started_utc']<policy['frozen_utc']
    assert digest(PACKAGE/'pre_acquisition_plan.json')==policy['pre_acquisition_plan_sha256']
    code=Path(__file__).parent;data=CAPTURE/'review'
    for path,key in [(PACKAGE/'candidate_inputs.json','candidate_input_sha256'),(PACKAGE/'pairs/inputs.json','pair_input_sha256'),
        (CAPTURE/'capture.json','capture_receipt_sha256'),(CAPTURE/'window.mp4','source_video_sha256'),(data/'source_events.json','source_manifest_sha256')]:assert digest(path)==policy[key]
    assert digest(CAPTURE/'window.ts')==capture['transport_sha256']
    for name,sha in policy['runtime_code_sha256'].items():assert digest(code/name)==sha==digest(PACKAGE/'source'/name)
    assert digest(code.parent/'qwen_client.py')==policy['client_code_sha256']
    compatibility=read(PACKAGE/'wrapper_compatibility.json')
    assert compatibility['wrapper_code_sha256']==digest(code/'anchor_tool.py') and compatibility['checked_utc']<policy['frozen_utc']
    evidence={};resources={k:audit_http(run,policy,evidence) for k,run in [('types',TYPE),('pairs',PAIRS),('qwen_guard',QWEN)]}
    resources['segmentation']=audit_segmentation(policy,evidence)
    if not (DIRECT/'dashboard_review.json').exists():fuse(TYPE,PAIRS,LEDGER,DIRECT,PACKAGE/'frozen_policy.json',data)
    assemble_qwen(PACKAGE/'guard_inputs/inputs.json',QWEN,TYPE,QCOMBINED)
    assemble(PACKAGE/'anchor_inputs/inputs.json',SEGMENT,QCOMBINED/'accounting',TYPE,COMBINED)
    payloads={k:audit_ledger(path,data) for k,path in [('gemma_and_verified_pairs',DIRECT/'dashboard_review.json'),
        ('plus_qwen_guard',QCOMBINED/'dashboard_review.json'),('plus_anchor_contradiction',COMBINED/'combined/dashboard_review.json')]}
    scores={k:evaluate(PACKAGE,Path(p),RUNS/f'anchor_holdout_{k}_identity_v6.json') for k,p in
        [('gemma_and_verified_pairs',DIRECT/'dashboard_review.json'),('plus_qwen_guard',QCOMBINED/'dashboard_review.json'),('plus_anchor_contradiction',COMBINED/'combined/dashboard_review.json')]}
    conditions={'automatic':scores['gemma_and_verified_pairs']['conditions']['baseline'],
                **{k:v['conditions']['scenario'] for k,v in scores.items()}}
    task=task_scores(PACKAGE,TYPE,RUNS/'anchor_holdout_type_scores_v6.json');pairs=pair_scores(PACKAGE,PAIRS,RUNS/'anchor_holdout_pair_scores_v6.json')
    _,clips,units,segments,associations,provenance,receipts=references(PACKAGE)
    raw=rows(SEGMENT/'results.jsonl');details=[]
    for r in raw:
        a=associations[r['event_id']];label='vehicle_body' if a['association_status']=='matched_reference' else 'nonvehicle' if a['association_status']=='no_physical_vehicle' else None
        details.append({'case_id':r['case_id'],'event_id':r['event_id'],'reference':label,
            'reference_status':a['association_status'],'unit_reference_id':a['unit_reference_id'],'state':r['state'],'error':r.get('error')})
    excluded=[r for r in details if r['state']=='spatial_conflict'];physical=[r for r in excluded if r['reference']=='vehicle_body'];false=[r for r in details if r['reference']=='nonvehicle'];unresolved=[r for r in excluded if r['reference'] is None]
    grouped={name:group_reference(read(path/'identity_graph.json'),associations) for name,path in
        [('gemma_and_verified_pairs',LEDGER),('plus_qwen_guard',QCOMBINED/'accounting'),('plus_anchor_contradiction',COMBINED/'accounting')]}
    before,after=conditions['plus_qwen_guard'],conditions['plus_anchor_contradiction'];baseline=conditions['automatic']
    original_true={tuple(g['members']) for g in grouped['plus_qwen_guard'] if g['reference_kind']=='same_vehicle'}
    kept={tuple(g['members']) for g in grouped['plus_anchor_contradiction']}
    invalid=[g for g in grouped['plus_anchor_contradiction'] if g['reference_kind'] in ('contains_nonvehicle','different_real_vehicles')]
    paired={}
    for key in ['automatic','plus_qwen_guard']:
        a={r['reference_id']:r for r in conditions[key]['matches'] if r['association_unambiguous']};b={r['reference_id']:r for r in after['matches'] if r['association_unambiguous']};common=set(a)&set(b)
        paired[key]={'same_unambiguous_units':len(common),'before_class_correct':sum(a[k]['class_agrees'] for k in common),'after_class_correct':sum(b[k]['class_agrees'] for k in common)}
    final=payloads['plus_anchor_contradiction'];by_id={e['event_id']:e for e in final['events']}
    assert all(not by_id[r['event_id']]['scenario']['counted'] and by_id[r['event_id']]['scenario']['provisional_mph'] is None for r in excluded)
    assert all(by_id[r['event_id']]['scenario']['event_status']!='false_trigger' for r in details if r['state']=='unresolved')
    acceptance={'fewer_count_errors_than_automatic':after['matched_event_error_lower_bound']<baseline['matched_event_error_lower_bound'],
        'misses_not_increased_vs_gemma_qwen':after['missed_unit_lower_bound']<=before['missed_unit_lower_bound'],
        'no_known_real_vehicle_excluded':not physical,'no_unresolved_reference_excluded':not unresolved,
        'no_known_invalid_identity_groups':not invalid,'all_prior_true_groups_retained':original_true<=kept,
        'nonvehicle_reference_coverage':len(false),'correct_false_trigger_proposals':sum(r['reference']=='nonvehicle' for r in excluded),
        'false_trigger_recall':sum(r['reference']=='nonvehicle' for r in excluded)/len(false) if false else None,
        'false_trigger_check_inconclusive':not false or not any(r['reference']=='nonvehicle' for r in excluded)}
    acceptance['passes_observed_count_identity_false_trigger_checks']=all(acceptance[k] for k in
        ['fewer_count_errors_than_automatic','misses_not_increased_vs_gemma_qwen','no_known_real_vehicle_excluded',
         'no_unresolved_reference_excluded','no_known_invalid_identity_groups','all_prior_true_groups_retained']) and not acceptance['false_trigger_check_inconclusive'] and not any(r['case_errors'] for r in resources.values())
    prior={}
    for name,sha in [('anchor_contradiction_report_v1.json','73508451f29101f4fdcd06381a39f0ef325de3013b845aa4af75ecc0b93bb133'),
                     ('anchor_grounding_report_v1.json','57246cc821bb0b668630fb3a610d73fc0b516eb6d04be81e058cb7f3053f4642'),
                     ('guard_holdout_report_v5.json','cb00f83cb4064675be37f87a833b33e0fac15fe47bb25d8636411a6f501a442e')]:
        assert digest(RUNS/name)==sha;prior[name]=sha
    speed=[e['scenario']['provisional_mph'] for e in final['events'] if e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None]
    diagnostics=[]
    for name in ('diagnostic_104.json','diagnostic_pair_211_212.json'):
        path=PACKAGE/'live_v6'/name;diagnostic=read(path)
        assert diagnostic['candidate_outputs_seen'] is False and diagnostic['prior_reference_answers_seen'] is False
        paths=[f['sheet'] for f in diagnostic.get('inspected_evidence',[]) if 'sheet' in f]
        paths.extend(p for item in diagnostic.get('items',[]) for p in item['evidence'])
        files={p:digest(Path(p)) for p in paths}
        for f in diagnostic.get('inspected_evidence',[]):
            if 'sheet' in f:assert files[f['sheet']]==f['sha256']
        diagnostics.append({'path':str(path),'sha256':digest(path),'evidence_sha256':files,
            'outcome_selected':True,'primary_references_changed':False,'assessment':diagnostic})
    times=sorted(abs(m['crossing_time_error_s']) for m in after['matches'] if m['association_unambiguous'])
    eligible_types=[r for r in task['details'] if r['task']=='vehicle_class' and r['eligible']]
    definite_types=[r for r in eligible_types if r['baseline_class_was_definite']]
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'prospective_new_acquisition_same_camera',
        'reference_kind':'astra_model_reference_not_human_gold','human_review_required':False,'no_tuning_on_this_acquisition':True,
        'source_seconds':sum(c['duration_s'] for c in clips.values()),'reference_units':len(units),'reference_types':dict(Counter(u['vehicle_class'] for u in units.values())),
        'unresolved_reference_segments':segments,'reference_provenance':provenance,'association_provenance':receipts,
        'identity_conditions':conditions,'original_three_class_type_scores':task['tasks']['vehicle_class'],
        'type_routing_already_definite':policy['already_definite_queued'],'pair_stages':pairs['stages'],
        'anchor_details':details,'proposed_exclusions':excluded,'known_real_vehicle_exclusions':physical,
        'reference_groups':{str(label):{'n':sum(r['reference']==label for r in details),'states':dict(Counter(r['state'] for r in details if r['reference']==label))} for label in ['vehicle_body','nonvehicle',None]},
        'identity_groups':grouped,'paired_class_comparison':paired,'acceptance':acceptance,
        'resources':resources,'actual_new_http_requests':sum(r['http_requests'] for r in resources.values()),
        'actual_new_local_image_inferences':resources['segmentation']['local_image_inferences'],
        'astra_review_tasks':{'full_video_windows':3,'source_associations':3,'diagnostic_counterchecks':2,'total':8,
            'reused_reviewers':3,'internal_token_usage_exposed':False},
        'diagnostic_counterchecks':diagnostics,
        'type_record_changes':{'unit':'source_event_records_may_repeat_a_vehicle','eligible':len(eligible_types),
            'baseline_correct':sum(r['baseline_correct'] for r in eligible_types),
            'after_correct':sum(r['correct'] for r in eligible_types),
            'already_definite_regressions':sum(r['baseline_correct'] and not r['correct'] for r in definite_types),
            'already_definite_corrections':sum(not r['baseline_correct'] and r['correct'] for r in definite_types)},
        'crossing_time_error_summary':{'unambiguous_units':len(times),'median_absolute_s':statistics.median(times) if times else None,
            'p95_absolute_s':times[math.ceil(.95*len(times))-1] if times else None,'max_absolute_s':max(times) if times else None,
            'scope':'Source timestamp versus Astra front-crossing estimate on unambiguous matched units only.'},
        'flow':final['scenario_aggregates'],'provisional_speed_summary':{'estimates':len(speed),'median_mph':statistics.median(speed) if speed else None,'independent_speed_reference_available':False},
        'evidence_files_verified':len(evidence),'wrapper_compatibility':compatibility,'prior_report_hashes':prior,
        'dashboard':str(COMBINED/'combined/dashboard_review.json'),'dashboard_sha256':digest(COMBINED/'combined/dashboard_review.json'),
        'frozen_test_policy_sha256':digest(PACKAGE/'frozen_policy.json'),'selection_policy_sha256':digest(POLICY),
        'original_32_evaluated':False,'absolute_speed_validated':False,'camera_capture_wall_clock_verified':False,
        'runtime_policy_changed':False,'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False,
        'report_code_sha256':digest(Path(__file__))}
    (RUNS/'anchor_holdout_report_v6.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['reference_units','reference_types','acceptance','actual_new_http_requests','actual_new_local_image_inferences']},indent=2))


if __name__=='__main__':main()
