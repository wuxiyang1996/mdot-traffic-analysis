"""Score the frozen prospective JEV confirmation policy against blind Astra references."""
import json
import hashlib
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import anchor_point_review as point
from . import negative_confirmation as confirmation
from .anchor_holdout_report import audit_http, group_reference
from .astra_identity_evaluate import evaluate, pair_scores, references, task_scores
from .evidence import SourceStore
from .live_report import audit_ledger
from .negative_confirmation_report import derive
from .point_presence_assemble import assemble
from .presence_holdout_index import POLICY, PACKAGE, CAPTURE, verify_policy
from .presence_holdout_review import POINTS, POINT_RUN, CONFIRMATIONS, CONFIRM_RUN, rows
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')
TYPE=RUNS/'presence_holdout_gemma_v7'
PAIRS=RUNS/'presence_holdout_pairs_v7'
LEDGER=RUNS/'presence_holdout_pair_accounting_v7'
BASE=RUNS/'presence_holdout_base_v7'
GUARD=RUNS/'presence_holdout_qwen_v7'
QCOMBINED=RUNS/'presence_holdout_qwen_combined_v7'
INITIAL=RUNS/'presence_holdout_initial_v7'
DERIVED=RUNS/'presence_holdout_confirmed_point_v7'
FINAL=RUNS/'presence_holdout_combined_v7'


def read(path):return json.loads(path.read_text())


def diagnostic_summary(negatives, details, units):
    """Record a blinded, outcome-selected countercheck without replacing references."""
    path=RUNS/'presence_holdout_diagnostic_v7.json';diagnostic=read(path)
    selection=read(PACKAGE/'diagnostic_selection_receipt.json')
    inputs=read(PACKAGE/'diagnostic_inputs.json')
    assert selection['source_results_sha256']==digest(POINT_RUN/'results.jsonl')
    assert selection['inputs_sha256']==digest(PACKAGE/'diagnostic_inputs.json')
    assert selection['primary_references_replaced'] is False
    assert set(selection['case_ids'])=={c['case_id'] for c in inputs['cases']}
    assert {c['event_id'] for c in inputs['cases']}==negatives
    assert {r['event_id'] for r in diagnostic['items']}==negatives
    for key in ('previously_viewed_live_v7','candidate_outputs_seen','reference_answers_seen','historical_labels_seen'):
        assert diagnostic[key] is False
    primary={r['event_id']:r for r in details};comparison=[]
    for item in diagnostic['items']:
        ref=primary[item['event_id']];unit=units.get(ref['unit_reference_id'])
        assert item['video_sha256']==digest(CAPTURE/'window.mp4')
        comparison.append({'event_id':item['event_id'],'primary_presence':ref['reference'],
            'primary_type':unit['vehicle_class'] if unit else None,
            'diagnostic_point_feature':item['A'],'diagnostic_physical_part':item['B'],
            'diagnostic_type':item['C'],'reason':item['reason'],
            'final_exclusion_proposed':ref['exclusion_proposed']})
    return {'path':str(path),'sha256':digest(path),'reviewer':diagnostic['reviewer_agent'],
        'selection_receipt_sha256':digest(PACKAGE/'diagnostic_selection_receipt.json'),
        'selection':selection['selection'],'comparison':comparison,
        'primary_references_replaced':False,'primary_scores_changed':False,
        'interpretation':'Countercheck supports the physical-car exclusion failure at -40. '
            '234 has uncertain body/shadow membership versus primary pavement; '
            '537 is physical in both reviews but its type is uncertain versus primary truck. '
            'These disagreements are retained separately and do not supply independent speed truth.'}


def audit_recovered_points(policy,evidence):
    """Keep the interrupted, unanswered dispatch in accounting without inventing an end."""
    receipt=read(POINT_RUN/'interruption_recovery.json');cfg=read(POINT_RUN/'config.json')
    raw=rows(POINT_RUN/'results.jsonl');journal=rows(POINT_RUN/'http_journal.jsonl')
    for name,sha in cfg['code_sha256'].items():assert digest(POINT_RUN/'source'/name)==sha
    assert len(raw)==len(cfg['requested_case_ids']) and {r['case_id'] for r in raw}==set(cfg['requested_case_ids'])
    for name in ('results','journal'):
        path=POINT_RUN/('results.jsonl' if name=='results' else 'http_journal.jsonl')
        prefix=path.read_bytes()[:receipt[f'original_{name}_prefix_bytes']]
        assert hashlib.sha256(prefix).hexdigest()==receipt[f'original_{name}_prefix_sha256']
    def inspect(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                evidence[value['path']]=digest(Path(value['path']));assert evidence[value['path']]==value['sha256']
            for child in value.values():inspect(child)
        elif isinstance(value,list):
            for child in value:inspect(child)
    for row in raw:
        inspect(row);assert row['http_requests']==len(row['http_attempts'])
    bound=[a['attempt_id'] for r in raw for a in r['http_attempts']]
    starts=[r for r in journal if r['event']=='started'];ends=[r for r in journal if r['event']=='finished']
    interrupted={r['attempt_id'] for r in receipt['interrupted_attempts']}
    assert len(bound)==len(set(bound))==len(ends)
    assert set(bound)=={r['attempt_id'] for r in ends}
    assert len(starts)==len(bound)+len(interrupted)
    assert {r['attempt_id'] for r in starts}==set(bound)|interrupted
    assert set(bound).isdisjoint(interrupted)
    assert all(r['started_utc']>policy['frozen_utc'] for r in starts)
    resumed=[r for r in raw if r['case_id'] in receipt['remaining_case_ids']]
    assert len(resumed)==len(receipt['remaining_case_ids'])
    assert all(r['started_utc']>receipt['recorded_utc'] for r in resumed)
    latency=sorted(r['latency_s'] for r in raw)
    return {'records':len(raw),'case_errors':sum(bool(r.get('error')) for r in raw),
        'http_requests':len(starts),'completed_result_http_requests':len(bound),
        'unfinished_or_unbound_http_attempts':len(interrupted),'documented_interrupted_http_attempts':len(interrupted),
        'unexpected_unbound_http_attempts':0,'model_operations':sum(r['model_calls'] for r in raw),
        'tool_calls':sum(r['tool_calls'] for r in raw),'median_latency_s':statistics.median(latency),
        'p95_latency_s':latency[math.ceil(.95*len(latency))-1],
        'latency_scope':'Completed case records; interrupted dispatch latency and response are unavailable.',
        'results_sha256':digest(POINT_RUN/'results.jsonl'),
        'recovery_receipt_sha256':digest(POINT_RUN/'interruption_recovery.json')}


def main():
    verify_policy();policy=read(PACKAGE/'frozen_policy.json');plan=read(PACKAGE/'pre_acquisition_plan.json');capture=read(CAPTURE/'capture.json')
    assert digest(POLICY)==plan['selection_policy_sha256']==policy['selection_policy_sha256']
    assert plan['created_utc']<capture['started_utc']<policy['frozen_utc']
    assert digest(PACKAGE/'pre_acquisition_plan.json')==policy['pre_acquisition_plan_sha256']
    data=CAPTURE/'review';code=Path(__file__).parent
    for path,key in ((PACKAGE/'candidate_inputs.json','candidate_input_sha256'),(PACKAGE/'pairs/inputs.json','pair_input_sha256'),
        (CAPTURE/'capture.json','capture_receipt_sha256'),(CAPTURE/'window.mp4','source_video_sha256'),(data/'source_events.json','source_manifest_sha256')):
        assert digest(path)==policy[key]
    assert digest(CAPTURE/'window.ts')==capture['transport_sha256']
    for name,sha in policy['runtime_code_sha256'].items():assert digest(code/name)==digest(PACKAGE/'source'/name)==sha
    compatibility=read(PACKAGE/'wrapper_compatibility.json')
    assert compatibility['wrapper_sha256']==digest(code/'presence_holdout_review.py')
    assert compatibility['checked_utc']<policy['frozen_utc']
    evidence={};resources={key:audit_http(run,policy,evidence) for key,run in
        (('types',TYPE),('pairs',PAIRS),('qwen_guard',GUARD),('conditional_confirmation',CONFIRM_RUN))}
    resources['initial_points']=audit_recovered_points(policy,evidence)
    points=read(POINTS/'inputs.json');raw=rows(POINT_RUN/'results.jsonl');checks=rows(CONFIRM_RUN/'results.jsonl')
    assert read(POINT_RUN/'config.json')['manifest_sha256']==digest(POINTS/'inputs.json')
    assert read(CONFIRM_RUN/'config.json')['manifest_sha256']==digest(CONFIRMATIONS/'inputs.json')
    assert read(CONFIRMATIONS/'inputs.json')['selection_policy_sha256']==digest(POLICY)
    negatives={r['event_id'] for r in raw if not r.get('error') and r['prediction']=='nonvehicle'}
    assert {r['event_id'] for r in checks}==negatives
    source_cases={c['case_id']:c for c in points['cases']};confirm_cases={c['case_id']:c for c in read(CONFIRMATIONS/'inputs.json')['cases']}
    raw_by_event={r['event_id']:r for r in raw};store=SourceStore(data);rendered=0
    for row in raw:
        case=source_cases[row['case_id']];source=case['source_frame']
        assert digest(Path(source['path']))==source['sha256']
        pixels,meta=store.frame(case['session'],source['session_time_s'])
        assert meta['source_id']==source['source_id'];np.testing.assert_array_equal(pixels,cv2.imread(source['path']))
        if row.get('error'):continue
        assert len(row['evidence'])==2 and len(row['calls'])==1
        assert row['calls'][0]['prompt']==point.prompt(case,point.ordered_options(case['case_id']))
        assert list(row['calls'][0]['options'].items())==list(point.ordered_options(case['case_id']).items())
        for i,frame in enumerate(row['evidence']):
            expected=point.render(pixels,case['target_xy'],frame['source_box_pixels'],'SAME FRAME CROP' if i else 'FULL ANCHOR')
            np.testing.assert_array_equal(expected,cv2.imread(frame['path']));rendered+=1
    for row in checks:
        case=confirm_cases[row['case_id']]
        if row.get('error'):continue
        assert len(row['evidence'])==2 and len(row['calls'])==1 and row['tool_calls']==0
        assert row['calls'][0]['prompt']==confirmation.prompt(case,confirmation.ordered_options(case['case_id']))
        assert list(row['calls'][0]['options'].items())==list(confirmation.ordered_options(case['case_id']).items())
        original=raw_by_event[row['event_id']]['evidence']
        assert [f['sha256'] for f in row['evidence']]==[f['sha256'] for f in original]
        rendered+=len(row['evidence'])
    for run,inputs in ((POINT_RUN,POINTS/'inputs.json'),(CONFIRM_RUN,CONFIRMATIONS/'inputs.json')):
        context=read(run/'prospective_context.json')
        assert context['actual_scope']=='prospective_new_acquisition_same_camera'
        assert context['selection_policy_sha256']==digest(POLICY) and context['source_inputs_sha256']==digest(inputs)
    assemble(POINTS/'inputs.json',POINT_RUN,QCOMBINED/'accounting',TYPE,INITIAL)
    combined=derive({'point_run':str(POINT_RUN)},CONFIRM_RUN,DERIVED)
    assemble(POINTS/'inputs.json',DERIVED,QCOMBINED/'accounting',TYPE,FINAL)
    for output in (INITIAL,FINAL):
        path=output/'combined/dashboard_review.json';payload=read(path);usage=payload['selected_policy_resource_usage']
        extra=resources['initial_points']['documented_interrupted_http_attempts']
        if 'documented_interrupted_http_requests' not in usage:
            usage['completed_result_http_requests']=usage['http_requests']
            usage['http_requests']+=extra;usage['documented_interrupted_http_requests']=extra
            usage['note']+=' Includes the recorded initial-point dispatch interrupted before a response was saved.'
            payload['interruption_recovery']={'path':str(POINT_RUN/'interruption_recovery.json'),
                'sha256':digest(POINT_RUN/'interruption_recovery.json'),'response_completion_unknown_to_client':True}
            path.write_text(json.dumps(payload,indent=2)+'\n')
        else:assert usage['http_requests']==usage['completed_result_http_requests']+extra
    paths={'gemma_and_verified_pairs':BASE/'dashboard_review.json','plus_qwen_guard':QCOMBINED/'dashboard_review.json',
        'plus_initial_jev':INITIAL/'combined/dashboard_review.json','plus_conditional_jev':FINAL/'combined/dashboard_review.json'}
    payloads={name:audit_ledger(path,data) for name,path in paths.items()}
    scores={name:evaluate(PACKAGE,path,RUNS/f'presence_holdout_{name}_identity_v7.json') for name,path in paths.items()}
    conditions={'automatic':scores['gemma_and_verified_pairs']['conditions']['baseline'],
        **{name:score['conditions']['scenario'] for name,score in scores.items()}}
    task=task_scores(PACKAGE,TYPE,RUNS/'presence_holdout_type_scores_v7.json')
    pairs=pair_scores(PACKAGE,PAIRS,RUNS/'presence_holdout_pair_scores_v7.json')
    _,clips,units,segments,associations,provenance,receipts=references(PACKAGE)
    assert set(associations)=={r['event_id'] for r in raw}==set(store.events)
    confirmed={r['event_id']:r for r in checks};derived={r['event_id']:r for r in combined};details=[]
    for row in raw:
        key=row['event_id'];a=associations[key];check=confirmed.get(key)
        label='vehicle_body' if a['unit_reference_id'] else 'nonvehicle' if a['association_status']=='no_physical_vehicle' else 'unresolved'
        details.append({'event_id':key,'reference':label,'reference_status':a['association_status'],
            'unit_reference_id':a['unit_reference_id'],'target_feature':a.get('target_feature'),
            'initial_prediction':row['prediction'],'initial_error':row.get('error'),
            'confirmation_prediction':check['prediction'] if check else None,
            'confirmation_error':check.get('error') if check else None,
            'final_presence_prediction':derived[key]['prediction'],
            'exclusion_proposed':not derived[key].get('error') and derived[key]['prediction']=='nonvehicle'})
    excluded=[r for r in details if r['exclusion_proposed']];physical=[r for r in excluded if r['reference']=='vehicle_body']
    false=[r for r in details if r['reference']=='nonvehicle'];unresolved=[r for r in excluded if r['reference']=='unresolved']
    grouped={name:group_reference(read(path/'identity_graph.json'),associations) for name,path in
        (('gemma_and_verified_pairs',LEDGER),('plus_qwen_guard',QCOMBINED/'accounting'),
         ('plus_initial_jev',INITIAL/'accounting'),('plus_conditional_jev',FINAL/'accounting'))}
    before=conditions['plus_qwen_guard'];after=conditions['plus_conditional_jev'];baseline=conditions['automatic']
    true_groups={tuple(g['members']) for g in grouped['plus_qwen_guard'] if g['reference_kind']=='same_vehicle'}
    kept={tuple(g['members']) for g in grouped['plus_conditional_jev']}
    invalid=[g for g in grouped['plus_conditional_jev'] if g['reference_kind'] in ('contains_nonvehicle','different_real_vehicles')]
    paired={}
    for name in ('automatic','plus_qwen_guard','plus_initial_jev'):
        a={r['reference_id']:r for r in conditions[name]['matches'] if r['association_unambiguous']}
        b={r['reference_id']:r for r in after['matches'] if r['association_unambiguous']};common=set(a)&set(b)
        paired[name]={'same_unambiguous_units':len(common),'before_class_correct':sum(a[k]['class_agrees'] for k in common),
            'after_class_correct':sum(b[k]['class_agrees'] for k in common)}
    final=payloads['plus_conditional_jev'];by_id={e['event_id']:e for e in final['events']}
    for row in excluded:
        assert not by_id[row['event_id']]['scenario']['counted'] and by_id[row['event_id']]['scenario']['provisional_mph'] is None
    for group in grouped['plus_conditional_jev']:
        for key in group['members']:assert by_id[key]['scenario']['provisional_mph'] is None
    acceptance={'fewer_count_errors_than_automatic':after['matched_event_error_lower_bound']<baseline['matched_event_error_lower_bound'],
        'misses_not_increased_vs_gemma_qwen':after['missed_unit_lower_bound']<=before['missed_unit_lower_bound'],
        'no_known_real_vehicle_excluded':not physical,'no_unresolved_reference_excluded':not unresolved,
        'no_known_invalid_identity_groups':not invalid,'all_prior_true_groups_retained':true_groups<=kept,
        'nonvehicle_reference_coverage':len(false),'correct_false_trigger_proposals':sum(r['reference']=='nonvehicle' for r in excluded),
        'false_trigger_recall':sum(r['reference']=='nonvehicle' for r in excluded)/len(false) if false else None,
        'false_trigger_check_inconclusive':not false,
        'at_least_one_correct_false_trigger_proposal':any(r['reference']=='nonvehicle' for r in excluded)}
    acceptance['passes_observed_count_identity_false_trigger_checks']=all(acceptance[k] for k in
        ('fewer_count_errors_than_automatic','misses_not_increased_vs_gemma_qwen','no_known_real_vehicle_excluded',
         'no_unresolved_reference_excluded','no_known_invalid_identity_groups','all_prior_true_groups_retained')) \
        and not acceptance['false_trigger_check_inconclusive'] and acceptance['at_least_one_correct_false_trigger_proposal'] \
        and not any(r['case_errors'] for r in resources.values())
    eligible=[r for r in task['details'] if r['task']=='vehicle_class' and r['eligible']]
    definite=[r for r in eligible if r['baseline_class_was_definite']]
    speeds=[e['scenario']['provisional_mph'] for e in final['events'] if e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None]
    timing=[]
    for match in after['matches']:
        if not match['association_unambiguous']:continue
        ref=units[match['reference_id']];t=by_id[match['event_id']]['session_time_s']
        offset=ref['session_time_s']-ref['crossing_clip_time_s'];lo,hi=[v+offset for v in ref['crossing_bracket_s']]
        timing.append({'event_id':match['event_id'],'reference_id':match['reference_id'],
            'source_time_s':t,'reference_bracket_s':[lo,hi],
            'distance_outside_reference_bracket_s':max(lo-t,0,t-hi),
            'absolute_estimated_crossing_error_s':abs(match['crossing_time_error_s'])})
    errors=sorted(r['absolute_estimated_crossing_error_s'] for r in timing)
    prior=read(RUNS/'negative_confirmation_integrity_v1.json')
    assert digest(RUNS/'negative_confirmation_report_v1.json')==prior['report_sha256']
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'prospective_new_acquisition_same_camera',
        'reference_kind':'astra_model_reference_not_human_gold','human_review_required':False,'no_tuning_on_this_acquisition':True,
        'source_seconds':sum(c['duration_s'] for c in clips.values()),'source_events':len(raw),'reference_units':len(units),
        'reference_types':dict(Counter(u['vehicle_class'] for u in units.values())),
        'reference_provenance':provenance,'association_provenance':receipts,'unresolved_reference_segments':segments,
        'reference_refinement':read(PACKAGE/'live_v7/reference_merge_receipt.json'),
        'identity_conditions':conditions,'identity_groups':grouped,'acceptance':acceptance,
        'original_three_class_type_scores':task['tasks']['vehicle_class'],'type_routing_already_definite':policy['already_definite_queued'],
        'pair_stages':pairs['stages'],'presence_details':details,'proposed_exclusions':excluded,
        'known_real_vehicle_exclusions':physical,'unresolved_reference_exclusions':unresolved,
        'reference_presence_groups':{label:{'n':sum(r['reference']==label for r in details),
            'initial_predictions':dict(Counter(r['initial_prediction'] for r in details if r['reference']==label)),
            'final_predictions':dict(Counter(r['final_presence_prediction'] for r in details if r['reference']==label))}
            for label in ('vehicle_body','nonvehicle','unresolved')},
        'confirmation_ablation':{'routed_events':len(checks),
            'restored_event_ids':[r['event_id'] for r in details if r['event_id'] in negatives and not r['exclusion_proposed']],
            'kept_nonvehicle_proposals':[r['event_id'] for r in excluded]},
        'paired_class_comparison':paired,'point_type_decisions_applied':False,
        'type_record_changes':{'unit':'source_event_records_may_repeat_a_vehicle','eligible':len(eligible),
            'baseline_correct':sum(r['baseline_correct'] for r in eligible),'after_correct':sum(r['correct'] for r in eligible),
            'already_definite_eligible':len(definite),'already_definite_regressions':sum(r['baseline_correct'] and not r['correct'] for r in definite),
            'already_definite_corrections':sum(not r['baseline_correct'] and r['correct'] for r in definite)},
        'resources':resources,'actual_new_http_requests':sum(r['http_requests'] for r in resources.values()),
        'interruption_recovery':read(POINT_RUN/'interruption_recovery.json'),
        'astra_review_tasks':{'full_video_windows':3,'source_only_timing_refinements':3,'cross_window_source_associations':3,
            'outcome_selected_diagnostic':1,'total':10,'independent_primary_references':3,
            'reused_primary_reviewers':3,'diagnostic_reviewer_first_view_of_this_acquisition':True,
            'internal_token_usage_exposed':False},
        'diagnostic':diagnostic_summary(negatives,details,units),
        'crossing_time_details':timing,'crossing_time_error_summary':{'unambiguous_units':len(errors),
            'median_absolute_s':statistics.median(errors) if errors else None,
            'p95_absolute_s':errors[math.ceil(.95*len(errors))-1] if errors else None,
            'inside_reference_bracket':sum(r['distance_outside_reference_bracket_s']<=.001 for r in timing),
            'scope':'Compared with Astra front-crossing estimates and cited source-frame brackets; not independent timing ground truth.'},
        'flow':final['scenario_aggregates'],'provisional_speed_summary':{'estimates':len(speeds),
            'median_mph':statistics.median(speeds) if speeds else None,'independent_speed_reference_available':False},
        'evidence_files_verified':len(evidence),'point_source_frames_redecoded':len(raw),
        'point_and_confirmation_input_images_verified':rendered,'wrapper_compatibility':compatibility,
        'prior_development_report_sha256':prior['report_sha256'],
        'dashboard':str(paths['plus_conditional_jev']),'dashboard_sha256':digest(paths['plus_conditional_jev']),
        'frozen_test_policy_sha256':digest(PACKAGE/'frozen_policy.json'),'selection_policy_sha256':digest(POLICY),
        'original_32_evaluated':False,'absolute_speed_validated':False,'camera_capture_wall_clock_verified':False,
        'runtime_policy_changed':False,'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False,
        'report_code_sha256':digest(Path(__file__))}
    (RUNS/'presence_holdout_report_v7.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('reference_units','reference_types','acceptance','actual_new_http_requests','confirmation_ablation')},indent=2))


if __name__=='__main__':main()
