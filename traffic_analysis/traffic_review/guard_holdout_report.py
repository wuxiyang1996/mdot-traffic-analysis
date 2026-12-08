"""Audit the prospective identity guard comparison without further inference."""
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import evaluate, pair_scores, references, task_scores
from .evidence import SourceStore
from .fuse_validated_candidates import fuse
from .guard_validation import BASE, CAPTURE, PACKAGE, read
from .identity_guard import POLICY, assemble, verify_policy
from .live_report import audit_ledger, audit_run, rows
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')
TYPE=RUNS/'guard_holdout_gemma_v5'
PAIRS=RUNS/'guard_holdout_pairs_v5'
LEDGER=RUNS/'guard_holdout_pair_accounting_v5'
DIRECT=RUNS/'guard_holdout_direct_v5'
GUARDS={
    'qwen_bridge':('qwen','bridge_roi',RUNS/'guard_qwen_v5',RUNS/'guard_qwen_combined_v5'),
    'jev_anchors':('jev','saved_anchors',RUNS/'guard_jev_v5',RUNS/'guard_jev_combined_v5')}


def audit_guard(run,policy,evidence,inputs):
    config=read(run/'config.json');raw=rows(run/'results.jsonl')
    assert config['manifest_sha256']==digest(PACKAGE/'guard_inputs/inputs.json')
    expected={c['case_id'] for c in inputs['cases']}
    assert len(raw)==len(expected) and {r['case_id'] for r in raw}==expected==set(config['requested_case_ids'])
    for name,sha in config['code_sha256'].items():assert digest(run/'source'/name)==sha
    for r in raw:
        assert r['http_requests']==len(r['http_attempts'])
        assert r['model_calls']<=1 and r['tool_calls']<=1
        for f in r['evidence']:
            evidence[f['path']]=digest(Path(f['path']));assert evidence[f['path']]==f['sha256']
    journal=rows(run/'http_journal.jsonl')
    starts=[r for r in journal if r['event']=='started'];finishes=[r for r in journal if r['event']=='finished']
    ids=[a['attempt_id'] for r in raw for a in r['http_attempts']]
    assert len(starts)==len(finishes)==len(ids)==len(set(ids))
    assert {r['attempt_id'] for r in starts}=={r['attempt_id'] for r in finishes}==set(ids)
    assert all(r['started_utc']>policy['frozen_utc'] for r in starts)
    latency=sorted(r['latency_s'] for r in raw)
    return {'records':len(raw),'case_errors':sum(bool(r.get('error')) for r in raw),
        'error_case_ids':[r['case_id'] for r in raw if r.get('error')],
        'http_requests':len(starts),'unfinished_or_unbound_http_attempts':0,
        'model_operations':sum(r['model_calls'] for r in raw),'tool_calls':sum(r['tool_calls'] for r in raw),
        'median_latency_s':statistics.median(latency) if latency else None,
        'p95_latency_s':latency[math.ceil(.95*len(latency))-1] if latency else None,
        'results_sha256':digest(run/'results.jsonl')}


def paired_classes(a,b):
    before={r['reference_id']:r for r in a['matches'] if r['association_unambiguous']}
    after={r['reference_id']:r for r in b['matches'] if r['association_unambiguous']}
    common=sorted(set(before)&set(after))
    return {'same_unambiguous_units':len(common),'before_correct':sum(before[k]['class_agrees'] for k in common),
        'after_correct':sum(after[k]['class_agrees'] for k in common),
        'improved':[k for k in common if not before[k]['class_agrees'] and after[k]['class_agrees']],
        'regressed':[k for k in common if before[k]['class_agrees'] and not after[k]['class_agrees']]}


def main():
    verify_policy();policy=read(PACKAGE/'frozen_policy.json');plan=read(PACKAGE/'pre_acquisition_plan.json')
    capture=read(CAPTURE/'capture.json');data=CAPTURE/'review';code=Path(__file__).parent
    assert digest(POLICY)==plan['selection_policy_sha256']==policy['selection_policy_sha256']
    assert plan['created_utc']<capture['started_utc']<policy['frozen_utc']
    assert digest(PACKAGE/'pre_acquisition_plan.json')==policy['pre_acquisition_plan_sha256']
    for path,key in [(PACKAGE/'candidate_inputs.json','candidate_input_sha256'),
        (PACKAGE/'pairs/inputs.json','pair_input_sha256'),(CAPTURE/'capture.json','capture_receipt_sha256'),
        (CAPTURE/'window.mp4','source_video_sha256'),(data/'source_events.json','source_manifest_sha256')]:
        assert digest(path)==policy[key]
    assert digest(CAPTURE/'window.ts')==capture['transport_sha256']
    for name,sha in policy['runtime_code_sha256'].items():assert digest(PACKAGE/'source'/name)==sha==digest(code/name)
    assert digest(code.parent/'qwen_client.py')==policy['client_code_sha256']
    compatible=read(PACKAGE/'wrapper_compatibility.json')
    assert compatible['wrapper_code_sha256']==digest(code/'identity_guard.py')
    assert compatible['checked_utc']<policy['frozen_utc'] and compatible['new_http_requests']==0
    store=SourceStore(data)
    for name in store.source['artifacts']:store.artifact_path(name,Path('unused'))
    evidence={};resources={k:audit_run(run,policy,evidence) for k,run in [('types',TYPE),('pairs',PAIRS)]}
    graph=read(LEDGER/'identity_graph.json');inputs=read(PACKAGE/'guard_inputs/inputs.json')
    assert {c['pair_id'] for c in inputs['cases']}=={p for c in graph['components'] for p in c['supporting_pair_ids']}
    if not (DIRECT/'dashboard_review.json').exists():fuse(TYPE,PAIRS,LEDGER,DIRECT,PACKAGE/'frozen_policy.json',data)
    direct=audit_ledger(DIRECT/'dashboard_review.json',data)
    score=evaluate(PACKAGE,DIRECT/'dashboard_review.json',RUNS/'guard_holdout_direct_identity_v5.json')
    conditions={'automatic':score['conditions']['baseline'],'gemma_and_verified_pairs':score['conditions']['scenario']}
    ledgers={'gemma_and_verified_pairs':direct};checks={};guard_details={}
    _,clips,units,segments,associations,provenance,receipts=references(PACKAGE)
    for key,(backend,condition,run,output) in GUARDS.items():
        cfg=read(run/'config.json');assert (cfg['backend'],cfg['condition'])==(backend,condition)
        resources[key]=audit_guard(run,policy,evidence,inputs)
        assemble(PACKAGE/'guard_inputs/inputs.json',run,TYPE,output)
        ledgers[key]=audit_ledger(output/'dashboard_review.json',data)
        evaluated=evaluate(PACKAGE,output/'dashboard_review.json',RUNS/f'guard_{key}_identity_v5.json')
        conditions[key]=evaluated['conditions']['scenario'];checks[key]=evaluated['model_reference_checks']
        detail=[]
        for row in rows(run/'results.jsonl'):
            a,b=(associations.get(row[k],{}) for k in ('event_a','event_b'))
            ua,ub=a.get('unit_reference_id'),b.get('unit_reference_id');label=None
            if ua and ub:label='same_unit' if ua==ub else 'different_units'
            elif any(x.get('association_status')=='no_physical_vehicle' for x in (a,b)):label='not_two_vehicles'
            detail.append({'case_id':row['case_id'],'pair_id':row['pair_id'],'reference':label,'reference_units':[ua,ub],
                'prediction':row['prediction'],'error':row.get('error'),
                'correct':label is not None and not row.get('error') and row['prediction']==label})
        eligible=[r for r in detail if r['reference'] is not None]
        guard_details[key]={'requested':len(detail),'reference_evaluable':len(eligible),
            'correct':sum(r['correct'] for r in eligible),
            'groups':{label:{'n':sum(r['reference']==label for r in eligible),
                'correct':sum(r['reference']==label and r['correct'] for r in eligible),
                'called_same_unit':sum(r['reference']==label and not r['error'] and r['prediction']=='same_unit' for r in eligible)}
                for label in ('same_unit','different_units','not_two_vehicles')},
            'unscored':[r['case_id'] for r in detail if r['reference'] is None],
            'details':detail,'retained_components':len(read(output/'accounting/identity_graph.json')['components']),
            'rejected_components':read(output/'pairs/config.json')['guard_rejected_components']}
    task=task_scores(PACKAGE,TYPE,RUNS/'guard_holdout_type_scores_v5.json')
    pair=pair_scores(PACKAGE,PAIRS,RUNS/'guard_holdout_pair_scores_v5.json')
    pair_reference={r['pair_id']:r['reference'] for r in pair['details']}
    counter_folder=PACKAGE/'live_v5/pair_countercheck'
    counter_inputs=read(counter_folder/'inputs.json');counter=read(counter_folder/'astra_identity_check.json')
    assert counter['prior_candidate_answers_seen'] is False and counter['prior_association_answers_seen'] is False
    assert {c['pair_id'] for c in counter['cases']}=={c['pair_id'] for c in counter_inputs['cases']}
    for c in counter_inputs['cases']:
        for f in c['saved_anchors']+c['bridge_frames']:assert digest(Path(f['path']))==f['sha256']
    counter_disagreements=[c['pair_id'] for c in counter['cases'] if c['relation']!=pair_reference[c['pair_id']]]
    graphs={'gemma_and_verified_pairs':graph,
            **{key:read(output/'accounting/identity_graph.json') for key,(_,_,_,output) in GUARDS.items()}}
    invalid_components={key:[dict(c,known_invalid_supporting_pairs=[p for p in c['supporting_pair_ids']
        if pair_reference[p] is not None and pair_reference[p]!='same_unit'])
        for c in g['components'] if any(pair_reference[p] is not None and pair_reference[p]!='same_unit'
                                      for p in c['supporting_pair_ids'])] for key,g in graphs.items()}
    false=[k for k,a in associations.items() if a['association_status']=='no_physical_vehicle']
    retained_false={key:[e['event_id'] for e in payload['events'] if e['event_id'] in false and e['scenario']['counted']]
                    for key,payload in ledgers.items()}
    # The guard has no new type decisions. Any unit-class score changes may
    # also reflect changed identities/denominators; report paired units too.
    paired={key:paired_classes(conditions['gemma_and_verified_pairs'],conditions[key]) for key in GUARDS}
    paired['automatic_to_gemma']=paired_classes(conditions['automatic'],conditions['gemma_and_verified_pairs'])
    old=read(RUNS/'bridge_identity_report_v1.json')
    prior_hashes={}
    for experiment in old['experiments'].values():
        for dataset in experiment['datasets'].values():
            path=Path(dataset['dashboard']);assert digest(path)==dataset['dashboard_sha256']
            prior_hashes[str(path)]=digest(path)
    assert digest(RUNS/'bridge_identity_report_v1.json')=='5854b8e85ec4bbf4fd4e24098502d478963b5325e09537781c93a78048badb6a'
    assert digest(RUNS/'whole_unit_holdout_report_v4.json')=='7a8459f69cb56e6e4cf93c762cf6322220f921defff06f5a7d6168c6039050cb'
    base_requests=resources['types']['http_requests']+resources['pairs']['http_requests']
    acceptance={key:{'passes_prespecified_count_and_identity_checks_on_this_sample':all(checks[key].values()) and not invalid_components[key],
        'passes_aggregate_count_checks_only':all(checks[key].values()),
        'compared_to_unguarded_missed_change':conditions[key]['missed_unit_lower_bound']-conditions['gemma_and_verified_pairs']['missed_unit_lower_bound'],
        'compared_to_unguarded_extra_change':conditions[key]['extra_anchor_lower_bound']-conditions['gemma_and_verified_pairs']['extra_anchor_lower_bound'],
        'known_mixed_real_vehicle_components':len(conditions[key]['known_false_merge_components']),
        'known_invalid_identity_components_including_nonvehicle_anchors':len(invalid_components[key]),
        'all_retained_supports_have_valid_reference_identity':not invalid_components[key] and all(
            pair_reference[p]=='same_unit' for c in graphs[key]['components'] for p in c['supporting_pair_ids']),
        'checks_against_automatic_source':checks[key]} for key in GUARDS}
    speeds={}
    for key,payload in ledgers.items():
        eligible=[e['scenario']['provisional_mph'] for e in payload['events']
                  if e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None]
        speeds[key]={'provisional_estimates':len(eligible),
            'median_provisional_mph':statistics.median(eligible) if eligible else None,
            'independent_speed_reference_available':False}
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'prospective_new_acquisition_same_camera',
        'selected_before_capture':'qwen_bridge','predeclared_alternative':'jev_anchors','no_tuning_on_this_acquisition':True,
        'reference_kind':'astra_model_reference_not_human_gold','human_review_required':False,
        'source_seconds':sum(c['duration_s'] for c in clips.values()),'reference_units':len(units),
        'reference_types':dict(Counter(u['vehicle_class'] for u in units.values())),
        'unresolved_reference_segments':segments,'reference_provenance':provenance,'association_provenance':receipts,
        'identity_conditions':conditions,'original_three_class_type_scores':task['tasks']['vehicle_class'],
        'type_routing_already_definite':policy['already_definite_queued'],'pair_stages':pair['stages'],
        'guard_details':guard_details,'paired_unique_unit_class_comparison':paired,
        'known_invalid_identity_components':invalid_components,
        'identity_acceptance_note':'Count matching and mixed-real-unit detection alone can miss a false pavement anchor merged with a vehicle. Such support relations are reported separately as invalid, even when net count error decreases.',
        'known_false_anchors':false,'retained_known_false_anchors':retained_false,
        'resources':resources,'actual_new_http_requests':sum(x['http_requests'] for x in resources.values()),
        'condition_route_http_requests':{'gemma_and_verified_pairs':base_requests,
            **{key:base_requests+resources[key]['http_requests'] for key in GUARDS}},
        'resource_note':'Actual experiment total includes both alternative guards; route totals share saved base stages and are not separately timed end-to-end runs.',
        'astra_review_tasks':{'full_video_windows':3,'source_associations':3,'targeted_identity_countercheck':1,
                              'reused_reviewers':3,'internal_token_usage_exposed':False},
        'targeted_identity_countercheck':dict(counter,annotation_sha256=digest(counter_folder/'astra_identity_check.json'),
            disagreements_with_primary_associations=counter_disagreements,
            diagnostic_source_retrievals=counter_inputs['source_retrieval_operations'],
            scope='Diagnostic selection after disagreement; not another independent benchmark sample.'),
        'evidence_files_verified':len(evidence),'acceptance':acceptance,
        'flow_and_speed':{key:p['scenario_aggregates'] for key,p in ledgers.items()},
        'provisional_speed_summary':speeds,
        'dashboard_paths':{'gemma_and_verified_pairs':str(DIRECT/'dashboard_review.json'),
            **{key:str(output/'dashboard_review.json') for key,(_,_,_,output) in GUARDS.items()}},
        'dashboard_sha256':{key:digest(Path(path)) for key,path in {'gemma_and_verified_pairs':str(DIRECT/'dashboard_review.json'),
            **{key:str(output/'dashboard_review.json') for key,(_,_,_,output) in GUARDS.items()}}.items()},
        'frozen_test_policy_sha256':digest(PACKAGE/'frozen_policy.json'),'wrapper_compatibility':compatible,
        'previous_dashboard_hashes':prior_hashes,'runtime_policy_changed':False,'validated_for_automatic_updates':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,'camera_capture_wall_clock_verified':False,
        'uploaded':False,'pushed':False,'deployed':False,'report_code_sha256':digest(Path(__file__))}
    (RUNS/'guard_holdout_report_v5.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('reference_units','reference_types','acceptance','actual_new_http_requests')},indent=2))


if __name__=='__main__':main()
