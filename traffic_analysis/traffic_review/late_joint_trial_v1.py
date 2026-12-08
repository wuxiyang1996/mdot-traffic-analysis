"""Test changed late identity views while retaining unchanged prior graph edges."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .evidence import SourceStore
from .late_joint_evidence import DATA as EVIDENCE, COHORTS
from .local_pipeline_overlay import accepted_pairs, combine, veto
from .local_policy_evaluate import score
from .local_policy_reference_sensitivity import membership_audit
from .prepare import digest
from .reference_counter_sensitivity_v10 import variants
from .resource_usage_report import report as resource_report
from .synchronized_guard_tool import run as guard_run
from .trajectory_pair_holdout_setup import PACKAGE as V8_REFERENCE
from .trajectory_pair_route import read, rows, save
from .whole_front_v3 import utc

DATA=EVIDENCE/'trial'
RUNS=Path('traffic_analysis/traffic_review_runs/late_joint_trial_v1')
V10_REFERENCE=Path('traffic_analysis/traffic_review_data/local_policy_holdout_v10')
TYPES={'v8':Path('traffic_analysis/traffic_review_runs/local_type_jev_short_v8'),
       'v10':Path('traffic_analysis/traffic_review_runs/local_policy_holdout_v10/types')}
PARENTS={'v8':Path('traffic_analysis/traffic_review_runs/synchronized_merge_guard_jev_scenario_v8/combined/dashboard_review.json'),
         'v10':Path('traffic_analysis/traffic_review_runs/local_policy_holdout_v10/guarded/combined/dashboard_review.json')}
BACKENDS=('jev','qwen')


def binding_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def references():
    identity.load_reference=load_reference
    return {'v8':{'primary':identity.references(V8_REFERENCE)},'v10':variants(V10_REFERENCE)}


def neutral_review(case,prediction='same_unit'):
    return dict({k:case[k] for k in ('case_id','pair_id','event_a','event_b')},
        prediction=prediction,prediction_is_validated=False,
        decision_origin='identical_source_images_preserve_existing_guarded_edge',
        evidence=[],calls=[],http_attempts=[],tool_trace=[],model_calls=0,tool_calls=0,http_requests=0,latency_s=0)


def freeze():
    assert not DATA.exists()
    source_receipt=read(EVIDENCE/'preparation_receipt.json')
    routed={};protected={};accounting={}
    for cohort,paths in COHORTS.items():
        full=read(EVIDENCE/cohort/'inputs.json')
        assert digest(EVIDENCE/cohort/'inputs.json')==source_receipt['cohorts'][cohort]['input_sha256']
        assert full['selected_pairs']==len(full['cases'])
        selected=[c for c in full['cases'] if c['images_changed']]
        manifest=copy.deepcopy(full)
        manifest.update(cases=selected,selected_pairs=len(selected),
            routing='Only cases whose new four-image SHA sequence differs from their original guard input. Unchanged inputs retain their prior accepted edge without inference.',
            full_inputs_sha256=digest(EVIDENCE/cohort/'inputs.json'))
        save(DATA/cohort/'inputs.json',manifest)
        for name,expected in manifest['code_sha256'].items():
            source=EVIDENCE/cohort/'source'/name
            assert digest(source)==expected
            dest=DATA/cohort/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
        store=SourceStore(Path(full['source_data']));parent=read(paths['graph']);parent_rows=rows(paths['parent']/'results.jsonl')
        assert accepted_pairs(parent)=={c['pair_id'] for c in full['cases']}
        _,noop=veto(store.events,parent,parent_rows,[neutral_review(c) for c in full['cases']])
        assert noop==parent
        _,abstain=veto(store.events,parent,parent_rows,[neutral_review(c,'unknown' if c['images_changed'] else 'same_unit') for c in full['cases']])
        assert accepted_pairs(abstain)<=accepted_pairs(parent)
        assert all(len({parent['canonical'][k] for k in g['members']})==1 for g in abstain['components'])
        accounting[cohort]=dict(real_source_noop_graph_identical=True,
            counterfactual_changed_edge_abstention_cannot_add_connections=True,
            counterfactual_not_model_results=True)
        routed[cohort]=dict(total_edges=len(full['cases']),changed_edges=len(selected),
            retained_without_new_call=len(full['cases'])-len(selected),
            inputs_sha256=digest(DATA/cohort/'inputs.json'))
        for p in [EVIDENCE/cohort/'inputs.json',paths['graph'],paths['parent']/'results.jsonl',PARENTS[cohort],TYPES[cohort]/'results.jsonl']:
            protected[str(p)]=digest(p)
    assert sum(v['total_edges'] for v in routed.values())==10 and sum(v['changed_edges'] for v in routed.values())==5
    refs=references()
    code=[Path(__file__)]+[Path(__file__).with_name(n) for n in (
        'late_joint_evidence.py','local_pipeline_overlay.py','local_policy_evaluate.py','local_policy_reference_sensitivity.py',
        'reference_counter_sensitivity_v10.py','astra_identity_evaluate.py','astra_reference_intervals.py',
        'pair_accounting.py','export.py','resource_usage_report.py','synchronized_guard_tool.py')]
    weights=read(Path('traffic_analysis/traffic_review_data/whole_front_v3/plan.json'))['model_configuration_sha256']
    for name,expected in weights.items():assert digest(Path(name))==expected
    save(DATA/'plan.json',dict(frozen_utc=utc(),scope='Post-hoc development of an additional identity guard on changed late joint views.',
        previous_goal_turn='progress: rejected whole-front timing changes after 56 requests and prepared verified late identity evidence',
        backends=list(BACKENDS),cohorts=routed,planned_new_model_operations=10,
        prior_references_known=True,candidate_receives_reference_labels=False,
        unchanged_input_rule='Keep its already accepted JEV-guarded edge, with zero additional inference and no copied response spending.',
        changed_input_rule='Keep an existing edge only when the additional backend says same_unit. different_units and unknown withhold it. No previously rejected edge may reactivate.',
        acceptance='Retain all known same-unit edges, reject both known different-unit edges, no known mixed or unresolved-member merged group, and fewer source-baseline count-error lower bounds without more misses in every retained reference variant. Development only.',
        reference_bindings_sha256={c:{name:binding_sha(v) for name,v in values.items()} for c,values in refs.items()},
        model_configuration_sha256=weights,protected_sha256=protected,code_sha256={str(p):digest(p) for p in code},
        accounting_preflight=accounting,types_reused=True,new_front_lane_time_calls=0,new_astra_tasks=0,
        speed_policy='No new speed fitting. Graph splits may restore only existing source provisional estimates, recorded separately; every surviving merged unit remains invalidated.',
        independent_validation=False,original_32_evaluated=False,absolute_speed_validated=False,automatic_updates_allowed=False))
    for p in code:
        target=DATA/'source'/p.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    print(routed)


def verify():
    plan=read(DATA/'plan.json')
    for field in ('protected_sha256','code_sha256','model_configuration_sha256'):
        for name,expected in plan[field].items():assert digest(Path(name))==expected,name
    for cohort,entry in plan['cohorts'].items():assert digest(DATA/cohort/'inputs.json')==entry['inputs_sha256']
    return plan


def run(backend):
    verify()
    for cohort in COHORTS:
        guard_run(DATA/cohort,backend,RUNS/backend/cohort/'review')


def metrics(payload,reference,condition):
    _,clips,units,segments,associations,_,_=reference
    result=score(payload,units,associations,clips,segments,condition)
    result['membership_audit']=membership_audit(payload,associations,condition,result)
    return result


def assemble(backend,cohort,plan,refs):
    paths=COHORTS[cohort];manifest=read(EVIDENCE/cohort/'inputs.json')
    run_path=RUNS/backend/cohort/'review';requested=read(DATA/cohort/'inputs.json')['cases']
    reviewed=rows(run_path/'results.jsonl');by_pair={r['pair_id']:r for r in reviewed}
    assert len(reviewed)==len(requested) and set(by_pair)=={c['pair_id'] for c in requested}
    assert not any(r.get('error') for r in reviewed)
    full_reviews=[by_pair[c['pair_id']] if c['images_changed'] else neutral_review(c) for c in manifest['cases']]
    store=SourceStore(Path(manifest['source_data']));parent_graph=read(paths['graph'])
    parent_rows=rows(paths['parent']/'results.jsonl')
    merged,graph=veto(store.events,parent_graph,parent_rows,full_reviews)
    output=RUNS/backend/cohort/'scenario';pair=output/'pairs'
    config=dict(read(paths['parent']/'config.json'),late_joint_plan_sha256=digest(DATA/'plan.json'),
        late_guard_backend=backend,late_guard_run=str(run_path),late_guard_results_sha256=digest(run_path/'results.jsonl'),
        original_parent_results_sha256=digest(paths['parent']/'results.jsonl'),assembly_additional_http_requests=0)
    save(pair/'config.json',config)
    (pair/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in merged))
    payload=combine(Path(manifest['source_data']),TYPES[cohort],pair,output/'accounted',digest(DATA/'plan.json'),replay=True)
    assert read(output/'accounted/accounting/identity_graph.json')==graph
    parent=read(PARENTS[cohort]);before={e['event_id']:e for e in parent['events']}
    restored_speeds=[]
    for e in payload['events']:
        old=before[e['event_id']]
        assert e['baseline']==old['baseline'] and e['session_time_s']==old['session_time_s']
        assert graph['canonical'][e['event_id']]==e['scenario']['canonical_event_id']
        if old['scenario']['provisional_mph'] is None and e['scenario']['provisional_mph'] is not None:
            assert e['scenario']['provisional_mph']==e['baseline']['provisional_mph']
            restored_speeds.append(e['event_id'])
        if len(next((g['members'] for g in graph['components'] if e['event_id'] in g['members']),[]))>1:
            assert e['scenario']['provisional_mph'] is None
    for mode in ('baseline','scenario'):
        totals=payload[mode+'_aggregates'];counted=[e for e in payload['events'] if e[mode]['counted']]
        assert totals['vehicles']==len(counted)==sum(totals['classes'].values())==sum(l['vehicles'] for l in totals['per_lane'])
        assert math.isclose(totals['all_lanes_flow_veh_h'],len(counted)*3600/totals['observed_seconds'])
    calls=sum(r['http_requests'] for r in reviewed)
    payload['selected_policy_resource_usage'].update(actual_new_http_requests=calls,
        late_joint_guard_http_requests=calls,reused_parent_http_requests=parent['selected_policy_resource_usage']['http_requests'],
        note='All parent operations reused; only changed-view late identity checks are new. Summed historical usage is not new spending.')
    payload['late_joint_guard']=dict(backend=backend,reviewed_new_images=len(reviewed),retained_identical_inputs=len(full_reviews)-len(reviewed),
        plan_sha256=digest(DATA/'plan.json'),count_only_development=True,source_provisional_speeds_restored_after_split=restored_speeds)
    target=output/'dashboard_review.json';save(target,payload)
    results={}
    for variant,reference in refs.items():
        _,_,_,_,associations,_,_=reference
        scored={name:metrics(p,reference,condition) for name,p,condition in (
            ('automatic_source',parent,'baseline'),('prior_guard',parent,'scenario'),('late_guard',payload,'scenario'))}
        details=[]
        for r in full_reviews:
            a,b=[associations[r[k]]['unit_reference_id'] for k in ('event_a','event_b')]
            truth=('same_unit' if a==b else 'different_units') if a and b else None
            details.append(dict(pair_id=r['pair_id'],reference=truth,prediction=r['prediction'],
                new_model_call=r['http_requests']>0,exact_relation_agreement=(truth==r['prediction']) if truth else None,
                retained=r['prediction']=='same_unit'))
        base,after=scored['automatic_source'],scored['late_guard'];audit=after['membership_audit']
        checks=dict(no_mixed_groups=not audit['merge_groups_with_multiple_known_units'],
            no_unresolved_members_in_merged_groups=not audit['merge_groups_with_unresolved_members'],
            known_same_unit_edges_retained=all(d['retained'] for d in details if d['reference']=='same_unit'),
            known_different_unit_edges_withheld=all(not d['retained'] for d in details if d['reference']=='different_units'),
            fewer_source_count_error_lower_bounds=after['matched_event_error_lower_bound']<base['matched_event_error_lower_bound'],
            source_miss_lower_bound_not_increased=after['missed_unit_lower_bound']<=base['missed_unit_lower_bound'])
        results[variant]=dict(conditions=scored,edge_decisions=details,checks=checks,development_checks_passed=all(checks.values()))
    return dict(reference_variants=results,actual_new_http_requests=calls,
        restored_source_provisional_speed_event_ids=restored_speeds,
        dashboard=str(target),dashboard_sha256=digest(target),graph_sha256=digest(output/'accounted/accounting/identity_graph.json'))


def report():
    plan=verify();assert not (RUNS/'report.json').exists();refs=references()
    assert {c:{n:binding_sha(v) for n,v in values.items()} for c,values in refs.items()}==plan['reference_bindings_sha256']
    outcomes={};evidence={}
    for backend in plan['backends']:
        outcomes[backend]={}
        for cohort in COHORTS:
            outcomes[backend][cohort]=assemble(backend,cohort,plan,refs[cohort])
            for row in rows(RUNS/backend/cohort/'review/results.jsonl'):
                for view in row['evidence']:
                    assert digest(Path(view['path']))==view['sha256'];evidence[view['path']]=view['sha256']
    usage=resource_report([RUNS/b/c/'review' for b in plan['backends'] for c in COHORTS],RUNS/'resource_usage.json')
    assert usage['totals']['http_requests']==sum(r['actual_new_http_requests'] for result in outcomes.values() for r in result.values())
    verify()
    passed={b:all(v['development_checks_passed'] for r in cohorts.values() for v in r['reference_variants'].values()) for b,cohorts in outcomes.items()}
    save(RUNS/'report.json',dict(completed_utc=utc(),scope=plan['scope'],outcomes=outcomes,
        backend_development_checks_passed=passed,resources=usage['totals'],resource_report_sha256=digest(RUNS/'resource_usage.json'),
        evidence_sha256=evidence,unchanged_image_controls_retained_without_new_calls=5,
        plan_sha256=digest(DATA/'plan.json'),report_code_sha256=digest(Path(__file__)),
        reference_kind='Previously available Astra model references, not human ground truth or a new independent test.',
        original_artifacts_unchanged=True,count_errors_are_optimistic_lower_bounds=True,
        independent_validation=False,original_32_evaluated=False,absolute_speed_validated=False,automatic_updates_allowed=False,
        new_type_calls=0,new_front_calls=0,new_astra_calls=0,uploaded=False,pushed=False,deployed=False))
    print(dict(passed=passed,http_requests=usage['totals']['http_requests']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','run','report'));p.add_argument('--backend',choices=BACKENDS)
    a=p.parse_args()
    if a.action=='run':
        if not a.backend:p.error('--backend required')
        run(a.backend)
    else:{'freeze':freeze,'report':report}[a.action]()
