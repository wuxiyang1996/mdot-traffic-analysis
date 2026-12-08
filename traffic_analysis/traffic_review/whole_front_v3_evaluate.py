"""Frozen development comparisons for whole-unit front evidence, including failed merges."""
import argparse
import json
import statistics
from pathlib import Path

import cv2
import numpy as np

from . import whole_front_v3 as candidate
from .local_pipeline_overlay import apply_crossings
from .prepare import digest
from .resource_usage_report import report as resource_report
from .trajectory_pair_route import read, rows, save

DATA = candidate.DATA
RUNS = Path('traffic_analysis/traffic_review_runs')
REPORT = RUNS/'whole_front_v3_report.json'
PROTECTED = [RUNS/'unit_crossing_report_v8.json',
    RUNS/'local_policy_holdout_v10/evaluation_primary_v1/report.json',
    RUNS/'local_policy_holdout_v10/evaluation_reference_sensitivity_v1.json',
    RUNS/'synchronized_merge_guard_jev_scenario_v8/combined/dashboard_review.json',
    RUNS/'local_policy_holdout_v10/guarded/combined/dashboard_review.json',
    Path('traffic_analysis/traffic_review_data/local_policy_v1/frozen_policy.json')]


def reference_cases():
    result = {}
    for d in read(PROTECTED[0])['outcomes']['qwen']['unit_details']:
        result[d['case_id']] = dict(cohort='v8', eligible=True, interval=d['reference_interval_s'],
            lane=d['reference_lane'], time_s=d['reference_time_s'],
            old_qwen_interval=d['proposed_interval_s'], old_qwen_lane=d['after_lane'],
            old_qwen_absolute_time_error_s=d['after_absolute_time_error_s'])
    groups = read(PROTECTED[2])['reference_variants']['supplemented_474']['plus_qwen_front_crossings']['membership_audit']['accepted_merge_groups']
    bad = {tuple(sorted(g['members'])) for g in groups if len(g['reference_ids'])>1}
    for d in read(PROTECTED[1])['unit_front_review']['details']:
        conflict = tuple(sorted(d['members'])) in bad
        assert d['eligible'] != conflict
        result[d['case_id']] = dict(cohort='v10', eligible=d['eligible'], known_mixed_unit_group=conflict,
            interval=d.get('reference_interval_s'), lane=d.get('reference_lane'),
            time_s=sum(d['reference_interval_s'])/2 if d['eligible'] else None,
            old_qwen_absolute_time_error_s=d.get('after_time_error_s'))
    return result


def freeze():
    manifest=candidate.verify()
    references=reference_cases()
    assert set(references)=={c['case_id'] for c in manifest['cases']}
    configs=read(Path('traffic_analysis/traffic_review_data/trajectory_pair_holdout_v8/pair_quota_recovery_v1/followup_execution_plan.json'))['model_configuration_sha256']
    for name, expected in configs.items(): assert digest(Path(name))==expected
    code=[Path(__file__),Path(candidate.__file__),Path('traffic_analysis/traffic_review/resource_usage_report.py'),
          Path('traffic_analysis/traffic_review/local_pipeline_overlay.py')]
    save(DATA/'plan.json',dict(frozen_utc=candidate.utc(),scope='Post-hoc development tool comparison on all eight previously evaluated merged groups.',
        previous_goal_turn='progress: completed task acceptance and diagnosed unsupported timing windows',
        input_sha256=digest(DATA/'inputs.json'),backends=list(candidate.BACKENDS),cases=8,
        prior_reference_and_candidate_results_known=True, independent_validation=False,
        reference_cases=references, maximum_selected_policy_logical_requests=48, maximum_calls_per_case=2,
        maximum_new_logical_requests=40, gemma_coarse_reuse='All eight exact-input v2 coarse answers; old fine decisions are not reused.',
        v2_gemma_partial_results_available_before_freeze=True,
        v2_interruption_reason='Native JEV decision head supports at most 16 choices; original fine joint choices exceeded this. No local v2 model requests were issued.',
        refinement_option_cap=16, fine_sampling_changed_for_protocol_limit_not_reference_labels=True,
        criterion='On six same-unit reference cases, resolve both lane and time without regressions on four v8 controls and overlap both v10 brackets. On two supplemented mixed-unit groups, do not output a single-unit crossing. Unknowns remain in denominators. No count graph is changed.',
        class_changes_allowed=False,count_changes_allowed=False,speed_changes_allowed=False,
        code_sha256={str(p):digest(p) for p in code},model_configuration_sha256=configs,
        protected_sha256={str(p):digest(p) for p in PROTECTED},
        maximum_images_per_call=4, core_first_stage_inputs_matched=True,
        second_stage_inputs='Adaptive to each model first-stage answer; not claimed identical across different coarse choices.',
        gemma_and_qwen_wire_json=True,jev_decision_head=True,
        new_astra_tasks=0,original_32_evaluated=False,absolute_speed_validated=False,automatic_updates_allowed=False))
    for path in code:
        target=DATA/'evaluation_source'/path.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    print(dict(frozen_cases=8,reference_eligible=6,mixed_unit_controls=2,backends=list(candidate.BACKENDS)))


def verify():
    plan=read(DATA/'plan.json'); manifest=candidate.verify()
    assert digest(DATA/'inputs.json')==plan['input_sha256']
    for field in ('protected_sha256','code_sha256','model_configuration_sha256'):
        for name, expected in plan[field].items(): assert digest(Path(name))==expected,name
    for name, value in manifest['sources'].items():
        assert candidate.SourceStore(Path(name)).track_bank_sha256==value['track_bank_sha256']
    return plan,manifest


def audit_evidence(manifest, outputs=()):
    """Check source PTS/RGB, rendering, packing and adaptive range containment."""
    stores={name:candidate.SourceStore(Path(name)) for name in manifest['sources']}
    case_sources={case['case_id']:case['source_data'] for case in manifest['cases']}
    geometry={name:read(Path(v['geometry_path'])) for name,v in manifest['sources'].items()}
    panels, packs = {}, {}
    def collect(value, source):
        if isinstance(value,dict):
            if value.get('operation')=='whole_unit_gate_source_panel':panels[value['path']]=(value,source)
            if value.get('operation')=='chronological_native_panels':packs[value['path']]=value
            for child in value.values(): collect(child,source)
        elif isinstance(value,list):
            for child in value:collect(child,source)
    for case in manifest['cases']:collect(case,case['source_data'])
    for row in outputs:collect(row,case_sources[row['case_id']])
    for value,source in panels.values():
        store=stores[source]; raw=value['source_frame']; actual,meta=store.frame(store.clips[raw['clip_id']]['session'],value['requested_time_s'])
        assert meta['source_id']==raw['source_id'] and meta['pts']==raw['pts']
        assert digest(Path(raw['path']))==raw['sha256']
        assert np.array_equal(actual,cv2.imread(raw['path']))
        expected=candidate.render(actual,geometry[source],value['title'],value['anchor_xy'])
        assert np.array_equal(expected,cv2.imread(value['path'])) and digest(Path(value['path']))==value['sha256']
    for value in packs.values():
        expected=np.concatenate([cv2.imread(p['path']) for p in value['panels']])
        assert np.array_equal(expected,cv2.imread(value['path'])) and digest(Path(value['path']))==value['sha256']
        assert expected.shape[0]*expected.shape[1] <= 307200
    adaptive=0
    for row in outputs:
        for trace in row['tool_trace']:
            lo,hi=trace['requested_bounds_s']; frames=[p for f in row['evidence'] if f['id'].startswith('fine_front_and_lane_') for p in f['panels'] if p['frame_label'].startswith('F')]
            times=[p['source_frame']['session_time_s'] for p in frames]
            assert len(times)==len(set(times))==trace['unique_frame_count']
            assert len(times)>=2 and all(lo-1e-6<=t<=hi+1e-6 for t in times)
            adaptive+=1
    return dict(source_panels_redecoded_and_pixels_verified=len(panels),packed_images_verified=len(packs),adaptive_windows_verified=adaptive)


def readiness():
    plan,manifest=verify()
    audit=audit_evidence(manifest)
    coverage=[]
    for case in manifest['cases']:
        ref=plan['reference_cases'][case['case_id']]
        if ref['eligible']:
            times=[p['source_frame']['session_time_s'] for image in case['coarse_evidence'] for p in image['panels']]
            assert min(times)<=ref['interval'][0] and max(times)>=ref['interval'][1]
            coverage.append(case['case_id'])
    save(DATA/'readiness.json',dict(completed_utc=candidate.utc(),plan_sha256=digest(DATA/'plan.json'),
        **audit,reference_brackets_inside_coarse_source_windows=len(coverage),
        source_evidence_selection_used_reference=False,
        coverage_check_is_posthoc_not_model_accuracy=True,new_model_requests=0))
    print(audit)


def report():
    plan,manifest=verify(); assert not REPORT.exists()
    expected={c['case_id']:c for c in manifest['cases']}
    summaries,all_rows={},[]
    for backend in plan['backends']:
        run=RUNS/f'whole_front_v3_{backend}';values=rows(run/'results.jsonl')
        config=read(run/'config.json');assert config['manifest_sha256']==digest(DATA/'inputs.json')
        assert len(values)==len(expected) and {v['case_id'] for v in values}==set(expected)
        assert not any(v.get('error') for v in values)
        details=[]
        for row in values:
            case=expected[row['case_id']]; ref=plan['reference_cases'][row['case_id']]
            assert row['members']==case['members'] and row['canonical_event_id']==case['canonical_event_id']
            coarse=row.get('reused_coarse_call') or row['calls'][0]
            assert coarse['prompt']==case['coarse_prompt'] and coarse['options']==case['coarse_options']
            visible=[e['sha256'] for e in row['evidence'] if e['id'] in coarse['visible_ids']]
            assert visible==[e['sha256'] for e in case['anchor_evidence']+case['coarse_evidence']]
            resolved=row['status']=='model_proposed_crossing'
            gap=max(0.,max(row['crossing_interval_s'][0],ref['interval'][0])-min(row['crossing_interval_s'][1],ref['interval'][1])) if resolved and ref['eligible'] else None
            details.append(dict(case_id=row['case_id'],cohort=ref['cohort'],reference_eligible=ref['eligible'],
                resolved=resolved,coarse_prediction=row['coarse_prediction'],fine_prediction=row.get('fine_prediction'),
                proposed_lane=row['lane'],reference_lane=ref['lane'],proposed_interval_s=row['crossing_interval_s'],reference_interval_s=ref['interval'],
                lane_agrees=(resolved and row['lane']==ref['lane']) if ref['eligible'] else None,
                interval_gap_s=gap,interval_overlaps=(gap<=1e-6) if gap is not None else False,
                absolute_time_error_s=abs(row['crossing_time_s']-ref['time_s']) if resolved and ref['eligible'] else None,
                invalid_merge_crossing_withheld=not resolved if not ref['eligible'] else None,
                explicit_mixed_unit_prediction=row['coarse_prediction']=='different_units'))
        valid=[d for d in details if d['reference_eligible']];negative=[d for d in details if not d['reference_eligible']]
        cohort={name:dict(n=sum(d['cohort']==name for d in valid),
            lane_correct=sum(d['lane_agrees'] for d in valid if d['cohort']==name),
            interval_overlap=sum(d['interval_overlaps'] for d in valid if d['cohort']==name)) for name in ('v8','v10')}
        passed=all(d['lane_agrees'] and d['interval_overlaps'] for d in valid) and all(d['invalid_merge_crossing_withheld'] for d in negative)
        summaries[backend]=dict(details=details,eligible_same_unit_cases=len(valid),
            lanes_correct=sum(d['lane_agrees'] for d in valid),intervals_overlap=sum(d['interval_overlaps'] for d in valid),
            resolved_same_unit_cases=sum(d['resolved'] for d in valid),mixed_unit_controls=len(negative),
            mixed_unit_crossings_withheld=sum(d['invalid_merge_crossing_withheld'] for d in negative),
            explicit_mixed_unit_predictions=sum(d['explicit_mixed_unit_prediction'] for d in negative),
            median_absolute_time_error_s=statistics.median(d['absolute_time_error_s'] for d in valid if d['resolved']) if any(d['resolved'] for d in valid) else None,
            per_cohort=cohort,development_checks_passed=passed,new_http_requests=sum(r['http_requests'] for r in values),
            median_new_execution_latency_s=statistics.median(r['latency_s'] for r in values),
            latency_excludes_reused_coarse=backend=='gemma',
            reused_coarse_calls=sum('reused_coarse_call' in r for r in values))
        for cohort_id,parent_path,old_manifest in [('v8',PROTECTED[3],candidate.INPUTS[0]),('v10',PROTECTED[4],candidate.INPUTS[1])]:
            part=[v for v in values if plan['reference_cases'][v['case_id']]['cohort']==cohort_id]
            parent=read(parent_path)
            payload=apply_crossings(parent,part,read(old_manifest),run,digest(run/'results.jsonl'),digest(DATA/'plan.json'))
            payload['unit_front_crossing_review'].update(backend=backend,tool='whole_front_v3',development_only=True)
            payload['automatic_updates_allowed']=False
            save(run/f'dashboard_{cohort_id}.json',payload)
        all_rows.extend(values)
    resource=resource_report([RUNS/'whole_front_v2_gemma']+[RUNS/f'whole_front_v3_{b}' for b in plan['backends']],RUNS/'whole_front_v3_resource_usage.json')
    audit=audit_evidence(manifest,all_rows)
    verify()
    save(REPORT,dict(completed_utc=candidate.utc(),scope=plan['scope'],outcomes=summaries,integrity=audit,
        original_policy_results_graphs_unchanged=True,core_first_stage_inputs_verified_identical=True,
        adaptive_second_stage_inputs_not_always_identical=True,resources=resource['totals'],
        resource_scope='All original v2 Gemma requests, including unused fine refinements, plus new v3 requests. Cached coarse response usage is not counted again.',
        resource_report_sha256=digest(RUNS/'whole_front_v3_resource_usage.json'),
        plan_sha256=digest(DATA/'plan.json'),report_code_sha256=digest(Path(__file__)),
        reference_kind='Previously available Astra model references; post-hoc development, not human ground truth.',
        independent_validation=False,original_32_evaluated=False,absolute_speed_validated=False,
        validated_for_automatic_updates=False,new_astra_requests=0,uploaded=False,pushed=False,deployed=False))
    print({b:{k:v[k] for k in ('lanes_correct','intervals_overlap','mixed_unit_crossings_withheld','development_checks_passed','new_http_requests')} for b,v in summaries.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','readiness','report'))
    {'freeze':freeze,'readiness':readiness,'report':report}[p.parse_args().action]()
