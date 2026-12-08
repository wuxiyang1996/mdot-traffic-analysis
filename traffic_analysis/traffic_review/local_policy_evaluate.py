"""Separate count, type, lane, timing and resource evaluation for local holdouts."""
import argparse
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .local_pipeline_overlay import combine
from .local_review_pipeline import verify,utc
from .prepare import digest
from .trajectory_pair_route import read,rows,save


def interval_gap(a,b):
    return max(0.,max(a[0],b[0])-min(a[1],b[1]))


def score(payload,units,associations,clips,segments,condition):
    # Keep identity-based assignments for counts; use explicit scenario times
    # only for timing. Unknown times cannot erase a counted physical unit.
    result=identity.score_units(payload['events'],units,associations,clips,segments,condition)
    events={e['event_id']:e for e in payload['events']};time_details=[]
    for match in result['matches']:
        event=events[match['event_id']];state=event[condition]
        reference=units[match['reference_id']]
        when=state.get('session_time_s',event['session_time_s'])
        certain=match['association_unambiguous']
        error=when-reference['session_time_s'] if certain and when is not None else None
        match['crossing_time_error_s']=error
        bracket=[t+clips[reference['clip_id']]['offset_s'] for t in reference['crossing_bracket_s']]
        proposed=state.get('crossing_interval_s')
        time_details.append(dict(event_id=event['event_id'],reference_id=match['reference_id'],association_unambiguous=certain,
            source_event_time_s=event['session_time_s'],evaluated_time_s=when,time_error_s=error,
            reference_interval_s=bracket,proposed_interval_s=proposed,
            interval_gap_s=interval_gap(proposed,bracket) if certain and proposed else None,
            lane=state['lane'],reference_lane=reference['lane'],lane_agrees=match['lane_agrees']))
    errors=[abs(r['time_error_s']) for r in time_details if r['time_error_s'] is not None]
    result.update(median_absolute_crossing_time_error_s=statistics.median(errors) if errors else None,
        time_evaluable_units=len(errors),time_unresolved_units=sum(r['association_unambiguous'] and r['evaluated_time_s'] is None for r in time_details),
        lane_unresolved_units=sum(r['association_unambiguous'] and r['lane']=='unknown' for r in time_details),
        time_details=time_details,matching_semantics='Identity associations with source-time tie breaking; timing metrics use each condition explicit time, including null abstentions.')
    return result


def evaluate(package,run,output):
    assert not output.exists()
    plan=read(package/'pre_acquisition_plan.json');policy=Path(plan['selection_policy']);verify(policy)
    input_freeze=read(package/'frozen_inputs.json');receipt=read(run/'pipeline_receipt.json')
    assert receipt['status']=='completed' and receipt['policy_sha256']==digest(policy)
    assert read(run/'pipeline_config.json')['input_freeze_sha256']==digest(package/'frozen_inputs.json')
    assert digest(run/'dashboard_review.json')==receipt['dashboard_sha256']
    assert not any(r['case_errors'] or r['unfinished_or_unbound_http_attempts'] for r in receipt['resources'].values())
    identity.load_reference=load_reference
    manifest,clips,units,segments,associations,provenance,reference_receipts=identity.references(package)
    source=Path(read(package/'candidate_inputs.json')['source_data'])
    final=read(run/'dashboard_review.json')
    assert final['sources']['source_manifest_sha256']==manifest['source_manifest_sha256']==input_freeze['source_manifest_sha256']
    base_pair=combine(source,run/'types',run/'base_pairs',output/'base_type_pair',digest(policy),replay=True)
    guarded=read(run/'guarded/combined/dashboard_review.json')
    conditions=dict(automatic_source=score(final,units,associations,clips,segments,'baseline'),
        jev_types_qwen_pairs=score(base_pair,units,associations,clips,segments,'scenario'),
        plus_jev_synchronized_guard=score(guarded,units,associations,clips,segments,'scenario'),
        plus_qwen_front_crossings=score(final,units,associations,clips,segments,'scenario'))
    type_scores=identity.task_scores(package,run/'types',output/'type_scores.json')
    pair_scores={name:identity.pair_scores(package,run/name,output/(name+'_scores.json')) for name in ('base_pairs','guarded_pairs')}
    group_cases=read(run/'unit_inputs/inputs.json')['cases'];unit_rows={r['case_id']:r for r in rows(run/'units/results.jsonl')}
    before={e['event_id']:e['scenario'] for e in guarded['events']};after={e['event_id']:e['scenario'] for e in final['events']}
    crossing_details=[]
    for case in group_cases:
        refs={associations[key]['unit_reference_id'] for key in case['members']}
        eligible=len(refs)==1 and None not in refs
        root=case['canonical_event_id'];row=unit_rows[case['case_id']]
        detail=dict(case_id=case['case_id'],members=case['members'],eligible=eligible,
            reference_ids=sorted(refs,key=lambda r:r or ''),status=row['status'],resolved=row['status']=='model_proposed_crossing',
            before_lane=before[root]['lane'],after_lane=after[root]['lane'],
            before_time_s=before[root]['session_time_s'],after_time_s=after[root]['session_time_s'])
        if eligible:
            ref=units[next(iter(refs))];bracket=[t+clips[ref['clip_id']]['offset_s'] for t in ref['crossing_bracket_s']]
            detail.update(reference_interval_s=bracket,reference_lane=ref['lane'],
                before_lane_agrees=before[root]['lane']==ref['lane'],after_lane_agrees=after[root]['lane']==ref['lane'],
                before_time_error_s=abs(before[root]['session_time_s']-ref['session_time_s']),
                after_time_error_s=abs(after[root]['session_time_s']-ref['session_time_s']) if detail['resolved'] else None,
                interval_gap_s=interval_gap(after[root]['crossing_interval_s'],bracket) if detail['resolved'] else None)
        crossing_details.append(detail)
    resolved=[d for d in crossing_details if d['eligible'] and d['resolved']]
    eligible=[d for d in crossing_details if d['eligible']]
    base=conditions['automatic_source'];candidate=conditions['plus_qwen_front_crossings']
    known=[r for r in type_scores['details'] if r['eligible'] and r['reference']!='unknown']
    unknown=[r for r in type_scores['details'] if r['eligible'] and r['reference']=='unknown']
    comparison=dict(known=dict(n=len(known),baseline_correct=sum(r['baseline_correct'] for r in known),candidate_correct=sum(r['correct'] for r in known)),
        unknown=dict(n=len(unknown),baseline_preserved=sum(r['baseline_correct'] for r in unknown),candidate_preserved=sum(r['correct'] for r in unknown)),
        corrections=sum(r['eligible'] and r['correct'] and not r['baseline_correct'] for r in type_scores['details']),
        regressions=sum(r['eligible'] and not r['correct'] and r['baseline_correct'] for r in type_scores['details']))
    count_checks=dict(fewer_total_errors=candidate['matched_event_error_lower_bound']<base['matched_event_error_lower_bound'],
        no_more_misses=candidate['missed_unit_lower_bound']<=base['missed_unit_lower_bound'],
        no_false_merge_groups=not candidate['known_false_merge_components'],
        no_new_unresolved_anchors=not (set(candidate['unresolved_anchors'])-set(base['unresolved_anchors'])))
    timing=dict(selected=len(crossing_details),reference_evaluable=len(eligible),resolved=len(resolved),
        unresolved=sum(d['eligible'] and not d['resolved'] for d in crossing_details),
        before_lane_agreements=sum(d['before_lane_agrees'] for d in eligible),after_lane_agreements=sum(d['after_lane_agrees'] for d in eligible),
        interval_overlap=sum(d['interval_gap_s']<=1e-9 for d in resolved),
        median_before_error_on_resolved_s=statistics.median(d['before_time_error_s'] for d in resolved) if resolved else None,
        median_after_error_on_resolved_s=statistics.median(d['after_time_error_s'] for d in resolved) if resolved else None,
        details=crossing_details)
    capture=read(Path(plan['capture_output'])/'capture.json')
    seconds=sum(c['duration_s'] for c in clips.values())
    count_min=len(units)+sum(s['possible_additional_vehicles_min'] for s in segments)
    count_max=len(units)+sum(s['possible_additional_vehicles_max'] for s in segments)
    report=dict(completed_utc=utc(),scope='prospective_same_camera_new_acquisition_frozen_local_policy',
        policy_sha256=digest(policy),input_freeze_sha256=digest(package/'frozen_inputs.json'),
        source_video_sha256=capture['video_metadata']['sha256'],source_seconds=seconds,source_events=len(final['events']),
        reference_kind='Astra model reference, not human ground truth',reference_provenance=provenance,
        association_receipts=reference_receipts,unresolved_reference_segments=segments,
        full_reference_count_interval=[count_min,count_max],full_reference_flow_veh_h_interval=[count_min*3600/seconds,count_max*3600/seconds],
        conditions=conditions,type_comparison=comparison,type_scores=type_scores['tasks']['vehicle_class'],
        unit_front_review=timing,count_acceptance_checks=count_checks,count_checks_passed=all(count_checks.values()),
        source_event_statuses=dict(Counter(a['association_status'] for a in associations.values())),
        point_occupancy=dict(Counter(a['point_occupancy'] for a in associations.values())),
        reference_concerns=[dict(event_id=k,concern=a['reference_concern']) for k,a in associations.items() if a.get('reference_concern')],
        confirmed_false_event_coverage=sum(a['association_status']=='no_physical_vehicle' for a in associations.values()),
        resources=receipt['resources'],candidate_http_requests=receipt['actual_new_http_requests'],
        candidate_pipeline_wall_time_s=receipt['wall_time_s'],source_duration_to_pipeline_wall_ratio=seconds/receipt['wall_time_s'],
        capture_start_to_candidate_finish_s=(datetime.fromisoformat(receipt['completed_utc'])-datetime.fromisoformat(capture['started_utc'])).total_seconds(),
        provisional_speed_estimates=sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in final['events']),
        absolute_speed_validated=False,original_32_evaluated=False,automatic_updates_allowed=False,
        real_time_capacity_demonstrated=False,uploaded=False,pushed=False,deployed=False,
        evaluator_sha256=digest(Path(__file__)),dashboard=str(run/'dashboard_review.json'),dashboard_sha256=digest(run/'dashboard_review.json'),
        limits=['One camera and one new acquisition; no cross-camera or original-32 acceptance.',
            'Unresolved references and associations yield optimistic count-error lower bounds.',
            'Astra reference agreement is not human accuracy. Whole-event reference concerns are retained.',
            'Preserving source records and nulling merged speeds does not independently validate absolute speeds.'])
    save(output/'report.json',report)
    print(dict(count_checks=count_checks,type_comparison=comparison,unit_crossings={k:v for k,v in timing.items() if k!='details'},candidate_http_requests=receipt['actual_new_http_requests']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    evaluate(a.package,a.run,a.output)
