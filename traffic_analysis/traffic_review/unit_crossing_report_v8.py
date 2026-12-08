"""Keep count/type identity fixed while evaluating proposed unit lane/time values."""
import argparse
import copy
import statistics
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .anchor_holdout_report import audit_http
from .astra_reference_intervals import load_reference
from .export import aggregate
from .prepare import digest
from .trajectory_pair_holdout_setup import PACKAGE, read, save
from .trajectory_pair_holdout_review import RUNS, rows

DATA = Path('traffic_analysis/traffic_review_data/unit_crossing_v8')
PARENT = RUNS / 'synchronized_merge_guard_jev_scenario_v8/combined/dashboard_review.json'
PARENT_REPORT = RUNS / 'synchronized_merge_guard_report_v8.json'
REPORT = RUNS / 'unit_crossing_report_v8.json'
BACKENDS = ('qwen', 'jev')


def freeze():
    manifest = read(DATA / 'prepared/inputs.json')
    assert len(manifest['cases']) == 4 and all(c['source_support_available'] for c in manifest['cases'])
    files = [PARENT, PARENT_REPORT, RUNS / 'synchronized_merge_guard_integrity_v8.json']
    save(DATA / 'plan.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='posthoc_development_whole_unit_front_selection_and_crossing',
        inputs_sha256=digest(DATA / 'prepared/inputs.json'), cases=4, backends=list(BACKENDS),
        maximum_new_http_operations=16, source_selection='All accepted components of the synchronized JEV graph; no reference filtering.',
        candidate_answers_seen_before_freeze=False, prior_reference_results_known=True,
        candidate_receives_reference_labels=False, report_code_sha256=digest(Path(__file__)),
        protected_sha256={str(p):digest(p) for p in files},
        rule='Select a physical-front proposal, retrieve eight dense source frames, and require a model-selected crossing interval. Otherwise abstain on lane and crossing time. Keep count membership, canonical IDs, vehicle types, baseline records and invalidated speeds unchanged.',
        acceptance='Score lane and time separately on every selected unit, including abstentions. Lane checks require no lost correct parent lanes and correct proposals on all four units. Timing checks require four resolved intervals that overlap the existing Astra source brackets. These are development checks only.',
        unknown_lane_value='unknown', unknown_crossing_time_value=None,
        aggregate_rule='Include unknown lane in per-lane totals; do not lose counted units.',
        timing_score_rule='Read scenario time overrides explicitly; the frozen legacy identity evaluator scores only original top-level source timestamps and cannot score this new output.',
        new_gemma_requests_planned=0, new_astra_tasks_planned=0, independent_validation=False))
    (DATA / 'report_source.py').write_bytes(Path(__file__).read_bytes())


def verify():
    plan = read(DATA / 'plan.json')
    assert digest(Path(__file__)) == digest(DATA / 'report_source.py') == plan['report_code_sha256']
    assert digest(DATA / 'prepared/inputs.json') == plan['inputs_sha256']
    for name, sha in plan['protected_sha256'].items():
        assert digest(Path(name)) == sha
    return plan


def interval_gap(a, b):
    return max(0., max(a[0], b[0]) - min(a[1], b[1]))


def main():
    plan = verify()
    assert not REPORT.exists()
    identity.load_reference = load_reference
    _, clips, units, _, associations, _, _ = identity.references(PACKAGE)
    parent = read(PARENT)
    parent_score = read(PARENT_REPORT)['conditions']['jev']['conditions']['scenario']
    manifest = read(DATA / 'prepared/inputs.json')
    expected = {c['case_id']:c for c in manifest['cases']}
    parent_events = {e['event_id']:e for e in parent['events']}
    matches = [m for m in parent_score['matches'] if m['association_unambiguous']]
    evidence, outcomes = {}, {}
    for backend in BACKENDS:
        run = RUNS / f'unit_crossing_{backend}_v8'
        resource = audit_http(run, plan, evidence)
        raw = rows(run / 'results.jsonl')
        assert len(raw) == 4 and not any(r.get('error') for r in raw)
        payload = copy.deepcopy(parent)
        event_by_id = {e['event_id']:e for e in payload['events']}
        details = []
        for row in raw:
            case = expected[row['case_id']]
            assert row['members'] == case['members'] and row['canonical_event_id'] == case['canonical_event_id']
            root = row['canonical_event_id']
            state = event_by_id[root]['scenario']
            before = copy.deepcopy(state)
            assert state['counted'] and state['canonical_event_id'] == root and state['provisional_mph'] is None
            resolved = row['status'] == 'model_proposed_crossing'
            state.update(lane=row['lane'] if resolved else 'unknown',
                session_time_s=row['crossing_time_s'] if resolved else None,
                crossing_interval_s=row['crossing_interval_s'] if resolved else None,
                crossing_time_status='model_front_crossing_interval_unvalidated' if resolved else 'unit_front_crossing_unresolved',
                lane_status='model_front_proposal_unvalidated' if resolved else 'unit_front_lane_unresolved',
                unit_crossing_review=dict(run=str(run), case_id=row['case_id'], results_sha256=resource['results_sha256'],
                    selected_alias=row['selected_alias'], selected_track_id=row.get('selected_candidate',{}).get('track_id')))
            reference_ids = {associations[k]['unit_reference_id'] for k in case['members']}
            assert len(reference_ids) == 1 and None not in reference_ids
            reference_id = next(iter(reference_ids))
            reference = units[reference_id]
            offset = clips[reference['clip_id']]['offset_s']
            bracket = [t + offset for t in reference['crossing_bracket_s']]
            details.append(dict(case_id=row['case_id'], canonical_event_id=root, reference_id=reference_id,
                resolved=resolved, selected_alias=row['selected_alias'], selected_track_id=row.get('selected_candidate',{}).get('track_id'),
                reference_lane=reference['lane'], before_lane=before['lane'], after_lane=state['lane'],
                before_lane_agrees=before['lane']==reference['lane'], after_lane_agrees=state['lane']==reference['lane'],
                before_crossing_time_s=before['session_time_s'], after_crossing_time_s=state['session_time_s'],
                reference_time_s=reference['session_time_s'], reference_interval_s=bracket,
                proposed_interval_s=state['crossing_interval_s'],
                before_absolute_time_error_s=abs(before['session_time_s']-reference['session_time_s']),
                after_absolute_time_error_s=abs(state['session_time_s']-reference['session_time_s']) if resolved else None,
                interval_gap_s=interval_gap(state['crossing_interval_s'],bracket) if resolved else None))
        unchanged = ('counted','canonical_event_id','vehicle_class','provisional_mph','speed_status')
        for event in payload['events']:
            old = parent_events[event['event_id']]
            assert event['baseline'] == old['baseline']
            assert all(event['scenario'][key] == old['scenario'][key] for key in unchanged)
            assert all(event[key] == old[key] for key in event if key != 'scenario')
        counted = [e['scenario'] for e in payload['events'] if e['scenario']['counted']]
        lanes = ['L1','L2','L3','L4','L5'] + (['unknown'] if any(e['lane']=='unknown' for e in counted) else [])
        payload['scenario_aggregates'] = aggregate(counted, parent['scenario_aggregates']['observed_seconds'], lanes)
        assert payload['scenario_aggregates']['vehicles'] == parent['scenario_aggregates']['vehicles']
        assert payload['scenario_aggregates']['classes'] == parent['scenario_aggregates']['classes']
        payload['unit_front_crossing_review'] = dict(plan_sha256=digest(DATA / 'plan.json'), backend=backend,
            semantics='Scenario time/lane overrides; original top-level source timestamps remain unchanged.',
            selected_units=4, resolved_units=sum(d['resolved'] for d in details), original_count_graph_preserved=True,
            source_dashboard=str(PARENT), source_dashboard_sha256=digest(PARENT), new_http_requests=resource['http_requests'])
        resources = dict(parent['selected_policy_resource_usage'])
        resources.update(parent_http_requests=parent['selected_policy_resource_usage']['http_requests'],
            unit_crossing_http_requests=resource['http_requests'], unit_crossing_model_operations=resource['model_operations'],
            http_requests=parent['selected_policy_resource_usage']['http_requests']+resource['http_requests'],
            actual_new_http_requests=resource['http_requests'],
            note='Parent operations are reused; only the unit crossing requests are new in this stage.')
        payload['selected_policy_resource_usage'] = resources
        target = run / 'dashboard_review.json'
        save(target,payload)
        all_lane = sum(event_by_id[m['event_id']]['scenario']['lane']==units[m['reference_id']]['lane'] for m in matches)
        lane_regressions = [d['reference_id'] for d in details if d['before_lane_agrees'] and not d['after_lane_agrees']]
        outcomes[backend] = dict(resources=resource, unit_details=details,
            selected_units=4, resolved_units=sum(d['resolved'] for d in details),
            selected_lane_correct=sum(d['after_lane_agrees'] for d in details), parent_selected_lane_correct=sum(d['before_lane_agrees'] for d in details),
            all_unambiguous_units=len(matches), parent_all_lane_correct=parent_score['lane_agreements'], after_all_lane_correct=all_lane,
            lane_regressions=lane_regressions, lane_development_checks_passed=not lane_regressions and all(d['after_lane_agrees'] for d in details),
            crossing_intervals_overlap_reference=sum(d['interval_gap_s']==0 for d in details),
            time_development_checks_passed=all(d['resolved'] and d['interval_gap_s']==0 for d in details),
            count_graph_classes_and_speed_values_unchanged=True, selected_policy_resource_usage=resources,
            before_selected_median_absolute_time_error_s=statistics.median(d['before_absolute_time_error_s'] for d in details),
            after_selected_median_absolute_time_error_s=statistics.median(d['after_absolute_time_error_s'] for d in details if d['resolved']) if any(d['resolved'] for d in details) else None,
            dashboard=str(target), dashboard_sha256=digest(target))
    save(REPORT,dict(completed_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=digest(DATA / 'plan.json'),
        report_code_sha256=digest(Path(__file__)), reference_kind='Astra model reference, not human ground truth',
        parent_dashboard_sha256=digest(PARENT), outcomes=outcomes, evidence_sha256=evidence,
        actual_new_http_requests=sum(c['resources']['http_requests'] for c in outcomes.values()),
        legacy_time_evaluator_used_for_new_overrides=False, independent_validation=False,
        original_32_evaluated=False, absolute_speed_validated=False, validated_for_automatic_updates=False,
        new_gemma_requests=0,new_astra_tasks=0))
    print({name:{key:value[key] for key in ('resolved_units','selected_lane_correct','after_all_lane_correct','crossing_intervals_overlap_reference','lane_development_checks_passed','time_development_checks_passed')} for name,value in outcomes.items()})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','report'))
    args=parser.parse_args()
    {'freeze':freeze,'report':main}[args.action]()
