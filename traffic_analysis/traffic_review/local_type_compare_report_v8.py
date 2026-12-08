"""Score completed local comparisons without changing the pending frozen v8 policy."""
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .anchor_holdout_report import audit_http
from .evidence import SourceStore
from .export import export
from .local_type_compare_v8 import DATA, RUNS, INPUT, BACKENDS, CONDITIONS, verify
from .prepare import digest
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, read, save
from .recover_pair_quota import verify as verify_recovery

REPORT = RUNS / 'local_type_compare_report_v8.json'


def paired_changes(before, after):
    prior = {r['case_id']: r for r in before}
    changes = []
    for row in after:
        old = prior[row['case_id']]
        assert (row['reference'], row['eligible'], row['reference_unit_id']) == (
            old['reference'], old['eligible'], old['reference_unit_id'])
        if row['prediction'] != old['prediction']:
            changes.append(dict(case_id=row['case_id'], event_id=row['event_id'],
                reference=row['reference'], before=old['prediction'], after=row['prediction'],
                eligible=row['eligible'], corrected=row['eligible'] and row['correct'] and not old['correct'],
                regressed=row['eligible'] and old['correct'] and not row['correct']))
    return dict(changed=len(changes), corrections=sum(r['corrected'] for r in changes),
                regressions=sum(r['regressed'] for r in changes), details=changes)


def selectivity(details):
    eligible = [r for r in details if r['eligible']]
    definite = [r for r in eligible if r['reference'] != 'unknown']
    accepted = [r for r in definite if r['prediction'] != 'unknown' and not r.get('error')]
    unknown = [r for r in eligible if r['reference'] == 'unknown']
    return dict(known_reference_records=len(definite), known_reference_correct=sum(r['correct'] for r in definite),
        known_reference_abstentions=sum(r['prediction'] == 'unknown' for r in definite),
        known_reference_definite_answers=len(accepted),
        known_reference_definite_answer_errors=sum(not r['correct'] for r in accepted),
        unknown_reference_records=len(unknown), unknown_reference_preserved=sum(r['prediction'] == 'unknown' for r in unknown),
        unknown_reference_overclaims=sum(r['prediction'] != 'unknown' and not r.get('error') for r in unknown),
        confusion={label: dict(Counter(r['prediction'] for r in eligible if r['reference'] == label))
                   for label in ('passenger_car', 'truck', 'unknown')})


def main():
    if REPORT.exists():
        raise ValueError('Preserve completed comparison')
    plan = verify()
    verify_recovery()
    identity.load_reference = load_reference
    store = SourceStore(CAPTURE / 'review')
    baseline = read(RUNS / 'trajectory_pair_holdout_partial_report_v8.json')
    before = baseline['gemma_type_details']
    conditions, evidence_hashes, scores = {}, {}, {}
    frozen_times = {}
    for condition in CONDITIONS:
        for backend in BACKENDS:
            name = backend + '_' + condition
            run = RUNS / f'local_type_{name}_v8'
            resource = audit_http(run, plan, evidence_hashes)
            assert resource['records'] == 77 and resource['case_errors'] == 0
            raw = [json.loads(s) for s in (run / 'results.jsonl').read_text().splitlines()]
            resource['sum_case_latency_s'] = sum(r['latency_s'] for r in raw)
            resource['sum_http_latency_s'] = sum(a['latency_s'] for r in raw for a in r['http_attempts'])
            assert all(r['model_calls'] == 1 for r in raw)
            assert all(r['tool_calls'] == (0 if condition == 'short' else 1) for r in raw)
            cfg = read(run / 'config.json')
            assert cfg['comparison_plan_sha256'] == digest(DATA / 'plan.json')
            assert cfg['manifest_sha256'] == digest(INPUT)
            score = identity.task_scores(PACKAGE, run, run / 'astra_task_evaluation.json')
            scores[name] = score['details']
            payload = export(run, store, CAPTURE / 'review/geometry_audit.json', run / 'dashboard_review.json')
            prior_payload = read(RUNS / 'trajectory_holdout_types_only_v8.json')
            prior_events = {r['event_id']: r for r in prior_payload['events']}
            for event in payload['events']:
                previous = prior_events[event['event_id']]
                for key in ('counted', 'canonical_event_id', 'provisional_mph', 'lane'):
                    assert event['scenario'][key] == previous['scenario'][key]
                assert event['session_time_s'] == previous['session_time_s']
                frozen_times[event['event_id']] = event['session_time_s']
            units = identity.evaluate(PACKAGE, run / 'dashboard_review.json', run / 'astra_identity_evaluation.json')
            for field in ('counted_anchors', 'missed_unit_lower_bound', 'extra_anchor_lower_bound', 'lane_agreements'):
                assert units['conditions']['scenario'][field] == baseline['automatic_and_types_only_conditions']['scenario'][field]
            conditions[name] = dict(resources=resource, type_scores=score['tasks']['vehicle_class'],
                selectivity=selectivity(score['details']), changes_from_gemma=paired_changes(before, score['details']),
                physical_unit_type_scenario=units['conditions']['scenario'],
                type_suggestions_only=True, count_lane_time_and_speed_unchanged=True,
                dashboard=str(run / 'dashboard_review.json'), dashboard_sha256=digest(run / 'dashboard_review.json'),
                score_sha256=digest(run / 'astra_task_evaluation.json'))
    comparisons = {backend: paired_changes(scores[backend + '_short'], scores[backend + '_timeline']) for backend in BACKENDS}
    decision_table = []
    for row in before:
        item = {k: row[k] for k in ('case_id', 'event_id', 'reference', 'eligible', 'baseline_prediction', 'baseline_class_was_definite')}
        item['gemma_short'] = row['prediction']
        for name in conditions:
            item[name] = next(r['prediction'] for r in scores[name] if r['case_id'] == row['case_id'])
        decision_table.append(item)
    verify_recovery()
    csv_path = RUNS / 'local_type_compare_decisions_v8.csv'
    with csv_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decision_table[0]))
        writer.writeheader()
        writer.writerows(decision_table)
    result = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        scope=plan['scope'], reference_kind='Astra model reference, not human truth',
        source_seconds=baseline['source_seconds'], source_events=len(store.events),
        requested_type_records=77, eligible_type_records=76,
        plan_sha256=digest(DATA / 'plan.json'),
        gemma_short_reused=dict(type_scores=baseline['gemma_type_scores'], selectivity=selectivity(before),
            original_http_requests=77, new_http_requests=0),
        conditions=conditions, timeline_vs_short=comparisons, decisions=decision_table,
        decisions_csv=str(csv_path), decisions_csv_sha256=digest(csv_path),
        actual_new_http_requests=sum(c['resources']['http_requests'] for c in conditions.values()),
        new_gemma_http_requests=0, new_astra_task_submissions=0,
        evidence_sha256=evidence_hashes, plan_frozen_before_local_candidate_requests=True,
        selection_after_existing_gemma_and_astra_results=True,
        original_frozen_full_policy_unchanged_and_still_pending=True,
        independent_prospective_acceptance=False, original_32_evaluated=False,
        absolute_speed_validated=False, validated_for_automatic_updates=False,
        limitations=['Record-level scores may include multiple records of one vehicle; physical-unit scores are separate.',
            'Timeline condition adds source frames and uses the existing timeline instruction; it does not isolate frame count from prompt format.',
            'Twelve frames share four image slots under the same 307200-pixel-per-image server cap; more temporal samples can reduce detail per frame at model preprocessing.',
            'Qwen chat and JEV decisions share local base weights; JEV uses its decision adapter and calibration. Their agreement is not independent-model confirmation.',
            'Only four reference-unknown records; preserving them is not general unknown calibration.',
            'Same local server, serial requests and warm caches; latency excludes service startup and is not a dollar-cost estimate.',
            'Candidate references are not passed to models, but the designer knew the earlier Gemma/reference result. Any policy selected here needs new independent validation.'],
        report_code_sha256=digest(Path(__file__)))
    save(REPORT, result)
    print(json.dumps({'new_http_requests': result['actual_new_http_requests'],
        'scores': {k: c['type_scores'] for k, c in conditions.items()}, 'timeline_vs_short':
        {k: {f: v[f] for f in ('changed', 'corrections', 'regressions')} for k, v in comparisons.items()}}, indent=2))


if __name__ == '__main__':
    main()
