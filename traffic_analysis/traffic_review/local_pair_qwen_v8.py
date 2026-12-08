"""Evaluate a complete local Qwen pair policy while frozen Gemma recovery waits."""
import argparse
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .anchor_holdout_report import audit_http, group_reference
from .evidence import SourceStore
from .export import export
from .pair_accounting import build
from .prepare import digest
from .recover_pair_quota import verify as verify_recovery
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, read, save
from .trajectory_pair_holdout_review import RUNS, rows
from .trajectory_pair_report import audit_pair_export

DATA = Path('traffic_analysis/traffic_review_data/local_pair_qwen_v8')
PAIR_RUN = RUNS / 'local_pair_qwen_v8'
TYPE_RUN = RUNS / 'local_type_qwen_short_v8'
LEDGER = RUNS / 'local_pair_qwen_accounting_v8'
COMBINED = RUNS / 'local_qwen_combined_v8'
REPORT = RUNS / 'local_pair_qwen_report_v8.json'


def prepare():
    if DATA.exists():
        raise ValueError('Preserve existing local pair plan')
    verify_recovery()
    typed = rows(TYPE_RUN / 'results.jsonl')
    assert len(typed) == 77 and not any(r.get('error') for r in typed)
    assert len(read(PACKAGE / 'pairs/inputs.json')['pairs']) == 162
    code = Path(__file__).parent
    files = [code / n for n in ('local_pair_qwen_v8.py', 'verify_pairs.py', 'pair_review.py',
        'pair_accounting.py', 'export.py', 'short_review.py', 'timeline.py', 'evidence.py', 'transport.py', 'prepare.py')]
    files += [code.parent / 'qwen_client.py']
    protected = [PACKAGE / 'pairs/inputs.json', PACKAGE / 'candidate_inputs.json', PACKAGE / 'frozen_policy.json',
        PACKAGE / 'live_v8/astra_reference.json', PACKAGE / 'live_v8/astra_associations.json',
        RUNS / 'trajectory_holdout_pairs_v8/results.jsonl', RUNS / 'trajectory_holdout_pairs_v8/http_journal.jsonl',
        RUNS / 'trajectory_pair_holdout_partial_report_v8.json', TYPE_RUN / 'results.jsonl']
    save(DATA / 'plan.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='posthoc_local_qwen_type_and_verified_pair_development_on_v8',
        prior_reference_and_gemma_results_known=True, qwen_short_type_results_known=True,
        qwen_pair_answers_seen_before_freeze=False, pairs=162, type_condition='qwen_short',
        policy='Unchanged twelve-frame pair proposal; every same_unit proposal receives four event-bound anchor verification images from the same Qwen backend. Existing graph contradictions and window checks remain unchanged.',
        type_run=str(TYPE_RUN), pair_manifest=str(PACKAGE / 'pairs/inputs.json'),
        candidate_requests_receive_reference_labels=False, gemma_requests_planned=0,
        planned_model_operations_min=162, planned_model_operations_max=324,
        independent_policy_acceptance=False, original_v8_gemma_policy_changed=False,
        acceptance='Report identity-based misses/extras, mixed-unit components, group types, lane/time and invalidated speeds separately. Do not treat raw pair agreement as count acceptance.',
        code_sha256={str(p.relative_to(code.parent)): digest(p) for p in files},
        protected_sha256={str(p): digest(p) for p in protected}))
    for p in files:
        target = DATA / 'source' / p.relative_to(code.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes())
    print(json.dumps({'qwen_pairs': 162, 'gemma_requests': 0, 'independent_acceptance': False}))


def verify():
    plan = read(DATA / 'plan.json')
    code = Path(__file__).parent.parent
    for name, sha in plan['code_sha256'].items():
        assert digest(code / name) == digest(DATA / 'source' / name) == sha, name
    for path, sha in plan['protected_sha256'].items():
        assert digest(Path(path)) == sha, path
    verify_recovery()
    return plan


def run():
    verify()
    assert not PAIR_RUN.exists(), 'Preserve any previous attempt'
    subprocess.run(['.venv-client/bin/python', '-m', 'traffic_analysis.traffic_review.verify_pairs',
        '--data', str(PACKAGE / 'pairs'), '--backend', 'qwen', '--output', str(PAIR_RUN)], check=True)


def report():
    plan = verify()
    assert not REPORT.exists() and not LEDGER.exists() and not COMBINED.exists()
    identity.load_reference = load_reference
    source = CAPTURE / 'review'
    store = SourceStore(source)
    evidence = {}
    resources = audit_http(PAIR_RUN, plan, evidence)
    raw = rows(PAIR_RUN / 'results.jsonl')
    assert len(raw) == 162 and not any(r.get('error') for r in raw)
    pair_payload = build(PAIR_RUN, store, LEDGER)
    audit_pair_export(LEDGER / 'dashboard_review.json', source)
    type_cfg = read(TYPE_RUN / 'config.json')
    typed, derived = rows(TYPE_RUN / 'results.jsonl'), rows(LEDGER / 'results.jsonl')
    assert len(typed) == 77 and not any(r.get('error') for r in typed)
    config = dict(dataset_id='local_qwen_combined_v8', benchmark_kind=plan['scope'],
        backend='qwen_short_type_and_qwen_verified_pairs', mode='combined_policy',
        policy_selection='posthoc_development_not_frozen_v8_acceptance',
        source_manifest_sha256=type_cfg['source_manifest_sha256'], track_bank_sha256=type_cfg['track_bank_sha256'],
        type_labels=type_cfg['type_labels'], requested_case_ids=[r['case_id'] for r in typed + derived],
        source_runs={str(p): digest(p / 'results.jsonl') for p in (TYPE_RUN, PAIR_RUN, LEDGER)},
        local_plan_sha256=digest(DATA / 'plan.json'), assembly_code_sha256=digest(Path(__file__)))
    save(COMBINED / 'config.json', config)
    (COMBINED / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in typed + derived))
    payload = export(COMBINED, store, source / 'geometry_audit.json', COMBINED / 'dashboard_review.json')
    pair_events = {r['event_id']: r for r in pair_payload['events']}
    for event in payload['events']:
        pair_state = pair_events[event['event_id']]['scenario']
        for key in ('counted', 'canonical_event_id', 'lane', 'session_time_s', 'provisional_mph', 'speed_status'):
            assert event['scenario'][key] == pair_state[key]
        for key in ('class_identity_binding', 'crossing_time_status'):
            if key in pair_state:
                event['scenario'][key] = pair_state[key]
    payload['pair_review'] = pair_payload['pair_review']
    payload['selected_policy_resource_usage'] = dict(type_model_operations=77,
        pair_model_operations=resources['model_operations'], http_requests=77 + resources['http_requests'],
        note='Measured selected operations; type calls are reused from the separate local comparison and not new in this pair stage.')
    (COMBINED / 'dashboard_review.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    audit_pair_export(COMBINED / 'dashboard_review.json', source)
    evaluation = identity.evaluate(PACKAGE, COMBINED / 'dashboard_review.json', COMBINED / 'astra_identity_evaluation.json')
    _, _, _, _, associations, _, _ = identity.references(PACKAGE)
    details = []
    for row in raw:
        a, b = [associations[row[k]]['unit_reference_id'] for k in ('event_a', 'event_b')]
        target = ('same_unit' if a == b else 'different_units') if a and b else None
        details.append(dict(pair_id=row['pair_id'], event_a=row['event_a'], event_b=row['event_b'],
            reference=target, prediction=row['prediction'], correct=row['prediction'] == target if target else None,
            proposal=row['calls'][0]['prediction'], model_operations=row['model_calls']))
    indexed = {r['pair_id']: r for r in details}
    prior = rows(RUNS / 'trajectory_holdout_pairs_v8/results.jsonl')
    prefix = []
    for row in prior:
        if row.get('error'):
            continue
        current = indexed[row['pair_id']]
        prefix.append(dict(pair_id=row['pair_id'], reference=current['reference'], gemma=row['prediction'],
            qwen=current['prediction'], gemma_correct=row['prediction'] == current['reference'] if current['reference'] else None,
            qwen_correct=current['correct']))
    graph = read(LEDGER / 'identity_graph.json')
    groups = group_reference(graph, associations)
    result = dict(completed_utc=datetime.now(timezone.utc).isoformat(), scope=plan['scope'],
        reference_kind='Astra model reference, not human truth', plan_sha256=digest(DATA / 'plan.json'),
        resources=resources, new_gemma_http_requests=0, new_astra_task_submissions=0,
        pair_scores=dict(requested=162, eligible=sum(r['reference'] is not None for r in details),
            correct=sum(r['correct'] is True for r in details), details=details,
            prediction_counts=dict(Counter(r['prediction'] for r in details))),
        gemma_successful_prefix_comparison=dict(records=len(prefix), eligible=sum(r['reference'] is not None for r in prefix),
            gemma_correct=sum(r['gemma_correct'] is True for r in prefix), qwen_correct=sum(r['qwen_correct'] is True for r in prefix),
            details=prefix, scope='Nonrandom successful execution prefix only; not a complete Gemma policy comparison.'),
        accepted_groups=groups, rejected_components=graph['rejected_components'],
        invalid_or_unresolved_groups=[g for g in groups if g['reference_kind'] != 'same_vehicle'],
        conditions=evaluation['conditions'], model_reference_checks=evaluation['model_reference_checks'],
        dashboard=str(COMBINED / 'dashboard_review.json'), dashboard_sha256=digest(COMBINED / 'dashboard_review.json'),
        provisional_speed_estimates=sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in payload['events']),
        selected_policy_resource_usage=payload['selected_policy_resource_usage'], evidence_sha256=evidence,
        frozen_v8_policy_and_partial_gemma_results_preserved=True, independent_prospective_acceptance=False,
        original_32_evaluated=False, absolute_speed_validated=False, validated_for_automatic_updates=False,
        report_code_sha256=digest(Path(__file__)))
    save(REPORT, result)
    print(json.dumps({'pair_scores': {k: result['pair_scores'][k] for k in ('requested', 'eligible', 'correct')},
        'conditions': {k: {f: v[f] for f in ('counted_anchors', 'missed_unit_lower_bound', 'extra_anchor_lower_bound')} for k,v in evaluation['conditions'].items()},
        'invalid_or_unresolved_groups':len(result['invalid_or_unresolved_groups']),
        'new_http_requests':resources['http_requests']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'report'))
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'report': report}[args.action]()
