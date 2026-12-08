"""Separate source-support abstention from new model judgement in count changes."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .evidence import SourceStore
from .native_merge_guard_v8 import accepted_pairs
from .pair_accounting import build
from .synchronized_merge_guard_v8 import DATA, RUNS, CAPTURE, PAIR_RUN, LEDGER, read, save, rows, digest, verify
from .trajectory_pair_holdout_setup import PACKAGE

RULE = DATA / 'coverage_control_plan.json'
ROOT = RUNS / 'synchronized_guard_coverage_only_v8'
REPORT = RUNS / 'synchronized_guard_coverage_report_v8.json'


def prepare():
    verify()
    starts = {}
    for backend in ('qwen', 'jev'):
        run = RUNS / f'synchronized_merge_guard_{backend}_v8'
        path = run / 'results.jsonl'
        starts[backend] = len(rows(path)) if path.exists() else 0
    assert not any(starts.values()), 'Freeze the count control before any new guard answer'
    save(RULE, dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        source_plan_sha256=digest(DATA / 'plan.json'), inputs_sha256=digest(DATA / 'inputs.json'),
        rule='Preserve original parent positives only when source support is available; withhold all unsupported and previously rejected positives. No new model decision is made.',
        purpose='Isolate count changes from source-only abstention, so they are not credited to the new VLM guard.',
        new_model_answers_seen=starts, new_http_requests=0, type_comparison_permitted=False,
        independent_validation=False, code_sha256=digest(Path(__file__))))
    (DATA / 'coverage_control_source.py').write_bytes(Path(__file__).read_bytes())


def run():
    verify()
    rule = read(RULE)
    assert digest(Path(__file__)) == digest(DATA / 'coverage_control_source.py') == rule['code_sha256']
    assert digest(DATA / 'inputs.json') == rule['inputs_sha256']
    assert not ROOT.exists() and not REPORT.exists()
    manifest, graph = read(DATA / 'inputs.json'), read(LEDGER / 'identity_graph.json')
    supported = {c['pair_id'] for c in manifest['cases']}
    accepted = accepted_pairs(graph)
    output = []
    for original in rows(PAIR_RUN / 'results.jsonl'):
        row = copy.deepcopy(original)
        if row['prediction'] == 'same_unit' and row['pair_id'] not in supported & accepted:
            row['prior_pair_prediction'] = row['prediction']
            row['prediction'] = 'unknown'
            row['decision_origin'] = 'source_support_only_abstention_no_new_model_decision'
            row['source_support_rule_sha256'] = digest(RULE)
        output.append(row)
    pairs = ROOT / 'pairs'
    save(pairs / 'config.json', dict(read(PAIR_RUN / 'config.json'),
        benchmark_kind='posthoc_source_support_count_control', source_support_rule_sha256=digest(RULE),
        source_pair_results_sha256=digest(PAIR_RUN / 'results.jsonl'),
        additional_model_requests=0, parent_requests_reused=True))
    (pairs / 'results.jsonl').write_text(''.join(__import__('json').dumps(r) + '\n' for r in output))
    store = SourceStore(CAPTURE / 'review')
    accounting = ROOT / 'accounting'
    payload = build(pairs, store, accounting)
    identity.load_reference = load_reference
    score = identity.evaluate(PACKAGE, accounting / 'dashboard_review.json', ROOT / 'identity_evaluation.json')
    keys = ('counted_anchors', 'reference_units', 'optimistic_unit_matches', 'missed_unit_lower_bound',
            'extra_anchor_lower_bound', 'matched_event_error_lower_bound', 'known_false_merge_components')
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(), rule_sha256=digest(RULE),
        scope='source_support_only_count_control_without_new_model_decisions',
        supported_pairs=len(supported), unsupported_pairs=len(manifest['unsupported_pairs']),
        conditions={k:{field:v[field] for field in keys} for k,v in score['conditions'].items()},
        model_reference_checks=score['model_reference_checks'],
        source_pair_results_sha256=digest(PAIR_RUN / 'results.jsonl'),
        output_pair_results_sha256=digest(pairs / 'results.jsonl'),
        dashboard=str(accounting / 'dashboard_review.json'), dashboard_sha256=digest(accounting / 'dashboard_review.json'),
        type_answers_used=False, class_scores_comparable_to_JEV_scenarios=False,
        new_http_requests=0, new_model_operations=0, reused_parent_http_requests=payload['pair_review']['http_requests'],
        independent_validation=False, validated_for_automatic_updates=False)
    save(REPORT, report)
    print(report['conditions']['scenario'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    args = parser.parse_args()
    {'prepare':prepare, 'run':run}[args.action]()
