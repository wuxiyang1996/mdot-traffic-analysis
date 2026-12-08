"""Summarize frozen evidence ablations; no new inference or reference generation."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .prepare import digest


PAIR_RUNS = {
    'gemma_pairs_v1': 'gemma_pair_accounting_v1',
    'jev_pairs_v1': 'jev_pair_accounting_v1',
    'qwen_pairs_v1': 'qwen_pair_accounting_v1',
    'gemma_pair_anchors_v2': 'gemma_anchor_accounting_v2',
    'gemma_verified_pairs_v3': 'gemma_verified_accounting_v3',
}


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keys = [row.get('pair_id', row.get('case_id')) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate inference records')
    return rows


def resources(rows):
    responses = [response for row in rows for response in
                 ([row['response']] if 'response' in row else
                  [call['response'] for call in row.get('calls', []) if 'response' in call])]
    usage = [response.get('usage', {}) for response in responses]
    attempts = [attempt for row in rows for attempt in row['http_attempts']]
    if len(attempts) != sum(row['http_requests'] for row in rows):
        raise ValueError('HTTP attempt ledger mismatch')
    return {
        'logical_model_operations': sum(row['model_calls'] for row in rows),
        'http_requests': len(attempts),
        'http_retries': sum(attempt['attempt_in_operation'] > 1 for attempt in attempts),
        'evidence_retrievals': sum(row['tool_calls'] for row in rows),
        'median_end_to_end_latency_s': median(row['latency_s'] for row in rows),
        'median_http_attempt_latency_s': median(attempt['latency_s'] for attempt in attempts),
        'sum_end_to_end_latency_s': sum(row['latency_s'] for row in rows),
        'usage_complete': len(usage) == sum(row['model_calls'] for row in rows)
                          and all('prompt_tokens' in item and 'completion_tokens' in item for item in usage),
        'prompt_tokens': sum(item.get('prompt_tokens', 0) for item in usage),
        'completion_tokens': sum(item.get('completion_tokens', 0) for item in usage),
    }


def generate(root, data):
    labels = json.loads((data / 'pairs_v1/labels.json').read_text())
    # Labels are read only here, after inference, for development evaluation.
    pair_runs, table = {}, []
    for name, accounting_name in PAIR_RUNS.items():
        directory = root / name
        rows = read_rows(directory / 'results.jsonl')
        summary = json.loads((directory / 'summary.json').read_text())
        config = json.loads((directory / 'config.json').read_text())
        if set(row['pair_id'] for row in rows) != set(config['requested_pair_ids']):
            raise ValueError('Incomplete pair run')
        accounting = json.loads((root / accounting_name / 'known_reference_accounting.json').read_text())
        graph = json.loads((root / accounting_name / 'identity_graph.json').read_text())
        metrics = resources(rows)
        pair_runs[name] = {'summary': summary, 'resources': metrics,
            'results_sha256': digest(directory / 'results.jsonl'),
            'config_sha256': digest(directory / 'config.json'),
            'accounting_report': str(root / accounting_name / 'known_reference_accounting.json'),
            'accepted_structural_components': graph['components'],
            'rejected_structural_components': graph['rejected_components']}
        table.append(dict(run=name, correct=summary['correct'], n=summary['requested'],
            same_unit_correct=summary['groups']['same_unit']['correct'], same_unit_n=8,
            different_units_correct=summary['groups']['different_units']['correct'], different_units_n=8,
            false_trigger_pair_correct=summary['groups']['not_two_vehicles']['correct'], false_trigger_pair_n=4,
            false_merges=summary['false_merges_of_different_units'],
            false_trigger_pairs_merged=summary['false_trigger_pairs_called_same_unit'],
            errors=summary['errors'], **metrics,
            scenario_known_missed_unit_lower_bound=accounting['scenario']['missed_reference_units_lower_bound'],
            scenario_known_extra_anchor_lower_bound=accounting['scenario']['extra_anchors_lower_bound'],
            mixed_reference_unit_components=len(accounting['scenario']['false_merge_components'])))
    short_runs = {}
    for name in ('gemma_short_v3', 'gemma_timeline_v3'):
        directory = root / name
        rows = read_rows(directory / 'results.jsonl')
        short_runs[name] = {'summary': json.loads((directory / 'summary.json').read_text()),
                           'resources': resources(rows), 'results_sha256': digest(directory / 'results.jsonl')}

    decisions = {backend: {row['pair_id']: row for row in read_rows(root / f'{backend}_pairs_v1/results.jsonl')}
                 for backend in ('gemma', 'jev', 'qwen')}
    # These are offline counterfactuals, not live conditional-route experiments.
    agreements = []
    for primary, verifier in (('gemma', 'qwen'), ('gemma', 'jev'), ('qwen', 'jev')):
        proposed = [key for key, row in decisions[primary].items() if row['prediction'] == 'same_unit']
        accepted = [key for key in proposed if decisions[verifier][key]['prediction'] == 'same_unit']
        wrong = [key for key in accepted if labels[key]['reference_label'] != 'same_unit']
        agreements.append({'primary': primary, 'verifier': verifier,
            'counterfactual_only': True, 'accepted_pair_ids': accepted, 'wrong_pair_ids': wrong,
            'estimated_logical_operations': 20 + len(proposed)})
    shared_wrong = [key for key in decisions['gemma']
                    if all(rows[key]['prediction'] == 'same_unit' for rows in decisions.values())
                    and labels[key]['reference_label'] != 'same_unit']
    verified = read_rows(root / 'gemma_verified_pairs_v3/results.jsonl')
    unchanged_proposals = all(row['calls'][0]['prediction'] == decisions['gemma'][row['pair_id']]['prediction']
                              and row['calls'][0]['prompt_sha256'] == decisions['gemma'][row['pair_id']]['prompt_sha256']
                              for row in verified)
    result = {
        'scope': 'Historical development evidence ablations; no independent validation or original Astra-32 evaluation.',
        'pair_reference_labels_sha256': digest(data / 'pairs_v1/labels.json'),
        'pair_table': table, 'pair_runs': pair_runs, 'single_event_frame_ablations': short_runs,
        'cross_model_agreement_counterfactuals': agreements,
        'wrong_same_unit_proposals_shared_by_all_three': shared_wrong,
        'live_conditional_first_stage_matches_prior_gemma_prompts_and_predictions': unchanged_proposals,
        'independent_validation_complete': False, 'original_astra_32_evaluated': False,
        'automatic_suppression_accepted': False,
        'limits': [
            'Paired cases were selected using historical labels for development balance, not an independent blind evaluation.',
            'The temporal-anchor and conditional policies were developed after viewing errors on these same cases.',
            'A reference-unknown case can remain unresolved; repeated agreement does not establish identity.',
            'Pair relation, event-status agreement, canonical-unit counts and vehicle class are different tasks.',
            'Historical count errors are optimistic lower bounds on reviewed units, not full-video counting accuracy.',
            'End-to-end latency includes local evidence retrieval; HTTP timing is reported separately.',
            'Token counts across backends use different tokenizers; no dollar savings are inferred.',
        ],
        'report_code_sha256': digest(Path(__file__)),
    }
    (root / 'followup_report.json').write_text(json.dumps(result, indent=2) + '\n')
    with (root / 'pair_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('traffic_analysis/traffic_review_runs'))
    p.add_argument('--data', type=Path, default=Path('traffic_analysis/traffic_review_data'))
    args = p.parse_args()
    result = generate(args.runs, args.data)
    print(json.dumps({'pair_runs': len(result['pair_table']),
        'shared_wrong_merge_pair_ids': result['wrong_same_unit_proposals_shared_by_all_three'],
        'first_stage_reproduced': result['live_conditional_first_stage_matches_prior_gemma_prompts_and_predictions']}, indent=2))
