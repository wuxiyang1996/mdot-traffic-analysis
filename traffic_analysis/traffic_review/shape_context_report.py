"""Summarize shape/context development, retaining the failed probe and baseline."""
import json
from pathlib import Path

from .body_report import score
from .prepare import digest


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    root = Path('traffic_analysis'); runs = root / 'traffic_review_runs'
    labels = read(root / 'traffic_review_data/benchmark_v1/labels.json')
    historical = {k: v['reference_label'] for k, v in labels.items()}
    astra = read(runs / 'astra_holdout_gemma_v1/astra_task_evaluation.json')
    model_refs = {r['case_id']: r['reference'] if r['eligible'] else None
                  for r in astra['details'] if r['task'] == 'vehicle_class'}
    conditions = {}; resources = {}; evidence = {}
    for scope, references, names in [
        ('historical_development', historical, ('gemma_shape_development_v1', 'gemma_track_shape_development_v2', 'gemma_evidence_gate_development_v1')),
        ('reused_astra_development', model_refs, ('gemma_shape_astra_development_v1', 'gemma_track_shape_astra_development_v2', 'astra_holdout_gemma_v1'))]:
        shape_name, context_name, direct_name = names
        shape = rows(runs / shape_name / 'results.jsonl'); context = rows(runs / context_name / 'results.jsonl')
        requested = {r['case_id'] for r in shape}
        direct = [r for r in rows(runs / direct_name / 'results.jsonl') if r['case_id'] in requested]
        if direct_name == 'gemma_evidence_gate_development_v1':
            direct = [dict(r, prediction=r['direct_prediction']) for r in direct]
        assert {r['case_id'] for r in context} == {r['case_id'] for r in direct} == requested
        by_shape = {r['case_id']: r for r in shape}; by_context = {r['case_id']: r for r in context}
        trigger = [r['case_id'] for r in direct if r['prediction'] != by_shape[r['case_id']]['prediction']]
        replay = [dict(r, prediction=by_context[r['case_id']]['prediction']) if r['case_id'] in trigger else r for r in direct]
        conditions[scope] = {
            'direct': score(direct, references, 'prediction'),
            'shape_same_frames': score(shape, references, 'prediction'),
            'target_context_on_all_cases': score(context, references, 'prediction'),
            'selected_disagreement_policy_development_replay': score(replay, references, 'prediction'),
            'disagreement_case_ids': trigger,
            'hypothetical_replay_policy_calls_not_new_http_requests': 2 * len(shape) + len(trigger),
            'baseline_reused_from': direct_name,
            'source_results_sha256': {name: digest(runs / name / 'results.jsonl') for name in names}}
    names = ['gemma_shape_development_v1', 'gemma_shape_astra_development_v1',
             'gemma_track_shape_development_v1', 'gemma_track_shape_development_v2',
             'gemma_track_shape_astra_development_v2']
    for name in names:
        directory = runs / name; config = read(directory / 'config.json'); raw = rows(directory / 'results.jsonl')
        for path, expected in config['code_sha256'].items():
            assert digest(directory / 'source' / path) == expected
        for row in raw:
            assert row['http_requests'] == len(row['http_attempts'])
            for frame in row.get('evidence', []):
                path = frame['path']
                if path not in evidence: evidence[path] = digest(Path(path))
                assert evidence[path] == frame['sha256']
        journal = rows(directory / 'http_journal.jsonl')
        starts = [r['attempt_id'] for r in journal if r['event'] == 'started']
        finishes = [r['attempt_id'] for r in journal if r['event'] == 'finished']
        recorded = [a['attempt_id'] for r in raw for a in r['http_attempts']]
        assert len(starts) == len(finishes) == len(recorded) == len(set(recorded))
        assert set(starts) == set(finishes) == set(recorded)
        complete = len(raw) == len(config['requested_case_ids'])
        if name != 'gemma_track_shape_development_v1':
            assert complete and not any(r.get('error') for r in raw)
        resources[name] = {'records': len(raw), 'complete': complete,
                           'http_requests': len(starts), 'unbound_attempts': 0,
                           'errors': [{'case_id': r['case_id'], 'error': r['error']} for r in raw if r.get('error')],
                           'tool_calls': sum(r['tool_calls'] for r in raw)}
    live = read(runs / 'live_report_v3.json')
    result = {
        'scope': 'Development only: historical cases and reused first Astra comparison, followed by a separately frozen new-acquisition confirmation.',
        'conditions': conditions, 'resources': resources,
        'actual_new_development_http_requests': sum(r['http_requests'] for r in resources.values()),
        'verified_evidence_files': len(evidence),
        'failed_probe_note': 'The v1 context probe stopped after one successful model call and one local insufficient-track-points error. It was retained. V2 uses nearby full frames when fewer than two distinct candidate-track points exist; no old result was overwritten.',
        'model_identity_claim_limit': 'A same_target answer is a candidate judgment, not verified track identity.',
        'new_acquisition_report_sha256': digest(runs / 'live_report_v3.json'),
        'new_acquisition_type_scores': live['type_scores'],
        'extra_type_stage_adopted': False, 'decision': live['policy_decision'],
        'original_astra_32_evaluated': False, 'audit_code_sha256': digest(Path(__file__))}
    (runs / 'shape_context_report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'actual_development_http_requests': result['actual_new_development_http_requests'],
                      'conditions': conditions, 'extra_type_stage_adopted': False}, indent=2))


if __name__ == '__main__':
    main()
