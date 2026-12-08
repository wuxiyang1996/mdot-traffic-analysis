"""Resume only failed/missing frozen pairs, retaining every earlier HTTP attempt."""
import argparse
import copy
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .prepare import digest
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, POLICY, read, save, verify_policy
from .trajectory_pair_holdout_review import RUNS, TYPES, rows, verify_wrapper

DATA = PACKAGE / 'pair_quota_recovery_v1'
ORIGINAL = RUNS / 'trajectory_holdout_pairs_v8'
RETRY = RUNS / 'trajectory_holdout_pairs_v8_retry_v1'
MERGED = RUNS / 'trajectory_holdout_pairs_v8_recovered'


def pending_ids(expected, previous):
    assert len(expected) == len(set(expected))
    indexed = {r['pair_id']: r for r in previous}
    assert len(indexed) == len(previous) and set(indexed) <= set(expected)
    return [key for key in expected if key not in indexed or indexed[key].get('error')]


def merge_records(pairs, previous, recovered):
    expected = [p['pair_id'] for p in pairs]
    pending = pending_ids(expected, previous)
    old = {r['pair_id']: r for r in previous}
    new = {r['pair_id']: r for r in recovered}
    assert len(new) == len(recovered) and set(new) == set(pending), 'Recovery must contain exactly failed and missing pairs'
    assert not any(r.get('error') for r in recovered), 'Incomplete recovery cannot form a parent graph'
    output = []
    for pair in pairs:
        key = pair['pair_id']
        row = copy.deepcopy(new[key] if key in new else old[key])
        assert all(row[k] == pair[k] for k in ('pair_id', 'event_a', 'event_b'))
        if key in old and old[key].get('error'):
            failed = copy.deepcopy(old[key])
            assert all(failed[k] == pair[k] for k in ('pair_id', 'event_a', 'event_b'))
            row['recovery_prior_failed_executions'] = [failed]
            row['recovery_completed_execution_model_calls'] = row['model_calls']
            row['http_attempts'] = failed['http_attempts'] + row['http_attempts']
            for field in ('model_calls', 'tool_calls', 'http_requests', 'latency_s'):
                row[field] += failed[field]
            row['recovery_cost_includes_failed_executions'] = True
            row['recovery_note'] = ('Top-level decision/calls/evidence are the completed execution. Earlier failed calls and evidence '
                                    'remain nested verbatim. Resource totals include both; latency is a sum, not service latency.')
        output.append(row)
    return output


def audit_journal(records, journal):
    starts = [r['attempt_id'] for r in journal if r['event'] == 'started']
    ends = [r['attempt_id'] for r in journal if r['event'] == 'finished']
    ids = [a['attempt_id'] for r in records for a in r['http_attempts']]
    assert len(starts) == len(ends) == len(ids) == len(set(ids))
    assert set(starts) == set(ends) == set(ids)
    assert len(journal) == 2 * len(ids)
    assert all(r['http_requests'] == len(r['http_attempts']) for r in records)
    return len(ids)


def prepare():
    verify_wrapper()
    verify_policy()
    quota = read(PACKAGE / 'gemma_quota_interruption.json')
    assert digest(ORIGINAL / 'results.jsonl') == quota['results_sha256']
    assert digest(ORIGINAL / 'http_journal.jsonl') == quota['http_journal_sha256']
    config = read(ORIGINAL / 'config.json')
    manifest = read(PACKAGE / 'pairs/inputs.json')
    assert config['manifest_sha256'] == digest(PACKAGE / 'pairs/inputs.json')
    original_rows = rows(ORIGINAL / 'results.jsonl')
    attempts = audit_journal(original_rows, rows(ORIGINAL / 'http_journal.jsonl'))
    needed = pending_ids(config['requested_pair_ids'], original_rows)
    assert len(needed) == 78 and len(original_rows) == 85 and attempts == 104
    partial = dict(manifest, pairs=[p for p in manifest['pairs'] if p['pair_id'] in set(needed)])
    assert [p['pair_id'] for p in partial['pairs']] == needed
    save(DATA / 'inputs.json', partial)
    reset = datetime.fromisoformat(quota['recorded_utc']).astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    save(DATA / 'plan.json', {
        'prepared_utc': datetime.now(timezone.utc).isoformat(), 'status': 'prepared_not_executed',
        'source_run': str(ORIGINAL), 'source_results_sha256': digest(ORIGINAL / 'results.jsonl'),
        'source_journal_sha256': digest(ORIGINAL / 'http_journal.jsonl'),
        'original_manifest_sha256': digest(PACKAGE / 'pairs/inputs.json'),
        'retry_manifest_sha256': digest(DATA / 'inputs.json'), 'selection_policy_sha256': digest(POLICY),
        'requested_retry_pair_ids': needed, 'successful_original_pairs_retained_without_new_calls': 84,
        'failed_original_pairs_retried': 1, 'previously_unrequested_pairs': 77,
        'not_before_utc': reset.isoformat(), 'source_of_reset': 'Gemma daily_quota_exceeded response: resets at 00:00 UTC.',
        'candidate_answers_used_for_selection': 'Only error/missing status; no prediction quality or reference labels.',
        'new_reference_labels_loaded': False, 'prompts_sampling_options_and_models_changed': False,
        'raw_original_run_will_be_modified': False, 'automatic_background_schedule_created': False,
        'runtime_code_sha256': digest(Path(__file__)), 'selected_pair_code_sha256': config['code_sha256'],
        'client_code_sha256': digest(Path('traffic_analysis/qwen_client.py'))})
    (DATA / 'source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'retry_pairs': len(needed), 'not_before_utc': reset.isoformat(), 'new_http_requests': 0}))


def verify():
    verify_wrapper()
    verify_policy()
    plan = read(DATA / 'plan.json')
    assert digest(Path(__file__)) == digest(DATA / 'source.py') == plan['runtime_code_sha256']
    for path, key in ((ORIGINAL / 'results.jsonl', 'source_results_sha256'),
                      (ORIGINAL / 'http_journal.jsonl', 'source_journal_sha256'),
                      (PACKAGE / 'pairs/inputs.json', 'original_manifest_sha256'),
                      (DATA / 'inputs.json', 'retry_manifest_sha256'), (POLICY, 'selection_policy_sha256')):
        assert digest(path) == plan[key], str(path)
    code = Path(__file__).parent
    for name, sha in plan['selected_pair_code_sha256'].items():
        assert digest(code / name) == digest(ORIGINAL / 'source' / name) == sha
    assert digest(code.parent / 'qwen_client.py') == plan['client_code_sha256']
    return plan


def run(access_file, resume=False):
    plan = verify()
    if datetime.now(timezone.utc) < datetime.fromisoformat(plan['not_before_utc']):
        raise SystemExit('No request sent: recorded daily quota reset is ' + plan['not_before_utc'])
    args = ['.venv-client/bin/python', '-m', 'traffic_analysis.traffic_review.verify_pairs', '--data', str(DATA),
            '--backend', 'gemma', '--access-file', str(access_file), '--output', str(RETRY)]
    if resume:
        args.append('--resume')
    subprocess.run(args, check=True)


def merge():
    plan = verify()
    config = read(RETRY / 'config.json')
    original_config = read(ORIGINAL / 'config.json')
    assert config['requested_pair_ids'] == plan['requested_retry_pair_ids']
    assert config['manifest_sha256'] == plan['retry_manifest_sha256']
    for key in ('dataset_id', 'backend', 'verifier_backend', 'policy', 'source_manifest_sha256', 'track_bank_sha256', 'code_sha256'):
        assert config[key] == original_config[key], key
    original, recovered = rows(ORIGINAL / 'results.jsonl'), rows(RETRY / 'results.jsonl')
    old_journal, new_journal = rows(ORIGINAL / 'http_journal.jsonl'), rows(RETRY / 'http_journal.jsonl')
    audit_journal(original, old_journal)
    audit_journal(recovered, new_journal)
    assert all(r['started_utc'] >= plan['not_before_utc'] for r in new_journal if r['event'] == 'started')
    merged = merge_records(read(PACKAGE / 'pairs/inputs.json')['pairs'], original, recovered)
    requests = audit_journal(merged, old_journal + new_journal)
    assert not MERGED.exists(), 'Preserve any previous assembly'
    cfg = dict(original_config, recovery_kind='frozen_pair_input_slices_recombined_with_failed_attempt_cost',
        recovery_plan_sha256=digest(DATA / 'plan.json'), recovery_code_sha256=digest(Path(__file__)),
        recovery_source_runs={str(path): {'results_sha256': digest(path / 'results.jsonl'),
                                       'http_journal_sha256': digest(path / 'http_journal.jsonl')} for path in (ORIGINAL, RETRY)})
    save(MERGED / 'config.json', cfg)
    (MERGED / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in merged))
    (MERGED / 'http_journal.jsonl').write_bytes((ORIGINAL / 'http_journal.jsonl').read_bytes() + (RETRY / 'http_journal.jsonl').read_bytes())
    for name, sha in original_config['code_sha256'].items():
        target = MERGED / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ORIGINAL / 'source' / name).read_bytes())
        assert digest(target) == sha
    save(DATA / 'assembly.json', {'assembled_utc': datetime.now(timezone.utc).isoformat(),
        'merged_run': str(MERGED), 'merged_results_sha256': digest(MERGED / 'results.jsonl'),
        'merged_journal_sha256': digest(MERGED / 'http_journal.jsonl'), 'completed_pairs': len(merged),
        'actual_pair_http_requests_including_original_failure': requests,
        'new_retry_http_requests': audit_journal(recovered, new_journal), 'raw_failed_execution_preserved': True,
        'successful_original_rows_unchanged': all(r == next(x for x in merged if x['pair_id'] == r['pair_id'])
                                                for r in original if not r.get('error')),
        'missing_answers_imputed': False, 'frozen_candidate_policy_changed': False})
    print(json.dumps({'completed_pairs': len(merged), 'pair_http_attempts': requests}))


def parent():
    from .pair_accounting import build
    from .evidence import SourceStore
    from .fuse_validated_candidates import fuse
    from .identity_guard import prepare as prepare_guard
    verify()
    receipt = read(DATA / 'assembly.json')
    assert digest(MERGED / 'results.jsonl') == receipt['merged_results_sha256']
    assert digest(MERGED / 'http_journal.jsonl') == receipt['merged_journal_sha256']
    source = CAPTURE / 'review'
    ledger = RUNS / 'trajectory_holdout_pair_accounting_v8'
    base = RUNS / 'trajectory_holdout_base_v8'
    assert not ledger.exists() and not base.exists() and not (PACKAGE / 'guard_inputs').exists()
    build(MERGED, SourceStore(source), ledger)
    fuse(TYPES, MERGED, ledger, base, PACKAGE / 'frozen_policy.json', source)
    result = prepare_guard(ledger, source, PACKAGE / 'guard_inputs', PACKAGE / 'frozen_policy.json')
    print(json.dumps({'guard_pairs': len(result['cases']), 'new_model_requests': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'run', 'merge', 'parent'))
    parser.add_argument('--access-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage == 'run':
        if not args.access_file:
            parser.error('Gemma requires its private access file')
        run(args.access_file, args.resume)
    else:
        globals()[args.stage]()
