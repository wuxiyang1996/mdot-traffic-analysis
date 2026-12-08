"""Count saved model usage once, distinguishing missing usage from zero cost."""
import argparse
import math
import statistics
from collections import Counter
from pathlib import Path

from .local_review_pipeline import utc
from .prepare import digest
from .trajectory_pair_route import read, rows, save


def response_usage(response):
    """A JEV wrapper duplicates its raw response usage; never add both copies."""
    direct = response.get('usage')
    raw = (response.get('raw_response') or {}).get('usage')
    if direct is not None and raw is not None:
        assert direct == raw, 'Wrapped and raw token usage disagree'
    usage = direct if direct is not None else raw
    if usage is None:
        return None
    normalized = {}
    for name in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        value = usage.get(name)
        assert isinstance(value, int) and not isinstance(value, bool) and value >= 0, name
        normalized[name] = value
    assert normalized['total_tokens'] == normalized['prompt_tokens'] + normalized['completion_tokens']
    details = usage.get('prompt_tokens_details')
    cached = details.get('cached_tokens') if isinstance(details, dict) else None
    if cached is not None:
        assert isinstance(cached, int) and not isinstance(cached, bool) and 0 <= cached <= normalized['prompt_tokens']
    normalized['cached_prompt_tokens'] = cached
    return normalized


def execution_history(row, key, path='completed'):
    """Read retained prior calls without adding their rolled-up HTTP costs twice."""
    yield path, row
    attempts = {a['attempt_id'] for a in row['http_attempts']}
    for i, prior in enumerate(row.get('recovery_prior_failed_executions', [])):
        assert prior[key] == row[key], 'Recovery history changes record identity'
        assert {a['attempt_id'] for a in prior['http_attempts']} <= attempts, 'Recovery history loses HTTP attempts'
        yield from execution_history(prior, key, f'{path}/prior_failed/{i}')


def stage_usage(run):
    config = read(run / 'config.json')
    values = rows(run / 'results.jsonl')
    key = 'case_id' if 'requested_case_ids' in config else 'pair_id'
    expected = config['requested_case_ids' if key == 'case_id' else 'requested_pair_ids']
    assert len(values) == len(expected) and {r[key] for r in values} == set(expected), 'Incomplete stage'
    attempts = [attempt for row in values for attempt in row['http_attempts']]
    identifiers = [a['attempt_id'] for a in attempts]
    assert len(set(identifiers)) == len(identifiers)
    assert all(r['http_requests'] == len(r['http_attempts']) for r in values)
    journal = rows(run / 'http_journal.jsonl')
    starts = [r['attempt_id'] for r in journal if r['event'] == 'started']
    ends = [r['attempt_id'] for r in journal if r['event'] == 'finished']
    assert len(starts) == len(ends) == len(identifiers) and set(starts) == set(ends) == set(identifiers)
    calls = []
    historical_errors = 0
    for row in values:
        for execution, saved in execution_history(row, key):
            historical_errors += execution != 'completed' and bool(saved.get('error'))
            for i, call in enumerate(saved.get('calls', [])):
                response = call.get('response') or {}
                raw = response.get('raw_response') or response
                usage = response_usage(response)
                calls.append(dict(record_id=row[key], execution=execution, call_index=i, stage=call.get('stage'),
                    response_retained=bool(response),
                    model=response.get('model', raw.get('model')), response_id=raw.get('id'),
                    usage=usage, response_wrapper_contains_duplicate_usage=(response.get('usage') is not None and
                        (response.get('raw_response') or {}).get('usage') is not None)))
    retained = [r for r in calls if r['response_retained']]
    with_usage = [r for r in calls if r['usage'] is not None]
    assert len(with_usage) <= len(attempts), 'More usage-bearing responses than HTTP attempts'
    cached = [r['usage']['cached_prompt_tokens'] for r in with_usage]
    by_model = {}
    for model in sorted({r['model'] or 'unreported' for r in retained}):
        group = [r for r in retained if (r['model'] or 'unreported') == model]
        known = [r for r in group if r['usage'] is not None]
        by_model[model] = dict(retained_responses=len(group), responses_with_usage=len(known),
            **{name: sum(r['usage'][name] for r in known) for name in ('prompt_tokens','completion_tokens','total_tokens')})
    case_latency = sorted(r['latency_s'] for r in values)
    response_ids = [r['response_id'] for r in calls if r['response_id'] is not None]
    duplicates = {key: n for key,n in Counter(response_ids).items() if n > 1}
    result = dict(run=str(run), records=len(values), case_errors=sum(bool(r.get('error')) for r in values),
        historical_execution_errors=historical_errors,
        recorded_model_operations=sum(r['model_calls'] for r in values),
        tool_calls=sum(r['tool_calls'] for r in values), http_requests=len(attempts),
        http_statuses=dict(Counter(str(a.get('http_status', 'unreported')) for a in attempts)),
        recorded_call_entries=len(calls), call_entries_without_response=len(calls)-len(retained),
        retained_responses=len(retained), responses_with_usage=len(with_usage),
        responses_without_usage=len(retained)-len(with_usage),
        http_attempts_without_retained_usage=len(attempts)-len(with_usage),
        duplicated_wrapper_usage_counted_once=sum(r['response_wrapper_contains_duplicate_usage'] for r in calls),
        duplicate_response_ids=duplicates,
        **{name: sum(r['usage'][name] for r in with_usage) for name in ('prompt_tokens','completion_tokens','total_tokens')},
        token_total_scope='Sum of retained, explicitly reported usage only; missing attempt usage is excluded, not inferred as zero.',
        all_attempt_token_totals={name: sum(r['usage'][name] for r in with_usage)
            for name in ('prompt_tokens','completion_tokens','total_tokens')}
            if len(with_usage)==len(attempts) and not duplicates else None,
        cache_usage_complete=all(v is not None for v in cached) and len(with_usage)==len(attempts),
        cached_prompt_tokens=sum(v for v in cached if v is not None) if all(v is not None for v in cached) and len(with_usage)==len(attempts) else None,
        case_latency_sum_s=sum(case_latency),
        median_case_latency_s=statistics.median(case_latency) if case_latency else None,
        p95_case_latency_s=case_latency[math.ceil(.95*len(case_latency))-1] if case_latency else None,
        http_latency_sum_s=sum(a.get('latency_s',0) for a in attempts),
        models=by_model, calls=calls,
        config_sha256=digest(run/'config.json'),results_sha256=digest(run/'results.jsonl'),
        http_journal_sha256=digest(run/'http_journal.jsonl'))
    return result, identifiers


def report(runs, output, pipeline=None):
    assert not output.exists()
    stages={};identifiers=[]
    for run in runs:
        stage, ids=stage_usage(run)
        assert str(run) not in stages
        stages[str(run)]=stage;identifiers.extend(ids)
    assert len(identifiers)==len(set(identifiers)), 'Selected inputs reuse an HTTP attempt; do not add original and derived/replayed runs'
    totals={key:sum(s[key] for s in stages.values()) for key in (
        'records','case_errors','historical_execution_errors','recorded_model_operations','tool_calls',
        'http_requests','recorded_call_entries','call_entries_without_response','retained_responses',
        'responses_with_usage','responses_without_usage','http_attempts_without_retained_usage',
        'duplicated_wrapper_usage_counted_once','prompt_tokens','completion_tokens','total_tokens')}
    result=dict(generated_utc=utc(),scope='Retained responses from completed source stages; no new inference.',
        stages=stages, totals=totals, actual_new_http_requests_for_this_report=0,
        all_attempt_token_totals={name: totals[name] for name in ('prompt_tokens','completion_tokens','total_tokens')}
            if all(s['all_attempt_token_totals'] is not None for s in stages.values()) else None,
        token_total_scope='The totals object sums known retained-response usage. All-attempt totals are null when usage is missing or response identities repeat.',
        input_response_cache_usage_complete=all(s['cache_usage_complete'] for s in stages.values()),
        gpu_internal_cost_usd=None, billed_api_cost_usd=None,
        astra_reference_tokens=None, astra_token_scope='Codex review tasks do not expose their internal API token/billing ledger.',
        code_sha256=digest(Path(__file__)),
        limits=['Prompt totals include server-reported multimodal input tokens; they are not a text-only token count.',
            'Missing cache details do not establish that inputs were uncached.',
            'Failed/retried HTTP attempts without retained usage remain in request counts; unknown tokens are not reported as zero.',
            'Recovered rows include prior failed execution responses once, while their rolled-up HTTP costs are not added twice.',
            'Derived pair/accounting/replay artifacts must not be added to their original HTTP source runs.',
            'Token counts do not establish dollar cost or GPU utilization.'])
    if pipeline is not None:
        receipt=read(pipeline/'pipeline_receipt.json')
        assert receipt['status']=='completed'
        assert totals['http_requests']==receipt['actual_new_http_requests']
        for name, expected in receipt['resources'].items():
            stage=stages[str(pipeline/name)]
            assert stage['http_requests']==expected['http_requests'] and stage['results_sha256']==expected['results_sha256']
        result.update(pipeline_receipt_sha256=digest(pipeline/'pipeline_receipt.json'),
            pipeline_wall_time_s=receipt['wall_time_s'],pipeline_wall_time_includes_allocation_handoff=True)
    save(output,result)
    print(totals)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--runs',nargs='+',type=Path);group.add_argument('--pipeline',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    runs=[a.pipeline/n for n in ('types','base_pairs','guard','units')] if a.pipeline else a.runs
    report(runs,a.output,a.pipeline)
