"""Compare source-synchronized identity guards on all accepted Qwen edges."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .evidence import SourceStore
from .native_merge_guard_v8 import PAIR_RUN, LEDGER, TYPES, CAPTURE, RUNS, accepted_pairs, veto
from .prepare import digest
from .short_review import decide
from .synchronized_pair_evidence import support, evidence, prompt
from .trajectory_pair_holdout_setup import read, save
from .trajectory_pair_holdout_review import rows
from .trajectory_pair_route import options
from .transport import MeteredClient

DATA = Path('traffic_analysis/traffic_review_data/synchronized_merge_guard_v8')
REPORT = RUNS / 'synchronized_merge_guard_report_v8.json'
BACKENDS = ('qwen', 'jev')


def complete_reviews(raw):
    manifest = read(DATA / 'inputs.json')
    indexed = {r['pair_id']: r for r in raw}
    assert len(indexed) == len(raw) and set(indexed) == {c['pair_id'] for c in manifest['cases']}
    complete = list(raw)
    for item in manifest['unsupported_pairs']:
        complete.append(dict(pair_id=item['pair_id'], event_a=item['event_a'], event_b=item['event_b'],
            prediction='unknown', prediction_is_validated=False, decision_origin='no_shared_source_support',
            unsupported_source_evidence=item['support'], evidence=[], calls=[], http_attempts=[], tool_trace=[],
            model_calls=0, tool_calls=0, http_requests=0, latency_s=0))
    assert len(complete) == manifest['selected_pairs']
    return sorted(complete, key=lambda r: r['pair_id'])


def prepare():
    from .native_merge_guard_v8 import verify as verify_previous
    verify_previous()
    assert not DATA.exists()
    store = SourceStore(CAPTURE / 'review')
    graph, original = read(LEDGER / 'identity_graph.json'), rows(PAIR_RUN / 'results.jsonl')
    selected = accepted_pairs(graph)
    cases, unsupported = [], []
    for row in original:
        if row['pair_id'] not in selected:
            continue
        pair = {key: row[key] for key in ('pair_id', 'event_a', 'event_b')}
        binding = support(store, pair)
        if not binding['supported']:
            unsupported.append(dict(pair, support=binding))
            continue
        images = evidence(store, pair, DATA / 'evidence' / pair['pair_id'], binding)
        events = [{key: store.events[pair[event]][key] for key in ('event_id', 'session', 'session_time_s', 'target_xy')}
                  for event in ('event_a', 'event_b')]
        cases.append(dict(pair, case_id=pair['pair_id'], support=binding, events=events, evidence=images))
    code = Path(__file__).parent.parent
    files = [Path(__file__)] + [Path(__file__).with_name(name) for name in (
        'synchronized_pair_evidence.py', 'synchronized_merge_guard_report_v8.py', 'native_merge_guard_v8.py',
        'trajectory_pair_route.py', 'short_review.py', 'evidence.py', 'transport.py', 'prepare.py',
        'pair_accounting.py', 'export.py')] + [code / 'qwen_client.py']
    hashes = {str(path.relative_to(code)): digest(path) for path in files}
    save(DATA / 'inputs.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        source_data=str(CAPTURE / 'review'), source_manifest_sha256=digest(CAPTURE / 'review/source_events.json'),
        track_bank_sha256=store.track_bank_sha256, selected_pairs=len(selected), cases=cases,
        unsupported_pairs=unsupported, reference_labels_loaded=False, code_sha256=hashes))
    stubs = [dict(pair_id=c['pair_id'], event_a=c['event_a'], event_b=c['event_b'], prediction='same_unit',
        evidence=[], calls=[], http_attempts=[], tool_trace=[], model_calls=0, tool_calls=0, http_requests=0, latency_s=0) for c in cases]
    available = complete_reviews(stubs)
    veto(store.events, graph, original, available)
    all_unknown = [dict(r, prediction='unknown') for r in available]
    assert all(k == v for k, v in veto(store.events, graph, original, all_unknown)[1]['canonical'].items())
    protected = [PAIR_RUN / 'results.jsonl', PAIR_RUN / 'http_journal.jsonl', LEDGER / 'identity_graph.json',
        TYPES / 'results.jsonl', RUNS / 'native_merge_guard_report_v8.json', RUNS / 'native_merge_guard_integrity_v8.json']
    save(DATA / 'plan.json', dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='posthoc_development_synchronized_track_evidence_veto',
        selected_pairs=len(selected), routed_pairs=len(cases), unsupported_pairs=len(unsupported),
        backends=list(BACKENDS), planned_new_http_operations=len(cases) * len(BACKENDS),
        rule='Review every accepted parent edge with two anchor frames and two simultaneous native pair crops when both automatic tracks have common support. Choose common times by the greatest minimum visible proposal-box area, separated by at least 0.199 s. Unsupported pairs abstain without inference. Retain a parent positive only after error-free same_unit; suppress previously rejected positives; never add links.',
        source_manifest_sha256=digest(CAPTURE / 'review/source_events.json'), inputs_sha256=digest(DATA / 'inputs.json'),
        primary_type_backend='existing_JEV_short', prior_results_and_reference_known=True,
        guard_answers_seen_before_freeze=False, candidate_receives_reference_labels=False,
        independent_prospective_acceptance=False,
        acceptance='Fewer missed plus extra units than the original source baseline, no increase in missed units, and no known false merge components. Score unsupported-pair abstentions and retained genuine duplicate groups explicitly.',
        no_shared_support_action='unknown_and_withhold_merge', new_gemma_requests_planned=0, new_astra_tasks_planned=0,
        code_sha256=hashes, protected_sha256={str(p): digest(p) for p in protected}))
    for path in files:
        target = DATA / 'source' / path.relative_to(code)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    print(json.dumps({'selected':len(selected),'routed':len(cases),'unsupported':len(unsupported),'planned_requests':2*len(cases)}))


def verify():
    from .native_merge_guard_v8 import verify as verify_previous
    verify_previous()
    plan = read(DATA / 'plan.json')
    assert digest(DATA / 'inputs.json') == plan['inputs_sha256']
    code = Path(__file__).parent.parent
    for name, sha in plan['code_sha256'].items():
        assert digest(code / name) == digest(DATA / 'source' / name) == sha
    for name, sha in plan['protected_sha256'].items():
        assert digest(Path(name)) == sha
    return plan


def run(backend):
    plan = verify()
    manifest = read(DATA / 'inputs.json')
    output = RUNS / f'synchronized_merge_guard_{backend}_v8'
    assert not output.exists(), 'Preserve any prior attempt'
    save(output / 'config.json', dict(backend=backend, mode='synchronized_native_pair_guard',
        source_manifest_sha256=manifest['source_manifest_sha256'], track_bank_sha256=manifest['track_bank_sha256'],
        requested_case_ids=[c['case_id'] for c in manifest['cases']], manifest_sha256=digest(DATA / 'inputs.json'),
        plan_sha256=digest(DATA / 'plan.json'), code_sha256=plan['code_sha256']))
    for relative in plan['code_sha256']:
        target = output / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((DATA / 'source' / relative).read_bytes())
    client = MeteredClient(qwen=True, timeout=300, audit_file=output / 'http_journal.jsonl')
    with (output / 'results.jsonl').open('x') as stream:
        for case in manifest['cases']:
            start = time.perf_counter()
            before = len(client.http_attempts)
            row = {key: case[key] for key in ('case_id', 'pair_id', 'event_a', 'event_b')}
            row.update(backend=backend, prediction=None, prediction_is_validated=False,
                started_utc=datetime.now(timezone.utc).isoformat(), model_calls=0, tool_calls=1,
                tool_trace=[dict(action='retrieve_simultaneous_track_proposals', support=case['support'], identity_verified=False)],
                evidence=[dict(frame, id=f'v{i}') for i, frame in enumerate(case['evidence'])], calls=[])
            try:
                assert all(digest(Path(f['path'])) == f['sha256'] for f in row['evidence'])
                choices = options(case['pair_id'])
                text = prompt(case, choices)
                row['model_calls'] = 1
                label, response = decide(client, backend, text, [f['path'] for f in row['evidence']], choices)
                row.update(prediction=label, calls=[dict(prompt=text, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    options=choices, visible_ids=[f['id'] for f in row['evidence']], response=response)])
            except Exception as error:
                row['error'] = f'{type(error).__name__}: {error}'
            row.update(http_attempts=client.http_attempts[before:], http_requests=len(client.http_attempts) - before,
                latency_s=time.perf_counter() - start, completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            print(json.dumps({k:row.get(k) for k in ('pair_id','prediction','http_requests','error')}), flush=True)
            if row.get('error'):
                raise SystemExit('Recorded model error; inspect before continuing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--backend', choices=BACKENDS)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        if not args.backend:
            parser.error('Select a backend')
        run(args.backend)
