"""Matched Qwen/JEV type and timeline comparison on the already evaluated v8 sample."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .candidate_run import review as short_review
from .evidence import SourceStore
from .prepare import digest
from .short_review import decide, timeline_prompt
from .timeline import TimelineEvidence
from .transport import MeteredClient
from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, read, save
from .recover_pair_quota import verify as verify_recovery

DATA = Path('traffic_analysis/traffic_review_data/local_type_compare_v8')
RUNS = Path('traffic_analysis/traffic_review_runs')
INPUT = PACKAGE / 'candidate_inputs.json'
BACKENDS = ('qwen', 'jev')
CONDITIONS = ('short', 'timeline')


def prepare():
    if DATA.exists():
        raise ValueError('Preserve the comparison plan')
    verify_recovery()
    inputs = read(INPUT)
    assert len(inputs['cases']) == 77 and all(c['task'] == 'vehicle_class' for c in inputs['cases'])
    base = read(RUNS / 'trajectory_holdout_gemma_v8/config.json')
    assert base['manifest_sha256'] == digest(INPUT)
    code = Path(__file__).parent.parent
    hashes = dict(base['code_sha256'])
    hashes['traffic_review/local_type_compare_v8.py'] = digest(Path(__file__))
    for name, sha in hashes.items():
        assert digest(code / name) == sha
    protected = [PACKAGE / 'frozen_policy.json', INPUT, PACKAGE / 'pairs/inputs.json',
        PACKAGE / 'live_v8/astra_reference.json', PACKAGE / 'live_v8/astra_associations.json',
        RUNS / 'trajectory_holdout_gemma_v8/results.jsonl',
        RUNS / 'trajectory_holdout_pairs_v8/results.jsonl', RUNS / 'trajectory_holdout_pairs_v8/http_journal.jsonl',
        RUNS / 'trajectory_holdout_point_v8/results.jsonl',
        RUNS / 'trajectory_pair_holdout_partial_report_v8.json']
    plan = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='posthoc_backend_and_tool_comparison_on_existing_v8_source',
        prior_gemma_and_astra_results_known_to_designer=True,
        independent_prospective_policy_acceptance=False,
        candidate_requests_receive_reference_labels=False, original_v8_policy_changed=False,
        inputs=str(INPUT), input_sha256=digest(INPUT), source_data=inputs['source_data'],
        source_manifest_sha256=inputs['source_manifest_sha256'],
        requested_case_ids=[c['case_id'] for c in inputs['cases']], backends=list(BACKENDS),
        conditions=list(CONDITIONS), planned_new_model_operations=308,
        short_condition='Exact existing four images, short prompt, choice order and transport.',
        timeline_condition='Existing TimelineEvidence and timeline_prompt: twelve chronological original frames in four three-panel images; same options, no new prompt tuning.',
        selection='All 77 existing v8 type requests, including already-definite high-risk events; no reference-label filtering.',
        evaluation='Astra model-reference agreement by passenger car/truck/unknown and prior definite/uncertain groups; paired corrections/regressions; request and latency costs. No count-policy claim.',
        future_selection_is_development_only=True, automatic_updates_permitted=False,
        frozen_artifact_sha256={str(p): digest(p) for p in protected}, code_sha256=hashes)
    save(DATA / 'plan.json', plan)
    for name in hashes:
        target = DATA / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((code / name).read_bytes())
    print(json.dumps({'planned_operations': 308, 'cases': 77, 'conditions': list(CONDITIONS)}))


def verify():
    plan = read(DATA / 'plan.json')
    code = Path(__file__).parent.parent
    for name, sha in plan['code_sha256'].items():
        assert digest(code / name) == digest(DATA / 'source' / name) == sha, name
    for path, sha in plan['frozen_artifact_sha256'].items():
        assert digest(Path(path)) == sha, path
    assert digest(INPUT) == plan['input_sha256']
    return plan


def timeline_review(client, backend, store, case, output):
    started, before = time.perf_counter(), len(client.http_attempts)
    row = {k: case[k] for k in ('case_id', 'event_id', 'task')}
    row.update(backend=backend, mode='timeline_type', prediction=None, prediction_is_validated=False,
        same_vehicle_event_id=None, model_calls=0, tool_calls=0, calls=[], evidence=[], tool_trace=[])
    evidence = None
    try:
        evidence = TimelineEvidence(store, case['event_id'], output, case, allow_video=True)
        evidence.timeline()
        prompt = timeline_prompt(evidence, case['options'], 'vehicle_class')
        row['model_calls'] = 1
        label, response = decide(client, backend, prompt, evidence.paths(), case['options'])
        row.update(prediction=label, calls=[dict(prompt=prompt,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), options=case['options'],
            response=response, visible_ids=list(evidence.visible))])
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'
    if evidence:
        row.update(evidence=list(evidence.items.values()), tool_trace=evidence.trace,
            tool_calls=len(evidence.trace), candidate_events={k: e['event_id'] for k, e in evidence.neighbour_aliases.items()})
    row.update(http_attempts=client.http_attempts[before:], http_requests=len(client.http_attempts) - before,
        latency_s=time.perf_counter() - started, completed_utc=datetime.now(timezone.utc).isoformat())
    return row


def run(backend, condition, resume=False):
    plan = verify()
    manifest = read(INPUT)
    allowed = ('case_id', 'event_id', 'task', 'images', 'image_sha256', 'frame_times_s', 'frame_sources', 'short_prompt', 'options')
    cases = [{k: c[k] for k in allowed if k in c} for c in manifest['cases']]
    store = SourceStore(manifest['source_data'])
    assert digest(store.data_dir / 'source_events.json') == plan['source_manifest_sha256']
    output = RUNS / f'local_type_{backend}_{condition}_v8'
    config = dict(dataset_id='local_type_compare_v8', benchmark_kind=plan['scope'], backend=backend,
        mode=condition + '_type', requested_case_ids=plan['requested_case_ids'],
        manifest_sha256=plan['input_sha256'], comparison_plan_sha256=digest(DATA / 'plan.json'),
        source_manifest_sha256=plan['source_manifest_sha256'], track_bank_sha256=store.track_bank_sha256,
        type_labels=sorted(cases[0]['options']), code_sha256=plan['code_sha256'],
        candidate_outputs_are_reference_blind=True, independently_preselected_pipeline=False)
    config_path = output / 'config.json'
    if config_path.exists():
        if not resume or read(config_path) != config:
            raise ValueError('Require exact resume; preserve previous runs')
    else:
        save(config_path, config)
        for name in config['code_sha256']:
            target = output / 'source' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((DATA / 'source' / name).read_bytes())
    result = output / 'results.jsonl'
    previous = [json.loads(s) for s in result.read_text().splitlines()] if result.exists() else []
    done = {r['case_id'] for r in previous}
    assert len(done) == len(previous) and done <= set(plan['requested_case_ids'])
    assert not any(r.get('error') for r in previous), 'Preserve failed executions before recovery'
    client = MeteredClient(qwen=True, timeout=300, audit_file=output / 'http_journal.jsonl')
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:
                continue
            row = (short_review if condition == 'short' else timeline_review)(
                client, backend, store, case, output / 'evidence' / case['case_id'])
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            done.add(case['case_id'])
            print(json.dumps({'backend': backend, 'condition': condition, 'completed': len(done),
                              'http_requests': row['http_requests'], 'error': row.get('error')}), flush=True)
            if row.get('error'):
                raise SystemExit('Recorded model failure; inspect before further work')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--backend', choices=BACKENDS)
    parser.add_argument('--condition', choices=CONDITIONS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        if not args.backend or not args.condition:
            parser.error('Run requires backend and condition')
        run(args.backend, args.condition, args.resume)
