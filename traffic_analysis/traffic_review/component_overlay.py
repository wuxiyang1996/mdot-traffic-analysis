"""Combine saved whole-unit suggestions with all prior type-call accounting."""
import json
from pathlib import Path

from .fuse_validated_candidates import fuse
from .prepare import digest
from .type_taxonomy import EXTENDED_OPTIONS


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def build(base, component, pair_run, pair_ledger, data, output):
    before=read(base/'config.json');after=read(component/'config.json')
    for key in ('source_manifest_sha256','track_bank_sha256'):
        if before[key]!=after[key]:raise ValueError('Whole-unit and baseline sources disagree')
    if after['pair_graph_sha256']!=digest(pair_ledger/'identity_graph.json'):raise ValueError('Grouping changed')
    primary=[r for r in rows(base/'results.jsonl') if r['task']=='vehicle_class']
    extra=rows(component/'results.jsonl')
    if len(extra)!=len(after['requested_case_ids']) or any(r.get('error') for r in extra):
        raise ValueError('Require complete whole-unit review')
    by_event={r['event_id']:r for r in extra};found=set();combined=[]
    for row in primary:
        update=by_event.get(row['event_id'])
        if update is None:combined.append(row);continue
        found.add(row['event_id']);images={f['sha256']:f for f in row['evidence']+update['evidence']}
        merged=dict(row,prediction=update['prediction'],decision_origin='whole_unit_model_suggestion',
                    stages={'initial_event_type':row,'whole_unit_type':update},evidence=list(images.values()),
                    calls=row['calls']+update['calls'],tool_trace=row.get('tool_trace',[])+update.get('tool_trace',[]),
                    http_attempts=row['http_attempts']+update['http_attempts'],
                    component_members=update['component_members'],component_backend=after['backend'])
        for key in ('model_calls','http_requests','tool_calls','latency_s'):merged[key]=row[key]+update[key]
        merged['latency_note']='Sum of retained stage durations; not a new measured end-to-end run.'
        combined.append(merged)
    # Some groups start at a previously unqueued, automatically definite event.
    # Its new whole-unit call is real; no synthetic initial model call is added.
    combined.extend(row for row in extra if row['event_id'] not in found)
    ids=[r['case_id'] for r in combined]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate assembled type records')
    derived=output/'type_stages'
    config=dict(before,type_labels=list(EXTENDED_OPTIONS),mode='event_type_then_whole_unit_type',benchmark_kind='development_reuse',
                requested_case_ids=ids,
                stage_backends={'initial':before['backend'],'whole_unit':after['backend']},
                source_results_sha256={str(base):digest(base/'results.jsonl'),str(component):digest(component/'results.jsonl')},
                derivation_code_sha256=digest(Path(__file__)),
                policy_selection='development_assembly_after_seeing_this_sample_not_heldout')
    derived.mkdir(parents=True,exist_ok=True)
    serialized=json.dumps(config,indent=2)+'\n'
    if (derived/'config.json').exists() and (derived/'config.json').read_text()!=serialized:raise ValueError('Preserve old assembly')
    (derived/'config.json').write_text(serialized)
    (derived/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined))
    payload_file=output/'dashboard_review.json'
    if not payload_file.exists():
        payload=fuse(derived,pair_run,pair_ledger,output,data_dir=data)
        lookup={e['event_id']:e for e in payload['events']}
        for event in payload['events']:
            scenario=event['scenario'];root=scenario['canonical_event_id']
            scenario['canonical_vehicle_class']=lookup[root]['scenario']['vehicle_class']
            if root in by_event:scenario['class_identity_binding']='whole_unit_model_suggestion_unvalidated'
        payload['whole_unit_review']={'source_run':str(component),'source_results_sha256':digest(component/'results.jsonl'),
            'selected_components':len(extra),'count_policy_changed':False,'independent_validation':False,
            'assembly_code_sha256':digest(Path(__file__))}
        payload_file.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
        (output/'source/component_overlay.py').write_bytes(Path(__file__).read_bytes())
    else:
        payload=read(payload_file)
        if payload['whole_unit_review']['assembly_code_sha256']!=digest(Path(__file__)):raise ValueError('Preserve prior overlay')
    return payload
