"""Freeze the selected policy on reserved clips before any new Astra references."""
import json
from datetime import datetime, timezone
from pathlib import Path

from .astra_reference import prepare as prepare_reference
from .prepare import digest


def main():
    data=Path('traffic_analysis/traffic_review_data')
    output=data/'astra_confirmation_v2'
    if output.exists():raise ValueError('Confirmation is frozen; preserve it')
    selection=data/'body_holdout_v2/selection.json'
    selected=json.loads(selection.read_text())
    clip_ids={c['clip_id'] for c in selected['clips']}
    source=json.loads((data/'source_events.json').read_text())
    events={e['event_id']:e for e in source['events']}
    workload=data/'workloads/queue_v1'
    original=json.loads((workload/'inputs.json').read_text())
    cases=[c for c in original['cases'] if c['task']=='vehicle_class' and events[c['event_id']]['clip_id'] in clip_ids]
    all_pairs=json.loads((workload/'pairs/inputs.json').read_text())
    pairs=[p for p in all_pairs['pairs'] if any(events[p[k]]['clip_id'] in clip_ids for k in ('event_a','event_b'))]
    output.mkdir(parents=True);(output/'pairs').mkdir()
    base={k:v for k,v in original.items() if k!='cases'}
    base.update(dataset_id='selected_policy_confirmation_v2',benchmark_kind='heldout_astra_model_reference')
    inputs=output/'candidate_inputs.json';pair_inputs=output/'pairs/inputs.json'
    inputs.write_text(json.dumps(dict(base,cases=cases),indent=2)+'\n')
    pair_inputs.write_text(json.dumps(dict(base,pairs=pairs),indent=2)+'\n')
    queue=json.loads((data/'review_queue.json').read_text())['queue']
    queued={c['event_id'] for c in cases}
    code=Path(__file__).parent
    snapshot=output/'source';snapshot.mkdir()
    hashes={}
    for name in ('confirmation_prepare.py','candidate_run.py','verify_pairs.py','short_review.py',
                 'pair_review.py','timeline.py','evidence.py','transport.py','pair_accounting.py',
                 'fuse_validated_candidates.py','export.py','protocol.py','astra_reference.py'):
        (snapshot/name).write_bytes((code/name).read_bytes());hashes[name]=digest(snapshot/name)
    policy={'frozen_utc':datetime.now(timezone.utc).isoformat(),
        'selection_manifest_sha256':digest(selection),'source_manifest_sha256':digest(data/'source_events.json'),
        'authorization':'User requested direct verification with Astra quota, without human review.',
        'reference_kind':'model_reference_not_human_gold','reference_model':'gpt-6.2-astra',
        'selected_clips':sorted(clip_ids),'selected_type_backend':'gemma',
        'candidate_input_sha256':digest(inputs),'pair_input_sha256':digest(pair_inputs),
        'type_cases':len(cases),'already_definite_events':sum(q['event_id'] in queued and q['baseline_class_was_definite'] for q in queue),
        'pair_candidates':len(pairs),'code_sha256':hashes,
        'type_policy':'Unchanged short prompt and four initial source frames, selected after the first comparison.',
        'pair_policy':'Gemma timeline proposal; every same_unit is checked on event-bound frames; disagreement unknown; reject contradictory components.',
        'recovery_policy':'No additional motion candidates, body gates or detector-based additions: development experiments are excluded.',
        'reference_protocol':'Enumerate full clips before seeing source anchors; later associate anchors without candidate answers.',
        'acceptance':'Report missed/extra physical units, wrong merges, lane/time and class groups separately. Do not tune on these references.',
        'split_limit':'New clips of the same camera/session, with source-context retrieval across adjacent file boundaries. Not an independent camera or day.',
        'original_32_evaluated':False,'absolute_speed_validated':False}
    (output/'frozen_policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    # Only after policy and manifests are persisted do we decode new visual
    # reference evidence. No candidate/reference results are loaded above.
    reference=prepare_reference(selection,output)
    print(json.dumps({'clips':policy['selected_clips'],'type_cases':len(cases),
                      'already_definite':policy['already_definite_events'],'pairs':len(pairs),
                      'reference_packets':len(reference['clips'])}))


if __name__=='__main__':main()
