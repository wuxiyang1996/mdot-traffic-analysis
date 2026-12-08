"""Canonicalize explicit same-unit relations without asking a model which ID wins."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .evidence import SourceStore
from .export import export
from .prepare import digest


def components(events,pairs):
    parent={key:key for key in events}
    def find(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]];key=parent[key]
        return key
    positive,negative,issues=[],[],{}
    seen=set()
    for pair in pairs:
        key=pair['pair_id'];a,b=pair['event_a'],pair['event_b']
        if key in seen: raise ValueError('Repeated pair decision')
        seen.add(key)
        if pair.get('error'):continue
        if a==b or a not in events or b not in events:
            issues[key]='invalid_pair_identity';continue
        if events[a]['session']!=events[b]['session']:
            issues[key]='cross_session_pair';continue
        if abs(events[a]['session_time_s']-events[b]['session_time_s'])>3.001:
            issues[key]='outside_pair_evidence_window';continue
        choice=pair['prediction']
        if choice=='same_unit':
            parent[find(a)]=find(b);positive.append(pair)
        elif choice in ('different_units','not_two_vehicles'):negative.append(pair)
        elif choice!='unknown':raise ValueError('Invalid physical-unit relation')
    groups=defaultdict(list)
    for pair in positive:
        for event in (pair['event_a'],pair['event_b']):
            if event not in groups[find(event)]:groups[find(event)].append(event)
    rejected=defaultdict(list)
    for pair in negative:
        if find(pair['event_a'])==find(pair['event_b']):
            rejected[find(pair['event_a'])].append('contradictory_pair:'+pair['pair_id'])
    for key,members in groups.items():
        times=[events[x]['session_time_s'] for x in members]
        if max(times)-min(times)>3.001:rejected[key].append('component_exceeds_three_second_review_window')
    canonical={key:key for key in events}
    accepted=[]
    for key,members in groups.items():
        if key in rejected:continue
        root=min(members,key=lambda x:(events[x]['session_time_s'],x))
        for identity in members:canonical[identity]=root
        support=[p['pair_id'] for p in positive if find(p['event_a'])==key]
        accepted.append({'canonical_event_id':root,'members':sorted(members),'supporting_pair_ids':support})
    return {'canonical':canonical,'components':accepted,'pair_issues':issues,
        'rejected_components':[{'members':sorted(groups[key]),'reasons':reasons} for key,reasons in rejected.items()],
        'semantics':'Positive pair equivalence, with deterministic earliest-event representatives; all predictions remain unvalidated.'}


def build(run,store,output):
    config=json.loads((run/'config.json').read_text())
    if config['source_manifest_sha256']!=digest(store.data_dir/'source_events.json') or config['track_bank_sha256']!=store.track_bank_sha256:
        raise ValueError('Pair results refer to stale source evidence')
    pairs=[json.loads(line) for line in (run/'results.jsonl').read_text().splitlines()]
    if set(p['pair_id'] for p in pairs)-set(config['requested_pair_ids']):raise ValueError('Unexpected pair results')
    graph=components(store.events,pairs)
    pair_by_id={p['pair_id']:p for p in pairs}
    rows=[]
    for component in graph['components']:
        root=component['canonical_event_id']
        evidence={}
        for pair_id in component['supporting_pair_ids']:
            for frame in pair_by_id[pair_id].get('evidence',[]):evidence[frame['sha256']]=frame
        for identity in component['members']:
            rows.append({'case_id':'pair_identity_'+identity.replace(':','_'),'event_id':identity,'task':'event_validity',
                'prediction':'independent_vehicle' if identity==root else 'duplicate',
                'same_vehicle_event_id':None if identity==root else root,'prediction_is_validated':False,
                'decision_origin':'derived_equivalence_component_representative_not_a_model_front_crossing_claim',
                'supporting_pair_ids':component['supporting_pair_ids'],'model_calls':0,'tool_calls':0,
                'evidence':list(evidence.values()),'candidate_events':{f'component_{i}':key for i,key in enumerate(component['members'])},
                'latency_s':0})
    output.mkdir(parents=True,exist_ok=True)
    derived_config={'dataset_id':config['dataset_id'],'benchmark_kind':'historical_pair_development',
        'backend':config['backend'],'mode':'pair_equivalence','requested_case_ids':[r['case_id'] for r in rows],
        'source_manifest_sha256':config['source_manifest_sha256'],'track_bank_sha256':config['track_bank_sha256'],
        'source_pair_run':str(run),'pair_results_sha256':digest(run/'results.jsonl'),
        'derivation_code_sha256':digest(Path(__file__))}
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=derived_config:
        raise ValueError('Preserve the prior derived output; select a new directory')
    (output/'config.json').write_text(json.dumps(derived_config,indent=2)+'\n')
    (output/'results.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (output/'identity_graph.json').write_text(json.dumps(graph,indent=2)+'\n')
    payload=export(output,store,store.data_dir/'geometry_audit.json',output/'dashboard_review.json')
    payload['pair_review']={'source_run':str(run),'requested_pairs':len(config['requested_pair_ids']),
        'completed_pairs':len(pairs),'logical_model_operations':sum(p.get('model_calls',0) for p in pairs),
        'http_requests':sum(p.get('http_requests',0) for p in pairs),'tool_calls':sum(p.get('tool_calls',0) for p in pairs),
        'accepted_structural_components':len(graph['components']),'rejected_components':graph['rejected_components'],
        'identity_verified':False,'count_representative_rule':'earliest source event; not a newly verified front-crossing time'}
    for event in payload['events']:
        if any(event['event_id'] in c['members'] for c in graph['components']):
            event['scenario']['class_identity_binding']='requires_whole_unit_type_review'
            event['scenario']['crossing_time_status']='source_representative_time_not_independently_verified'
    (output/'dashboard_review.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    return payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    a=p.parse_args();r=build(a.run,SourceStore(a.data_dir),a.output)
    print(json.dumps(r['pair_review'],indent=2))
