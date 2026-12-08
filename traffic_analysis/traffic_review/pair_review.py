"""Separate physical-unit equivalence from choosing a counted representative."""
import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .accounting_audit import reference_units
from .evidence import SourceStore
from .prepare import digest
from .short_review import decide
from .timeline import TimelineEvidence
from .transport import MeteredClient

OPTIONS = {
    'same_unit':'Both marked events refer to parts of the SAME physical traffic unit, including a truck and its trailer/cargo.',
    'different_units':'Both events refer to physical vehicles, and they are DIFFERENT independently moving traffic units.',
    'not_two_vehicles':'At least one marked event has no physical vehicle at its event position/time, for example a road reflection.',
    'unknown':'The visible sequence is insufficient to establish whether the events refer to the same physical unit.'}


def prepare(data,output):
    if (output/'inputs.json').exists(): raise ValueError('Pair benchmark is already frozen')
    store=SourceStore(data)
    dev=json.loads((data/'benchmark_v1/inputs.json').read_text())
    references=json.loads((data/'historical_references.json').read_text())
    units,false=reference_units(references)
    candidates={}
    for case in dev['cases']:
        if case['task']!='event_validity': continue
        a=case['event_id']
        for b in store.events[a]['nearby_event_ids'][:6]:
            key=tuple(sorted((a,b)))
            if key in candidates: continue
            if a in false or b in false: label='not_two_vehicles'
            elif a in units and b in units: label='same_unit' if units[a]==units[b] else 'different_units'
            else: continue
            candidates[key]={'event_a':a,'event_b':b,'reference':label}
    pairs,labels=[],{}
    for group,count in [('same_unit',8),('different_units',8),('not_two_vehicles',4)]:
        eligible=sorted((x for x in candidates.values() if x['reference']==group),
            key=lambda x:hashlib.sha256('|'.join(sorted((x['event_a'],x['event_b']))).encode()).hexdigest())
        if len(eligible)<count: raise ValueError('Insufficient labeled development pair controls')
        for item in eligible[:count]:
            identity='pair_'+hashlib.sha256('|'.join(sorted((item['event_a'],item['event_b']))).encode()).hexdigest()[:12]
            pairs.append({'pair_id':identity,'event_a':item['event_a'],'event_b':item['event_b']})
            labels[identity]={'reference_label':group,'reference_kind':'historical_unit_links_not_independent_gold'}
    pairs.sort(key=lambda x:x['pair_id'])
    output.mkdir(parents=True,exist_ok=True)
    manifest={'dataset_id':'physical_unit_pairs_development_v1','benchmark_kind':'balanced_development',
        'source_data':str(data),'source_manifest_sha256':digest(data/'source_events.json'),
        'selection':'8 same-unit, 8 different-unit and 4 false-trigger pairs sampled by stable hash from automatic nearby candidates of the prior development events.',
        'pairs':pairs}
    (output/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
    return manifest


def pair_prompt(evidence,alias,view='timeline'):
    a,b=evidence.event,evidence.neighbour_aliases[alias]
    def description(name,event,color):
        return f"{name}: {color} fixed cross, session t={event['session_time_s']:.3f}s, original frame position {event['target_xy']}."
    presentation=('Inspect twelve chronological original video frames arranged as four images, three panels TOP TO BOTTOM per image. '
        if view=='timeline' else
        'Inspect four source-derived images in chronological order. Each is headed EVENT A or EVENT B and ANCHOR or CONTEXT. '
        'First identify the physical object at the cross in the ANCHOR image for each event. The corresponding CONTEXT image is a nearby earlier view of that event. '
        'Each image marks only its own event; do not substitute a vehicle passing that road position at a different time. ')
    return (presentation+
        'Near traffic moves down and right. Identify what passes each marked road position AT THAT EVENT\'S OWN TIME, then follow its body and motion through the sequence. '
        'The two crosses are fixed road positions, not tracked objects.\n'+description('Event A',a,'YELLOW')+'\n'+description('Event B',b,'CYAN')+'\n'
        'Decide whether the two events refer to the same physical traffic unit. A tractor and its trailer, or a car carrier and its carried cars, are one unit. '
        'Two following or adjacent vehicles remain different units, even with similar lights. Mere closeness in time or lane is insufficient. '
        'This question does not ask which event should be counted first. Use unknown if identity cannot be established.\n')


def ordered_options(pair_id):
    keys=list(OPTIONS)
    shift=int(pair_id[-2:],16)%len(keys)
    keys=keys[shift:]+keys[:shift]
    return {key:OPTIONS[key] for key in keys}


def run(args):
    manifest=json.loads((args.data/'inputs.json').read_text())
    pairs=[p for p in manifest['pairs'] if not args.pair_id or p['pair_id'] in args.pair_id]
    ids=[p['pair_id'] for p in pairs]
    if not ids or args.pair_id and set(args.pair_id)-set(ids): raise ValueError('Invalid pair selection')
    store=SourceStore(manifest['source_data'])
    if digest(store.data_dir/'source_events.json')!=manifest['source_manifest_sha256']: raise ValueError('Pair source ledger changed')
    client=MeteredClient(access_file=args.access_file,qwen=args.backend!='gemma',timeout=300)
    directory=Path(__file__).parent
    config={'dataset_id':manifest['dataset_id'],'backend':args.backend,'view':args.view,'requested_pair_ids':ids,
        'manifest_sha256':digest(args.data/'inputs.json'),'source_manifest_sha256':manifest['source_manifest_sha256'],
        'track_bank_sha256':store.track_bank_sha256,'code_sha256':{name:digest(directory/name) for name in
            ('pair_review.py','timeline.py','evidence.py','short_review.py','transport.py')}}
    args.output.mkdir(parents=True,exist_ok=True)
    cf=args.output/'config.json'
    if cf.exists():
        if not args.resume or json.loads(cf.read_text())!=config: raise ValueError('Existing pair run differs or resume was not requested')
    else: cf.write_text(json.dumps(config,indent=2)+'\n')
    results=args.output/'results.jsonl'
    done={json.loads(x)['pair_id'] for x in results.read_text().splitlines()} if results.exists() else set()
    with results.open('a') as stream:
        for pair in pairs:
            if pair['pair_id'] in done: continue
            started=time.perf_counter();before=len(client.http_attempts);evidence=None
            row=dict(pair,backend=args.backend,prediction=None,model_calls=0,tool_calls=0,prediction_is_validated=False)
            try:
                evidence=TimelineEvidence(store,pair['event_a'],args.output/'evidence'/pair['pair_id'],
                    {'images':[],'image_sha256':[],'frame_times_s':[]})
                alias=next(key for key,event in evidence.neighbour_aliases.items() if event['event_id']==pair['event_b'])
                if args.view=='anchors':evidence.pair_anchors(alias)
                else:evidence.timeline(alias)
                options=ordered_options(pair['pair_id'])
                prompt=pair_prompt(evidence,alias,args.view)+'\n'.join(f'{k}: {v}' for k,v in options.items())
                row['model_calls']=1
                label,response=decide(client,args.backend,prompt,evidence.paths(),options)
                row.update(prediction=label,response=response,options=options,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            except Exception as error: row['error']=f'{type(error).__name__}: {error}'
            if evidence: row.update(evidence=list(evidence.items.values()),tool_trace=evidence.trace,tool_calls=len(evidence.trace))
            row.update(http_attempts=client.http_attempts[before:],http_requests=len(client.http_attempts)-before,
                latency_s=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('pair_id','prediction','model_calls','http_requests','tool_calls','error')}),flush=True)
            if row.get('error'): raise SystemExit(1)


def score(data,run):
    labels=json.loads((data/'labels.json').read_text())
    config=json.loads((run/'config.json').read_text())
    results=[json.loads(line) for line in (run/'results.jsonl').read_text().splitlines()]
    found={r['pair_id']:r for r in results}
    ids=config['requested_pair_ids']
    if len(found)!=len(results) or set(found)-set(ids): raise ValueError('Duplicate or unexpected pair results')
    groups={}
    for label in ('same_unit','different_units','not_two_vehicles'):
        keys=[key for key in ids if labels[key]['reference_label']==label]
        groups[label]={'n':len(keys),'correct':sum(key in found and not found[key].get('error') and found[key]['prediction']==label for key in keys),
            'predictions':dict(Counter(found.get(key,{}).get('prediction','MISSING_OR_ERROR') for key in keys))}
    result={'backend':config['backend'],'requested':len(ids),'completed':len(results),'errors':sum(bool(r.get('error')) for r in results),
        'missing':[key for key in ids if key not in found],'correct':sum(g['correct'] for g in groups.values()),'groups':groups,
        'false_merges_of_different_units':sum(found.get(key,{}).get('prediction')=='same_unit' for key in ids if labels[key]['reference_label']=='different_units'),
        'false_trigger_pairs_called_same_unit':sum(found.get(key,{}).get('prediction')=='same_unit' for key in ids if labels[key]['reference_label']=='not_two_vehicles'),
        'logical_model_operations':sum(r['model_calls'] for r in results),'http_requests':sum(r['http_requests'] for r in results),
        'tool_calls':sum(r['tool_calls'] for r in results),'independent_validation':False,'original_astra_32_evaluated':False}
    (run/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','score'])
    p.add_argument('--data',type=Path,default=Path('traffic_analysis/traffic_review_data/pairs_v1'))
    p.add_argument('--output',type=Path)
    p.add_argument('--backend',choices=['gemma','jev','qwen'])
    p.add_argument('--access-file')
    p.add_argument('--pair-id',action='append')
    p.add_argument('--view',choices=['timeline','anchors'],default='timeline')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.action=='prepare': print('prepared',len(prepare(Path('traffic_analysis/traffic_review_data'),a.data)['pairs']),'pairs')
    elif a.action=='run':
        if not a.output or not a.backend or a.backend=='gemma' and not a.access_file: p.error('Run requires backend, output and Gemma private access when applicable')
        run(a)
    else:
        if not a.output:p.error('Score requires the run output directory')
        print(json.dumps(score(a.data,a.output),indent=2))
