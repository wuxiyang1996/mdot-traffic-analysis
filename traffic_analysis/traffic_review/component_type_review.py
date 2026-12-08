"""Classify a proposed whole traffic unit from every grouped event anchor."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .short_review import decide
from .transport import MeteredClient
from .type_taxonomy import EXTENDED_OPTIONS


def retrieve(evidence, members):
    events=sorted((evidence.store.events[k] for k in members),key=lambda e:e['session_time_s'])
    if not 2<=len(events)<=4:raise ValueError('Whole-unit view supports two to four anchors')
    if len({e['session'] for e in events})!=1 or events[-1]['session_time_s']-events[0]['session_time_s']>3.001:
        raise ValueError('Grouped anchors must share a bounded session window')
    views=[(event,event['session_time_s'],'ANCHOR') for event in events]
    for event in (events[0],events[-1]):
        if len(views)==4:break
        if event['session_time_s']>=.3:views.append((event,event['session_time_s']-.3,'CONTEXT'))
    previous=list(evidence.visible);visible=[]
    for event,t,role in sorted(views,key=lambda x:(x[1],x[0]['event_id'])):
        pixels,meta=evidence.store.frame(event['session'],t);pixels=pixels.copy()
        name=chr(65+events.index(event));color=(0,255,255) if name=='A' else (255,255,0)
        cv2.drawMarker(pixels,tuple(round(v) for v in event['target_xy']),color,cv2.MARKER_CROSS,16,1)
        cv2.rectangle(pixels,(0,0),(639,27),(0,0,0),-1)
        caption=f"EVENT {name} {role}  frame {meta['session_time_s']:.3f}s  event {event['session_time_s']:.3f}s"
        cv2.putText(pixels,caption,(6,19),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
        # Each view has its own event clock; the single-event _save caption
        # would incorrectly repeat the canonical root's target time on B/C/D.
        key=f'v{len(evidence.items)}';path=evidence.output/f'{key}.jpg'
        if not cv2.imwrite(str(path),pixels,[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError('Cannot save bound anchor')
        evidence.items[key]=dict(meta,id=key,path=str(path),sha256=digest(path),width=640,height=480,
            operation='whole_unit_event_anchor',
            bound_event_id=event['event_id'],bound_event_name=name,bound_event_role=role,
            bound_event_time_s=event['session_time_s'],marked_original_xy=event['target_xy'])
        visible.append(key)
    evidence.visible=visible
    evidence.trace.append({'action':'whole_unit_anchors','members':members,'previous_ids':previous,
                           'returned_ids':visible,'identity_verified':False})


def question(evidence):
    keys=('bound_event_name','bound_event_role','session_time_s','bound_event_time_s','marked_original_xy')
    views=[{k:evidence.items[v][k] for k in keys} for v in evidence.visible]
    return ('Inspect these chronological full source frames. Each image identifies EVENT A, B, C or D and ANCHOR or CONTEXT. '
        'A cross marks a fixed road position, not a tracker. Identify the physical unit at each event cross at its own ANCHOR time; '
        'the corresponding CONTEXT is a nearby earlier view. Near traffic moves down and right. '
        'Determine the type of the whole traffic unit supported by ALL these event anchors. '
        'Cab, trailer and carried vehicles belong to one unit. Do not classify a body part or carried vehicle separately. '
        'If the anchors do not support one identifiable unit, or its body type remains unclear, return unknown.\n'
        'Views in supplied order: '+json.dumps(views)+'\n'+
        '\n'.join(f'{k}: {v}' for k,v in EXTENDED_OPTIONS.items()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair-ledger',type=Path,required=True);p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--backend',choices=['gemma','qwen','jev'],required=True)
    p.add_argument('--access-file');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.backend=='gemma' and not a.access_file:p.error('Gemma requires private access file')
    store=SourceStore(a.data_dir);prior=json.loads((a.pair_ledger/'config.json').read_text())
    if prior['source_manifest_sha256']!=digest(a.data_dir/'source_events.json') or prior['track_bank_sha256']!=store.track_bank_sha256:
        raise ValueError('Pair groups and source evidence disagree')
    graph=json.loads((a.pair_ledger/'identity_graph.json').read_text())
    cases=[dict(c,case_id='unit_type_'+c['canonical_event_id'].replace(':','_')) for c in graph['components']]
    if not cases:raise ValueError('No accepted candidate groups')
    directory=Path(__file__).parent
    files=[directory/n for n in ('component_type_review.py','type_taxonomy.py','protocol.py','short_review.py','evidence.py','prepare.py','transport.py')]+[directory.parent/'qwen_client.py']
    config={'dataset_id':'whole_unit_type_development','benchmark_kind':'development_reuse','backend':a.backend,
        'mode':'whole_unit_anchors','requested_case_ids':[c['case_id'] for c in cases],'type_labels':list(EXTENDED_OPTIONS),
        'source_manifest_sha256':prior['source_manifest_sha256'],'track_bank_sha256':store.track_bank_sha256,
        'pair_graph':str(a.pair_ledger/'identity_graph.json'),'pair_graph_sha256':digest(a.pair_ledger/'identity_graph.json'),
        'selection':'Every structurally accepted pair component, without reference labels; candidate grouping is not verified truth.',
        'code_sha256':{str(f.relative_to(directory.parent)):digest(f) for f in files}}
    a.output.mkdir(parents=True,exist_ok=True);cf=a.output/'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text())!=config:raise ValueError('Preserve run or resume exactly')
    else:cf.write_text(json.dumps(config,indent=2)+'\n')
    for f in files:
        dest=a.output/'source'/f.relative_to(directory.parent);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    client=MeteredClient(access_file=a.access_file,qwen=a.backend!='gemma',timeout=300,audit_file=a.output/'http_journal.jsonl')
    result=a.output/'results.jsonl';done={json.loads(s)['case_id'] for s in result.read_text().splitlines()} if result.exists() else set()
    with result.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:continue
            started=time.perf_counter();before=len(client.http_attempts);evidence=None
            row={'case_id':case['case_id'],'event_id':case['canonical_event_id'],'task':'vehicle_class',
                 'component_members':case['members'],'backend':a.backend,'prediction':None,'prediction_is_validated':False,
                 'model_calls':0,'calls':[],'decision_origin':'whole_unit_model_suggestion'}
            try:
                evidence=EventEvidence(store,row['event_id'],a.output/'evidence'/row['case_id'],{'images':[]})
                retrieve(evidence,case['members']);prompt=question(evidence);row['model_calls']=1
                label,response=decide(client,a.backend,prompt,evidence.paths(),EXTENDED_OPTIONS)
                row.update(prediction=label,calls=[{'prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                    'options':EXTENDED_OPTIONS,'response':response,'visible_ids':list(evidence.visible)}])
            except Exception as error:row['error']=f'{type(error).__name__}: {error}'
            row.update(evidence=list(evidence.items.values()) if evidence else [],tool_trace=evidence.trace if evidence else [],
                tool_calls=len(evidence.trace) if evidence else 0,http_requests=len(client.http_attempts)-before,
                http_attempts=client.http_attempts[before:],latency_s=time.perf_counter()-started,
                completed_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(row)+'\n');stream.flush()
            print(json.dumps({k:row.get(k) for k in ('case_id','prediction','http_requests','error')}),flush=True)
            if row.get('error'):raise SystemExit(1)


if __name__=='__main__':main()
