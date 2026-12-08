"""Prepare the real source-routed review queue without loading reference labels."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .evidence import EventEvidence,SourceStore
from .prepare import digest
from .prepare_short import STATUS_OPTIONS,new_prompt
from .protocol import CLASS_OPTIONS
from .type_taxonomy import EXTENDED_OPTIONS


def initial_frames(evidence):
    center=evidence.event['session_time_s'];session=evidence.event['session']
    limit=evidence.store.session_durations[session]
    selected={}
    # Preserve the original four-frame sampling when possible. At a recording
    # endpoint, fill missing views with distinct actual source frames.
    for offset in (-.6,0,.6,1.2,-1.2,-.9,-.3,.3,.9,1.5):
        t=center+offset
        if not 0<=t<limit-.02:continue
        pixels,meta=evidence.store.frame(session,t)
        selected.setdefault(meta['source_id'],(pixels,meta))
        if len(selected)==4:break
    if len(selected)!=4:raise ValueError('Cannot find four distinct nearby source frames')
    ordered=sorted(selected.values(),key=lambda x:x[1]['session_time_s'])
    evidence.visible=[evidence._save(pixels,dict(meta,operation='routed_initial_source_frame')) for pixels,meta in ordered]
    return [evidence.items[key] for key in evidence.visible]


def prepare(data,output,limit=None,extended_types=False):
    if (output/'inputs.json').exists():raise ValueError('Workload is already frozen; use the existing manifest or a new directory')
    store=SourceStore(data)
    queue_file=data/'review_queue.json'
    queue=json.loads(queue_file.read_text())
    baseline=json.loads((data/'baseline_events.json').read_text())
    selected=queue['queue'][:limit]
    cases,pairs,skipped=[],{},[]
    geometry=[]
    for item in selected:
        identity=item['event_id'];event=store.events[identity]
        evidence=EventEvidence(store,identity,output/'images'/identity.replace(':','_'),
            {'images':[],'image_sha256':[],'frame_times_s':[]})
        frames=initial_frames(evidence)
        case={'event_id':identity,'images':[str(Path(f['path']).resolve().relative_to(store.root)) for f in frames],
            'image_sha256':[f['sha256'] for f in frames],'frame_times_s':[f['clip_time_s'] for f in frames],
            'frame_sources':[{k:f[k] for k in ('clip_id','session_time_s','source_id','pts','time_base','video_sha256')} for f in frames]}
        status_prompt=new_prompt(event,case)
        for task in item['tasks']:
            if task not in ('vehicle_class','event_validity'):
                geometry.append({'event_id':identity,'task':task,'status':'pending_geometry_and_identity_review'})
                continue
            if task=='vehicle_class' and not extended_types and baseline[identity]['vehicle_class'] in ('bus','motorcycle'):
                skipped.append({'event_id':identity,'task':task,'reason':'preserve_category_outside_three_class_benchmark'})
                continue
            prompt=status_prompt;options=STATUS_OPTIONS
            if task=='vehicle_class':
                options=dict(EXTENDED_OPTIONS if extended_types else CLASS_OPTIONS)
                prefix=status_prompt.split('\nDetermine whether this target trigger',1)[0]
                prompt=prefix+'\nClassify the target vehicle body.\n'+'\n'.join(f'{k}: {v}' for k,v in options.items())
            cases.append(dict(case,case_id=task+'_'+identity.replace(':','_'),task=task,
                              short_prompt=prompt,options=options,prompt_origin='source_only_operational_workload'))
        for other in event['nearby_event_ids'][:6]:
            key=tuple(sorted((identity,other)))
            pairs.setdefault(key,{'pair_id':'pair_'+hashlib.sha256('|'.join(key).encode()).hexdigest()[:12],
                                  'event_a':identity,'event_b':other})
    output.mkdir(parents=True,exist_ok=True)
    base={'dataset_id':'source_routed_workload_v1','benchmark_kind':'operational_unvalidated',
          'source_data':str(data),'source_manifest_sha256':digest(data/'source_events.json'),
          'routing_sha256':digest(queue_file),'reference_labels_used':False}
    base['type_taxonomy']='extended_five_labels' if extended_types else 'original_three_label_benchmark'
    (output/'inputs.json').write_text(json.dumps(dict(base,cases=cases),indent=2)+'\n')
    pair_dir=output/'pairs';pair_dir.mkdir(exist_ok=True)
    (pair_dir/'inputs.json').write_text(json.dumps(dict(base,pairs=sorted(pairs.values(),key=lambda x:x['pair_id'])),indent=2)+'\n')
    (output/'geometry_review_queue.json').write_text(json.dumps(geometry,indent=2)+'\n')
    summary={'source_queued_events':len(queue['queue']),'prepared_events':len(selected),
        'unprepared_events':len(queue['queue'])-len(selected),
        'already_definite_events_included':sum(item['baseline_class_was_definite'] for item in selected),
        'task_counts':dict(Counter(c['task'] for c in cases)),'source_candidate_pairs':len(pairs),
        'geometry_tasks':dict(Counter(g['task'] for g in geometry)),'skipped_tasks':skipped,
        'reference_labels_loaded':False,'inference_performed':False,
        'status':'Ready for bounded review batches; this workload is not an independently labeled benchmark.'}
    (output/'preparation.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    p.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_data/workloads/queue_v1'))
    p.add_argument('--limit',type=int)
    p.add_argument('--extended-types',action='store_true',help='Include bus/motorcycle as explicit choices; does not imply model accuracy')
    a=p.parse_args()
    if a.limit is not None and a.limit<=0:p.error('Limit must be positive')
    print(json.dumps(prepare(a.data,a.output,a.limit,a.extended_types),indent=2))
