"""Prepare development task inputs and references in separate files."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .evidence import EventEvidence, SourceStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    parser.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_data/benchmark_v1'))
    args = parser.parse_args()
    store = SourceStore(args.data)
    legacy = json.loads((store.root/'traffic_analysis/qwen_pilot/cases.json').read_text())
    refs = json.loads((args.data/'historical_references.json').read_text())
    baseline = json.loads((args.data/'baseline_events.json').read_text())
    lookup = {(e['clip_id'],e['source_track_id']):e['event_id'] for e in store.events.values()}
    cases, labels = [], {}

    def add(event_id,task,images,hashes,times,selection,frame_sources=None):
        case_id = task+'_'+event_id.replace(':','_')
        case = {'case_id':case_id,'event_id':event_id,'task':task,'images':images,
                'image_sha256':hashes,'frame_times_s':times,'selection':selection}
        if frame_sources:
            case['frame_sources']=frame_sources
        reference = refs[event_id]
        field = 'vehicle_class' if task=='vehicle_class' else 'event_status'
        if reference['reference_status']=='conflicting_historical_sources':
            raise ValueError('Conflicting reference cannot silently enter the benchmark')
        labels[case_id] = {'task':task,'event_id':event_id,'reference_label':reference[field],
                          'reference_status':reference['reference_status']}
        if field=='event_status' and reference[field]=='duplicate':
            parent = reference['same_vehicle_event_id']
            labels[case_id]['reference_parent']=parent
            while refs.get(parent,{}).get('event_status')=='duplicate':
                parent=refs[parent]['same_vehicle_event_id']
            labels[case_id]['reference_canonical_id']=parent
        cases.append(case)

    for old in legacy:
        identity = lookup[old['clip_id'],old['event_id']]
        task = 'vehicle_class' if old['task']=='vehicle_class' else 'event_validity'
        add(identity,task,old['images'],old['image_sha256'],old['frame_times_s'],'legacy_development_32')
    used = {(c['event_id'],c['task']) for c in cases}
    for identity,reference in sorted(refs.items()):
        if baseline[identity]['vehicle_class']=='uncertain' or (identity,'event_validity') in used:
            continue
        evidence = EventEvidence(store,identity,args.output/'images'/identity.replace(':','_'))
        frames = [evidence.items[x] for x in evidence.visible]
        add(identity,'event_validity',[str(Path(x['path']).resolve().relative_to(store.root)) for x in frames],
            [x['sha256'] for x in frames],[x['clip_time_s'] for x in frames],'historical_definite_control',
            [{k:x[k] for k in ('clip_id','session_time_s','source_id','pts','time_base','video_sha256')} for x in frames])
    manifest = {'dataset_id':'multitask_development_v1','benchmark_kind':'development',
                'scope':'Legacy 32 development tasks plus reviewed already-definite controls; not the original Astra 32 or independent validation.',
                'source_data':str(args.data),'cases':cases}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'inputs.json').exists():
        raise ValueError('Benchmark already exists; choose a new output directory')
    (args.output/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.output/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
    stats = {'cases':len(cases),'tasks':dict(Counter(c['task'] for c in cases)),
             'groups':dict(Counter(f"{r['task']}/{r['reference_label']}" for r in labels.values()))}
    (args.output/'preparation.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__ == '__main__':
    main()
