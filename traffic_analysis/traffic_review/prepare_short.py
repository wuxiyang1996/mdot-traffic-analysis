"""Preserve the stronger original prompts without exposing historical labels."""
import argparse
import json
from pathlib import Path

from .evidence import SourceStore
from .prepare import digest


STATUS_OPTIONS = {
    'independent_vehicle':'An independently moving vehicle front crosses here; count this vehicle once.',
    'duplicate':'A later part or light of a vehicle whose front already crossed; do not count again.',
    'false_trigger':'Road reflection, light or shadow with no physical vehicle at the target.',
    'unknown':'The sequence does not provide enough evidence to decide.'}


def new_prompt(event,case):
    # New definite controls can straddle files; identify each source clock and
    # use target-relative time instead of silently mixing clip and session time.
    times = ', '.join(f"image {i+1}: clip {f['clip_id']} t={t:.3f}s, target offset {f['session_time_s']-event['session_time_s']:+.3f}s"
                      for i,(t,f) in enumerate(zip(case['frame_times_s'],case['frame_sources'])))
    x,y = event['target_xy']
    return (f"Inspect four chronological frames from a fixed nighttime freeway camera. Vehicles on the near carriageway move down and right. "
        f"The target event is in clip {event['clip_id']} at t={event['target_time_s']:.3f}s, original image position ({x:g},{y:g}), lane {event['automatic_lane']}. "
        "The yellow cross marks the same fixed road/image position in every frame, not a tracked object. "
        "Follow the vehicle or visual feature at that location at the target time through all frames. "
        "For trucks and car carriers, cab, trailer, roof lights, and carried vehicles belong to one traffic unit. "
        f"Frame times: {times}.\nDetermine whether this target trigger represents a new vehicle front crossing or a later/false trigger.\n"+
        '\n'.join(f'{k}: {v}' for k,v in STATUS_OPTIONS.items()))


def prepare(source,output):
    if output.exists(): raise ValueError('Short-prompt manifest already exists')
    manifest = json.loads(source.read_text())
    store = SourceStore(manifest['source_data'])
    legacy_file = store.root/'traffic_analysis/qwen_pilot/cases.json'
    legacy = {(c['clip_id'],c['event_id'],c['task']):c for c in json.loads(legacy_file.read_text())}
    cases = []
    for original in manifest['cases']:
        case = {k:original[k] for k in ('case_id','event_id','task','images','image_sha256','frame_times_s','frame_sources') if k in original}
        event = store.events[case['event_id']]
        task = 'trigger' if case['task']=='event_validity' else 'vehicle_class'
        old = legacy.get((event['clip_id'],event['source_track_id'],task))
        if old:
            if old['image_sha256'] != case['image_sha256']: raise ValueError('Legacy source images changed')
            case.update(short_prompt=old['prompt'],options=old['options'],prompt_origin='unchanged_legacy_short_prompt')
        else:
            case.update(short_prompt=new_prompt(event,case),options=STATUS_OPTIONS,prompt_origin='new_control_with_explicit_source_clocks')
        cases.append(case)
    result = dict(manifest,cases=cases,dataset_id='multitask_development_short_v3',
        original_manifest_sha256=digest(source),legacy_manifest_sha256=digest(legacy_file))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('traffic_analysis/traffic_review_data/benchmark_v1/inputs.json'))
    p.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_data/short_v3/inputs.json'))
    a=p.parse_args();print('prepared',len(prepare(a.source,a.output)['cases']),'source-only tasks')
