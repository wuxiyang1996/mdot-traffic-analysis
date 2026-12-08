"""Source-only candidate ablations; extra proposals never become counts here."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from .evidence import SourceStore
from .motion_diagnostic import trace_at
from .prepare import digest


BODY_REASONS={'gate_dark_fraction_below_0.025','median_dark_fraction_below_0.045',
              'max_dark_fraction_below_0.10','weak_body_near_lane_boundary'}


def same_response(a,b,directional=False):
    dt=a['clip_time_s']-b['clip_time_s'];dx=a['gate_x']-b['gate_x']
    if abs(dt)>.267 or abs(dx)>26:return False
    # A later peak substantially to the left cannot follow the expected
    # down-and-right travel. Keep it as another proposal, not another vehicle.
    return not directional or abs(dt)<=.067 or dx*np.sign(dt)>=-4


def retain(candidates,relax_body=False,directional=False):
    accepted=[c for c in candidates if not (set(c['rejection_reasons'])-(BODY_REASONS if relax_body else set()))]
    kept=[]
    for c in sorted(accepted,key=lambda c:-round(c['motion_strength'],4)):
        if not any(same_response(c,k,directional) for k in kept):kept.append(c)
    return sorted(kept,key=lambda c:(c['clip_time_s'],c['gate_x']))


def prepare(store,clip_id,trace_dir,cache_dir):
    trace=json.loads((trace_dir/f'{clip_id}.json').read_text())
    cache=np.load(cache_dir/f'{clip_id}.npz')
    ts,bg,scores=cache['times'],cache['background'],cache['scores']
    rows=[(t,i,int(cache['pts'][i]),None,gray) for i,(t,gray) in enumerate(zip(ts,cache['gray']))]
    offset,n=int(cache['offset']),int(cache['current_count'])
    geometry=json.loads((store.root/'traffic_analysis/camera_403028/geometry.json').read_text(encoding='utf-8-sig'))
    mid=scores[:,1]
    small=(mid>=maximum_filter(mid,size=(5,11))-1e-7)&(mid>.055)
    candidates=[]
    for fi,x in np.argwhere(small):
        if offset<=fi<offset+n and geometry['gate_edges_x'][0]<=x<=geometry['gate_edges_x'][-1]:
            candidates.append(trace_at(rows,ts,bg,scores,int(fi),int(x),geometry))
    variants={'local_original':trace['retained_original_candidates'],
              'relax_dark':retain(trace['original_peak_candidates'],relax_body=True),
              'directional':retain(candidates,directional=True),
              'directional_relax_dark':retain(candidates,relax_body=True,directional=True)}
    baseline=variants['local_original']
    result={}
    for name,points in variants.items():
        records=[]
        for point in points:
            # Exclude a 0.6-second edge where a reserved neighbor was omitted.
            if trace['reserved_neighbors_not_decoded'] and not .6<=point['clip_time_s']<=store.clips[clip_id]['duration_s']-.6:continue
            record=dict(point,clip_id=clip_id,source_video_sha256=store.clips[clip_id]['sha256'],
                        is_new_counted_vehicle=False,requires_visual_and_identity_review=True)
            record['session_time_s']=store.clips[clip_id]['offset_s']+record['clip_time_s']
            record['reproduces_local_original_peak']=any(abs(record['clip_time_s']-c['clip_time_s'])<.067 and abs(record['gate_x']-c['gate_x'])<=8 for c in baseline)
            record['candidate_id']=f"recovery_{clip_id}_{record['source_pts']}_{record['gate_x']}"
            record['nearby_source_event_ids']=[e['event_id'] for e in store.events.values()
                if e['session']==store.clips[clip_id]['session'] and abs(e['session_time_s']-record['session_time_s'])<=1.5
                and abs(e['target_xy'][0]-record['gate_x'])<=85]
            records.append(record)
        result[name]=records
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace',type=Path,default=Path('traffic_analysis/traffic_review_runs/motion_diagnostic_v1'))
    p.add_argument('--cache',type=Path,default=Path('.runtime/motion_diagnostic_v1'))
    p.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_data/recovery_development_v1'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'variants.json').exists():p.error('Preserve the original frozen proposals')
    store=SourceStore('traffic_analysis/traffic_review_data')
    variants={name:[] for name in ('local_original','relax_dark','directional','directional_relax_dark')}
    for clip in ('005','010','020'):
        for name,points in prepare(store,clip,a.trace,a.cache).items():variants[name]+=points
    result={'benchmark_kind':'development','source_only_generation':True,'source_manifest_sha256':digest(store.data_dir/'source_events.json'),
            'geometry_sha256':store.source['geometry_sha256'],'code_sha256':digest(Path(__file__)),
            'trace_code_sha256':digest(Path(__file__).with_name('motion_diagnostic.py')),
            'parameters':{'strength_threshold':.22,'minimum_flank_response':.045,'small_maximum_filter':[5,11],
                          'nms_time_s':.267,'nms_x_px':26,'directional_simultaneous_s':.067,'directional_backward_tolerance_px':4},
            'variants':variants,'acceptance_note':'These are response peaks, not independent vehicles. Verify physical identity, false triggers and count changes separately.'}
    (a.output/'variants.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.output/'source').mkdir(exist_ok=True)
    for f in (Path(__file__),Path(__file__).with_name('motion_diagnostic.py')):(a.output/'source'/f.name).write_bytes(f.read_bytes())
    print(json.dumps({name:{'proposals':len(v),'additional':sum(not p['reproduces_local_original_peak'] for p in v)} for name,v in variants.items()},indent=2))
