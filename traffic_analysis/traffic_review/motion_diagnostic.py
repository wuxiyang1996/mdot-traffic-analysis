"""Trace rejected lamp candidates without altering the archived detector output."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from .. import motion
from .evidence import SourceStore
from .prepare import digest, read_csv


def load(store, clip_id):
    geometry_path=store.root/'traffic_analysis/camera_403028/geometry.json'
    geometry=json.loads(geometry_path.read_text(encoding='utf-8-sig'))
    clip=store.clips[clip_id]
    current,duration=motion.load_window(store.root/clip['video'],geometry,'current')
    session_clips=store.session_clips[clip['session']];index=session_clips.index(clip)
    # Preserve the later test's source windows. None of the diagnostic target
    # events needs either omitted neighbor; boundary comparability is reported.
    reserved={'006','019','022','025'}
    rows=[];neighbors=[];omitted=[]
    if index:
        previous=session_clips[index-1]
        if previous['clip_id'] not in reserved:
            prior,prior_duration=motion.load_window(store.root/previous['video'],geometry,'previous')
            rows += [(t-prior_duration,i,p,tb,im) for t,i,p,tb,im in prior]
            neighbors.append(previous['clip_id'])
        else:omitted.append(previous['clip_id'])
    offset=len(rows);rows += current
    if index+1<len(session_clips):
        following=session_clips[index+1]
        if following['clip_id'] not in reserved:
            future,_=motion.load_window(store.root/following['video'],geometry,'following')
            rows += [(t+duration,i,p,tb,im) for t,i,p,tb,im in future]
            neighbors.append(following['clip_id'])
        else:omitted.append(following['clip_id'])
    ts=np.array([r[0] for r in rows]);assert np.all(np.diff(ts)>0)
    bg=np.median(np.stack([r[4] for r in current[::15]]),axis=0)
    scores=motion.lamp_profiles(rows)
    return geometry,clip,rows,offset,len(current),ts,bg,scores,neighbors,omitted


def trace_at(rows,ts,bg,scores,fi,x,geometry):
    gate_value=float(scores[fi,1,x])
    up=motion.flank(scores,ts,fi,x,0);down=motion.flank(scores,ts,fi,x,2)
    reasons=[]
    if gate_value<=.055:reasons.append('gate_response_below_0.055')
    if not geometry['gate_edges_x'][0]<=x<=geometry['gate_edges_x'][-1]:reasons.append('outside_gate')
    result={'clip_time_s':float(ts[fi]),'source_pts':int(rows[fi][2]),'gate_x':int(x),
            'gate_response':gate_value,'rejection_reasons':reasons}
    if not up or not down:
        reasons.append('missing_flank_window');return result
    strength=float(np.sqrt(gate_value*min(up[2],down[2])))
    dark=[motion.body_fraction(rows[f][4],bg,y,cx) for f,y,cx in ((fi,59,x),(up[0],35,up[1]),(down[0],83,down[1]))]
    median=float(np.median(dark));edge=min(abs(x-e) for e in geometry['gate_edges_x'])
    if min(up[2],down[2])<.045:reasons.append('flank_response_below_0.045')
    if strength<.22:reasons.append('strength_below_0.22')
    if dark[0]<.025:reasons.append('gate_dark_fraction_below_0.025')
    if median<.045:reasons.append('median_dark_fraction_below_0.045')
    if max(dark)<.10:reasons.append('max_dark_fraction_below_0.10')
    if edge<8 and median<.20:reasons.append('weak_body_near_lane_boundary')
    result.update(motion_strength=strength,body_gate=dark[0],body_up=dark[1],body_down=dark[2],
                  median_dark_fraction=median,edge_distance_px=int(edge),
                  up_time_s=float(ts[up[0]]),up_x=up[1],up_response=up[2],
                  down_time_s=float(ts[down[0]]),down_x=down[1],down_response=down[2],
                  evidence_tier='strong' if strength>=.30 and dark[0]>=.045 and median>=.13 and (edge>=9 or median>=.30) else 'review')
    return result


def analyze(store,clip_id,targets,output,cache):
    geometry,clip,rows,offset,n,ts,bg,scores,neighbors,omitted=load(store,clip_id)
    mid=scores[:,1];period=float(np.median(np.diff(ts)))
    temporal_size=max(3,round(.267/period)*2+1)
    maximum=maximum_filter(mid,size=(temporal_size,53))
    maxima=(mid>=maximum-1e-7)&(mid>.055)
    candidates=[]
    for fi,x in np.argwhere(maxima):
        if offset<=fi<offset+n and geometry['gate_edges_x'][0]<=x<=geometry['gate_edges_x'][-1]:
            candidates.append(trace_at(rows,ts,bg,scores,int(fi),int(x),geometry))
    accepted=[c for c in candidates if not c['rejection_reasons']]
    kept=[]
    for c in sorted(accepted,key=lambda c:-round(c['motion_strength'],4)):
        if not any(abs(c['clip_time_s']-k['clip_time_s'])<=.267 and abs(c['gate_x']-k['gate_x'])<=26 for k in kept):kept.append(c)
    stored=[r for r in read_csv(store.root/'traffic_analysis/motion/motion_crossings.csv') if r['clip_id']==clip_id]
    comparisons=[]
    for r in stored:
        matches=[c for c in kept if abs(c['clip_time_s']-float(r['clip_t_s']))<.00011 and c['gate_x']==int(r['gate_x'])]
        comparisons.append({'motion_id':r['motion_id'],'trace_reproduces':len(matches)==1,
                            'strength_matches_rounded':bool(matches) and round(matches[0]['motion_strength'],4)==float(r['motion_score']),
                            'interior':.6<=float(r['clip_t_s'])<=clip['duration_s']-.6})
    probes=[]
    for ref in targets:
        # A diagnostic-only search; references never feed proposal generation.
        t,x=ref['crossing_clip_time_s'],ref['gate_x_px']
        ids=np.flatnonzero(abs(ts-t)<=.55);left,right=max(95,x-45),min(460,x+46)
        local=mid[ids,left:right]
        small_max=local>=maximum_filter(local,size=(5,11))-1e-7
        points=sorted(np.argwhere(small_max),key=lambda ij:-local[tuple(ij)])
        selected=[]
        for i,j in points:
            fi,px=int(ids[i]),int(left+j)
            if any(abs(ts[fi]-p['clip_time_s'])<.1 and abs(px-p['gate_x'])<8 for p in selected):continue
            item=trace_at(rows,ts,bg,scores,fi,px,geometry)
            item['survives_original_maximum_filter']=bool(maxima[fi,px])
            if not item['survives_original_maximum_filter']:
                half=temporal_size//2
                a,b=max(0,fi-half),min(len(rows),fi+half+1);l,r=max(0,px-26),min(640,px+27)
                di,dj=np.unravel_index(mid[a:b,l:r].argmax(),(b-a,r-l))
                item['stronger_neighbor']={'clip_time_s':float(ts[a+di]),'gate_x':int(l+dj),'gate_response':float(mid[a+di,l+dj])}
            selected.append(item)
            if len(selected)==5:break
        probes.append({'reference_id':ref['reference_id'],'reference_time_s':t,'reference_x':x,'nearby_response_peaks':selected})
    result={'clip_id':clip_id,'source_video_sha256':clip['sha256'],'source_geometry_sha256':store.source['geometry_sha256'],
            'diagnostic_kind':'development_rejection_trace_not_new_counted_events','decoded_neighbor_clips':neighbors,
            'reserved_neighbors_not_decoded':omitted,'original_motion_module_sha256':digest(Path(motion.__file__)),
            'trace_code_sha256':digest(Path(__file__)),'original_peak_candidates':candidates,'retained_original_candidates':kept,
            'stored_candidate_reproduction':comparisons,'target_probes':probes,
            'rejection_counts':dict(Counter(reason for c in candidates for reason in c['rejection_reasons']))}
    output.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    (output/f'{clip_id}.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(cache/f'{clip_id}.npz',times=ts,gray=np.stack([r[4] for r in rows]),background=bg,
                        scores=scores,offset=offset,current_count=n,pts=np.array([r[2] for r in rows]))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip',action='append',required=True)
    p.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_runs/motion_diagnostic_v1'))
    p.add_argument('--cache',type=Path,default=Path('.runtime/motion_diagnostic_v1'))
    a=p.parse_args();cv2.setNumThreads(1)
    store=SourceStore('traffic_analysis/traffic_review_data')
    refs=json.loads((store.data_dir.parent/'traffic_review_runs/astra_unrepresented_diagnostic.json').read_text())['cases']
    for clip in a.clip:
        if clip in ('006','019','022','025'):p.error('These source clips are reserved')
        r=analyze(store,clip,[c['reference'] for c in refs if c['reference']['clip_id']==clip],a.output,a.cache)
        print(json.dumps({'clip':clip,'original_candidates':len(r['retained_original_candidates']),
                          'stored_reproduced':sum(c['trace_reproduces'] for c in r['stored_candidate_reproduction']),
                          'stored_total':len(r['stored_candidate_reproduction']),'rejections':r['rejection_counts']}),flush=True)
