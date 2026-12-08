"""Audit automatic crossing geometry; detector consistency is not verified identity."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .evidence import SourceStore
from .prepare import digest, read_csv


def gate_lane(x, geometry):
    edges = geometry['gate_edges_x']
    for i, lane in enumerate(geometry['lanes']):
        if edges[i] <= x < edges[i+1] or i == len(edges)-2 and x == edges[-1]:
            return lane
    return None


def crossing_candidate(event, points, geometry, max_gap=.31):
    """Interpolate one observed forward bracket, without extrapolating a track."""
    center, gate = event['session_time_s'], geometry['gate_y']
    local = [p for p in points if abs(p['session_time_s']-center) <= 2]
    if len(local) < 2:
        return {'status':'insufficient_observations'}
    times = [p['session_time_s'] for p in local]
    if any(not math.isfinite(t) for t in times) or any(b <= a for a,b in zip(times,times[1:])):
        return {'status':'nonincreasing_or_invalid_timestamps'}
    brackets = [(a,b) for a,b in zip(local,local[1:]) if a['box_pixels'][3] < gate <= b['box_pixels'][3]]
    if len(brackets) != 1:
        return {'status':'no_forward_bracket' if not brackets else 'multiple_forward_brackets'}
    a,b = brackets[0]
    dt = b['session_time_s']-a['session_time_s']
    if dt > max_gap:
        return {'status':'crossing_temporal_gap','bracket_gap_s':dt}
    fraction = (gate-a['box_pixels'][3])/(b['box_pixels'][3]-a['box_pixels'][3])
    x = sum((1-fraction)*a['box_pixels'][j]+fraction*b['box_pixels'][j] for j in (0,2))/2
    t = a['session_time_s']+fraction*dt
    lane = gate_lane(x,geometry)
    flags = []
    if lane is None: flags.append('outside_gate')
    if lane != event['automatic_lane']: flags.append('lane_disagreement')
    edge_distance = min(abs(x-edge) for edge in geometry['gate_edges_x'])
    if edge_distance <= 8: flags.append('near_lane_boundary')
    if abs(t-center) > .31: flags.append('event_time_disagreement')
    if any(b['box_pixels'][3]-a['box_pixels'][3] < -7 for a,b in zip(local,local[1:])):
        flags.append('backward_box_motion')
    return {'status':'candidate_only','identity_verified':False,'session_time_s':t,
            'gate_xy':[x,gate],'lane':lane,'edge_distance_px':edge_distance,
            'time_difference_from_event_s':t-center,'bracket_gap_s':dt,'flags':flags,
            'bracket_sources':[{k:p[k] for k in ('clip_id','frame_index','clip_time_s','session_time_s','box_pixels')} for p in (a,b)]}


def audit(store, camera_dir):
    from ..speed import estimate
    import numpy as np
    camera_dir = Path(camera_dir)
    geometry = json.loads((camera_dir/'geometry.json').read_text(encoding='utf-8-sig'))
    calibration = json.loads((camera_dir/'calibration.json').read_text(encoding='utf-8-sig'))
    if digest(camera_dir/'geometry.json') != store.source['geometry_sha256']:
        raise ValueError('Geometry changed after preparing the event ledger')
    pose_file = store.artifact_path('pose', 'traffic_analysis/results/pose_checks.csv')
    pose = {r['clip_id']:r['pose_status'] for r in read_csv(pose_file)}
    controls = calibration['video_controls']
    coeff = np.polyfit([p['y_px'] for p in controls],[p['x_px'] for p in controls],1)
    x_vp = float(np.polyval(coeff,calibration['model']['h_px']))
    records = {}
    for identity,event in store.events.items():
        track_id = event['track_association']['track_id']
        key = f"{event['session']}:{track_id}" if track_id else None
        points = store.tracks.get(key,[])
        candidate = crossing_candidate(event,points,geometry)
        if not key: candidate = {'status':'no_associated_detector_track'}
        raw = dict(clip_id=event['clip_id'],session=event['session'],track_id=event['source_track_id'],
                   clip_t_s=event['target_time_s'],lane=event['automatic_lane'],gate_y=event['target_xy'][1])
        hits = [dict(clip_id=p['clip_id'],clip_t_s=p['clip_time_s'],score=p['detector_score'],
                     **dict(zip(('x1','y1','x2','y2'),p['box_pixels']))) for p in points]
        speed = estimate(raw,hits,pose,calibration,geometry,x_vp)
        # An appearance association to a motion event does not establish that its
        # track belongs to this traffic unit. Expose a candidate, never a new speed.
        records[identity] = {'associated_track_id':key,'identity_verified':False,
                             'crossing_candidate':candidate,'speed_diagnostics':speed,
                             'speed_is_independently_validated':False,
                             'camera_pose_status':pose.get(event['clip_id'],'missing')}
    return {'schema_version':1,'source_sha256':digest(store.data_dir/'source_events.json'),
            'track_bank_sha256':store.track_bank_sha256,'geometry_sha256':digest(camera_dir/'geometry.json'),
            'calibration_sha256':digest(camera_dir/'calibration.json'),'pose_sha256':digest(pose_file),
            'validation_scope':'Automatic trajectory consistency only; no independent identity, lane, time or speed ground truth.',
            'summary':{'events':len(records),
                       'crossing_status':dict(Counter(r['crossing_candidate']['status'] for r in records.values())),
                       'crossing_flags':dict(Counter(f for r in records.values() for f in r['crossing_candidate'].get('flags',[]))),
                       'speed_status':dict(Counter(r['speed_diagnostics']['eligibility_reason'] for r in records.values()))},
            'events':records}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    p.add_argument('--camera-dir',type=Path,default=Path('traffic_analysis/camera_403028'))
    p.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_data/geometry_audit.json'))
    a = p.parse_args()
    result = audit(SourceStore(a.data_dir),a.camera_dir)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['summary'],indent=2))
