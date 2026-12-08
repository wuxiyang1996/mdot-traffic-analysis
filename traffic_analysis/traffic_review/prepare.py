"""Audit the existing event ledger and separate source facts from review labels."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def event_id(row):
    return f"{row['session']}:{row['clip_id']}:{row['track_id']}"


def source_manifest(root, *, clip_index=None, results_dir=None, motion_file=None, video_root=Path('MDOT_CHART')):
    analysis = root/'traffic_analysis'
    clip_index = Path(clip_index) if clip_index is not None else root/'MDOT_CHART/video_index.csv'
    results_dir = Path(results_dir) if results_dir is not None else analysis/'results'
    motion_file = Path(motion_file) if motion_file is not None else analysis/'motion/motion_crossings.csv'
    geometry_path = analysis/'camera_403028/geometry.json'
    geometry = json.loads(geometry_path.read_text(encoding='utf-8-sig'))
    clips = [r for r in read_csv(clip_index) if r['camera_id'] == geometry['camera_id']]
    by_clip = {r['clip_id']:r for r in clips}
    crossings = read_csv(results_dir/'crossings.csv')
    trajectories = defaultdict(list)
    for row in read_csv(results_dir/'crossing_tracks.csv.gz'):
        # Detector class and historical review prose are not visual source facts.
        trajectories[row['session'],row['track_id']].append({
            'clip_id':row['clip_id'], 'frame_index':int(row['frame_index']),
            'clip_time_s':float(row['clip_t_s']), 'session_time_s':float(row['session_t_s']),
            'box_pixels':[float(row[x]) for x in ('x1','y1','x2','y2')],
            'detector_score':float(row['score'])})
    for points in trajectories.values():
        points.sort(key=lambda p:p['session_time_s'])
    motion = defaultdict(list)
    for row in read_csv(motion_file):
        motion[row['clip_id']].append(row)
    events, baseline = [], {}
    for row in crossings:
        key = event_id(row)
        if key in baseline:
            raise ValueError('Duplicate event ID in source crossings')
        clip = by_clip[row['clip_id']]
        track = row.get('appearance_track_id') or (row['track_id'] if int(row['track_id']) > 0 else None)
        points = trajectories.get((row['session'],track), []) if track else []
        association = 'detector_event' if int(row['track_id']) > 0 else 'automatic_appearance_support' if track else 'unbound_motion'
        near = [p for p in points if abs(p['session_time_s']-float(row['session_t_s'])) <= 3]
        matching_motion = [m for m in motion[row['clip_id']]
                           if abs(float(m['clip_t_s'])-float(row['clip_t_s'])) <= .002
                           and abs(float(m['gate_x'])-float(row['gate_x'])) <= 1]
        motion_source = None
        if len(matching_motion) == 1:
            m = matching_motion[0]
            motion_source = {k:float(m[k]) for k in ('up_t_s','up_x','down_t_s','down_x','motion_score')}
            motion_source.update(motion_id=m['motion_id'],frame_index=int(m['frame_index']),
                                 pts=int(m['pts']),time_base_num=int(m['time_base_num']),
                                 time_base_den=int(m['time_base_den']))
        events.append({'event_id':key, 'session':row['session'],'clip_id':row['clip_id'],
                       'source_track_id':row['track_id'], 'target_time_s':float(row['clip_t_s']),
                       'session_time_s':float(row['session_t_s']),
                       'target_xy':[float(row['gate_x']),float(row['gate_y'])],
                       'automatic_lane':row['lane'], 'source_evidence':row['evidence'],
                       'video':str(Path(video_root)/clip['relative_file']), 'video_sha256':clip['sha256'],
                       'image_coordinate_size':[geometry['width'],geometry['height']],
                       'track_association':{'kind':association,'track_id':track,
                                            'identity_verified':False,'points':near},
                       'motion_observation':motion_source})
        baseline[key] = {k:row[k] for k in ('vehicle_class','lane','clip_t_s','gate_x','evidence')}
    by_session = defaultdict(list)
    for e in events:
        by_session[e['session']].append(e)
    for e in events:
        # Include other lanes: one long truck can produce fragments at different x positions.
        candidates = [other for other in by_session[e['session']] if other['event_id'] != e['event_id']
                      and abs(other['session_time_s']-e['session_time_s']) <= 3]
        candidates.sort(key=lambda other:(abs(other['session_time_s']-e['session_time_s']),other['event_id']))
        e['nearby_event_ids'] = [other['event_id'] for other in candidates]
    return {'schema_version':1,'camera_id':geometry['camera_id'],'camera_name':geometry['camera_name'],
            'asset_root':str(root),'geometry_file':str(geometry_path.relative_to(root)),
            'geometry_sha256':digest(geometry_path),'events':events}, baseline, clips


def reference_manifest(root, source):
    directory = root/'traffic_analysis/vehicle_review'
    lookup = {(e['clip_id'],e['source_track_id']):e['event_id'] for e in source['events']}
    refs = {}
    conflicts = []
    class_names = {'Passenger vehicle':'passenger_car','Truck':'truck','Pickup truck':'truck',
                   'Vehicle type unresolved':'unknown','Van-style body, passenger or freight use unresolved':'unknown'}

    def put(key, field, value, origin, replace=False):
        item = refs.setdefault(key, {'reference_status':'historical_review_not_new_independent_gold', 'sources':{}})
        if field in item and item[field] != value and not replace:
            conflicts.append({'event_id':key,'field':field,'earlier':item[field],'later':value,'source':origin})
        item[field] = value
        item['sources'][field] = origin

    def key(clip, track):
        if (clip,track) not in lookup:
            raise ValueError(f'Reference event absent from source ledger: {clip}/{track}')
        return lookup[clip,track]

    for row in read_csv(directory/'review_all_155.csv'):
        identity = key(row['clip_id'],row['original_event_id'])
        if row['first_review_decision'] in class_names:
            put(identity,'vehicle_class',class_names[row['first_review_decision']],'review_all_155.csv')
            put(identity,'event_status','independent_vehicle','review_all_155.csv')
    for row in read_csv(directory/'review_vehicle_types_16.csv'):
        put(key(row['clip_id'],row['event_id']),'vehicle_class',class_names[row['follow_up_decision']],
            'review_vehicle_types_16.csv',replace=True)
    statuses = {'Duplicate record of the same vehicle':'duplicate','False trigger':'false_trigger',
                'Duplicate status unresolved':'unknown'}
    for row in read_csv(directory/'review_triggers_55.csv'):
        identity = key(row['clip_id'],row['event_id'])
        status = statuses[row['follow_up_decision']]
        put(identity,'event_status',status,'review_triggers_55.csv',replace=True)
        if status == 'duplicate':
            put(identity,'same_vehicle_event_id',key(row['same_vehicle_clip_id'],row['same_vehicle_event_id']),
                'review_triggers_55.csv')
    for row in read_csv(directory/'car_carrier_links.csv'):
        identity = key(row['clip_id'],row['original_event_id'])
        parent_clip,parent_track = row['primary_record_for_carrier'].split('/')
        primary = key(parent_clip,parent_track)
        if primary == identity:
            put(identity,'event_status','independent_vehicle','car_carrier_links.csv')
            put(identity,'vehicle_class','truck','car_carrier_links.csv',replace=True)
        else:
            put(identity,'event_status','duplicate','car_carrier_links.csv')
            put(identity,'same_vehicle_event_id',primary,'car_carrier_links.csv')
    # Conflicting historical labels remain visible to the evaluator; do not silently
    # designate these cases as unambiguous ground truth.
    for c in conflicts:
        refs[c['event_id']]['reference_status'] = 'conflicting_historical_sources'
    return refs, conflicts


def audit(root, source, baseline, clips, references, conflicts):
    analysis = root/'traffic_analysis'
    speeds = read_csv(analysis/'results/speeds.csv')
    speed_keys = {event_id(r) for r in speeds}
    if len(speed_keys) != len(speeds) or speed_keys != set(baseline):
        raise ValueError('Speed and event source ledgers do not align one to one')
    existing_cases = json.loads((analysis/'qwen_pilot/cases.json').read_text())
    seen = {(r['clip_id'],r['event_id']) for r in existing_cases}
    event_map = {e['event_id']:e for e in source['events']}
    missing_candidates, invalid_links = [], []
    for identity, ref in references.items():
        if ref.get('event_status') != 'duplicate':
            continue
        parent = ref['same_vehicle_event_id']
        if parent not in event_map[identity]['nearby_event_ids']:
            missing_candidates.append({'event_id':identity,'reference_parent':parent})
        if event_map[parent]['session'] != event_map[identity]['session'] or parent == identity:
            invalid_links.append(identity)
        chain, current = set(), identity
        while references.get(current,{}).get('event_status') == 'duplicate':
            if current in chain:
                invalid_links.append(identity)
                break
            chain.add(current)
            current = references[current]['same_vehicle_event_id']
    source_files = [analysis/'results/crossings.csv', analysis/'results/crossing_tracks.csv.gz',
                    analysis/'motion/motion_crossings.csv', analysis/'results/speeds.csv',
                    root/'MDOT_CHART/video_index.csv']
    source_files += list((analysis/'vehicle_review').glob('*.csv'))
    return {'scope':'Historical fixed-camera data audit, not an accuracy evaluation.',
            'camera_name':source['camera_name'],'clips':len(clips),
            'observation_seconds':sum(float(c['duration_s']) for c in clips),
            'source_events':len(source['events']),
            'baseline_classes':dict(Counter(r['vehicle_class'] for r in baseline.values())),
            'trajectory_associations':dict(Counter(e['track_association']['kind'] for e in source['events'])),
            'events_with_trajectory_points':sum(bool(e['track_association']['points']) for e in source['events']),
            'events_with_motion_observation':sum(e['motion_observation'] is not None for e in source['events']),
            'historical_reference_events':len(references),
            'historical_class_labels':dict(Counter(r['vehicle_class'] for r in references.values() if 'vehicle_class' in r)),
            'historical_event_statuses':dict(Counter(r['event_status'] for r in references.values() if 'event_status' in r)),
            'reference_conflicts':conflicts,'invalid_reference_links':sorted(set(invalid_links)),
            'duplicate_parents_outside_three_second_candidates':missing_candidates,
            'previously_inferred_distinct_events':len(seen),
            'previously_inferred_clip_ids':sorted({clip for clip,_ in seen}),
            'speed_eligibility':dict(Counter(r['eligibility_reason'] for r in speeds)),
            'same_scale_manual_speed_comparisons':len(read_csv(analysis/'results/speed_manual_comparison.csv')),
            'validation_status':{'original_astra_32':'missing_original_csv_and_images',
                                 'independent_new_human_reference':'not_available',
                                 'absolute_speed_ground_truth':'not_available'},
            'source_sha256':{str(p.relative_to(root)):digest(p) for p in source_files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    args = parser.parse_args()
    root = args.root.resolve()
    source,baseline,clips = source_manifest(root)
    references,conflicts = reference_manifest(root,source)
    report = audit(root,source,baseline,clips,references,conflicts)
    args.output.mkdir(parents=True,exist_ok=True)
    payloads = {'source_events.json':source,'baseline_events.json':baseline,
                'historical_references.json':references,'inventory.json':report}
    for name,payload in payloads.items():
        path = args.output/name
        text = json.dumps(payload,indent=2)+'\n'
        if path.exists() and path.read_text() != text:
            raise ValueError('Changed source data: choose a new output directory to preserve the previous audit')
    for name,payload in payloads.items():
        (args.output/name).write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('source_events','historical_reference_events',
                     'trajectory_associations','reference_conflicts','invalid_reference_links',
                     'duplicate_parents_outside_three_second_candidates','validation_status')},indent=2))


if __name__ == '__main__':
    main()
