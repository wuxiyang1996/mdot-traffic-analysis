"""Prepare a source-only event-identity audit separate from exact-point occupancy."""
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .evidence import SourceStore
from .prepare import digest

DATA=Path('traffic_analysis/traffic_review_data/event_trajectory_audit_v1')
SOURCE=Path('traffic_analysis/traffic_review_data/live_holdout_v7/review')
PRIMARY=Path('traffic_analysis/traffic_review_data/presence_holdout_v7/live_v7')


def read(path):return json.loads(path.read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def observations(event):
    points=event['track_association']['points'];t=event['session_time_s'];chosen=[]
    if points:
        for offset in (-.25,0,.25):
            remaining=[p for p in points if p not in chosen and abs(p['session_time_s']-t)<=.8]
            if remaining:chosen.append(min(remaining,key=lambda p:abs(p['session_time_s']-t-offset)))
        return [dict(p,kind='detector_observation') for p in sorted(chosen,key=lambda p:p['session_time_s'])]
    motion=event['motion_observation']
    times=[motion['up_t_s'],t,motion['down_t_s']] if motion else [t-.25,t,t+.25]
    return [{'session_time_s':v,'kind':'motion_time_context' if motion else 'event_time_context'} for v in times]


def prepare():
    if DATA.exists():raise ValueError('Preserve this audit; choose a new version for another preparation')
    store=SourceStore(SOURCE);prior=read(PRIMARY/'associations/inputs.json')
    existing={r['event_id']:r for r in prior['items']};items=[]
    for event in sorted(store.events.values(),key=lambda e:e['session_time_s']):
        event_id=event['event_id'];folder=DATA/'evidence'/event_id.replace(':','_');folder.mkdir(parents=True)
        panels=[];frames=[]
        for i,obs in enumerate(observations(event)):
            t=obs['session_time_s']
            if not 0<=t<store.session_durations[event['session']]:continue
            pixels,meta=store.frame(event['session'],t)
            raw=folder/f'source_{i}.png';assert cv2.imwrite(str(raw),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
            marked=pixels.copy();box=obs.get('box_pixels')
            if box:cv2.rectangle(marked,tuple(round(v) for v in box[:2]),tuple(round(v) for v in box[2:]),(255,255,0),1)
            cv2.line(marked,(125,300),(420,300),(120,120,120),1)
            x,y=[round(v) for v in event['target_xy']]
            cv2.drawMarker(marked,(x,y),(0,255,255),cv2.MARKER_CROSS,9,1)
            header=np.zeros((28,640,3),np.uint8)
            text=f'{event_id} {meta["session_time_s"]:.3f}s; AUTO box; FIXED event point'
            cv2.putText(header,text,(3,19),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
            panels.append(np.concatenate([header,marked],axis=0))
            frames.append(dict(meta,path=str(raw),sha256=digest(raw),automatic_observation=obs,
                detector_identity_verified=False,marker_coordinates=event['target_xy'],marker_is_fixed_road_point=True))
        assert panels
        strip=np.concatenate(panels,axis=1);path=folder/'trajectory.png'
        assert cv2.imwrite(str(path),strip,[cv2.IMWRITE_PNG_COMPRESSION,3])
        old=existing[event_id]
        items.append({'event_id':event_id,'session_time_s':event['session_time_s'],'target_xy':event['target_xy'],
            'source_evidence':event['source_evidence'],'track_association':event['track_association'],
            'motion_observation':event['motion_observation'],'source_event_identity_verified':False,
            'initial_contact_sheet':old['sheet'],'initial_contact_sha256':old['sheet_sha256'],
            'initial_frames':old['frames'],'trajectory_sheet':str(path),'trajectory_sha256':digest(path),
            'trajectory_frames':frames})
    protocol=('Associate each WHOLE source event/trajectory with the physical road-going unit that generated it. '
        'Inspect the initial four frames and the detector/motion trajectory context. Automatic boxes can be wrong or switch identity. '
        'The yellow point is a fixed road coordinate and can lie just outside a vehicle because of timing, box or anchor offsets. '
        'Determine exact-point occupancy separately; an outside point alone cannot establish a false event. '
        'A front or illumination proxy may still represent a distinct real vehicle if the sequence establishes its identity. '
        'Repeated records for one truck, trailer, carried car or reflection must link to the same physical unit rather than create a new one. '
        'Use a null unit and unresolved if continuity is not established; use no_physical_vehicle only for a demonstrated source event '
        'that cannot represent a physical vehicle crossing, explaining the source evidence. Do not force matching by time alone. '
        'Preserve the frozen primary vehicle enumeration and types. Report concerns separately. '
        'Do not read any old association answers, candidate model outputs, diagnostic answers, evaluation reports or historical labels.')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'posthoc_reference_semantics_and_event_trajectory_audit',
        'selection':'Every one of the 97 v7 source events, selected without reference-status filtering.',
        'reason':'Separate exact-point occupancy from event/trajectory identity before using point labels as false-event evidence.',
        'source_data':str(SOURCE),'source_manifest_sha256':digest(SOURCE/'source_events.json'),
        'source_video_sha256':digest(Path(next(iter(store.events.values()))['video'])),
        'primary_reference':str(PRIMARY/'astra_reference.json'),'primary_reference_sha256':digest(PRIMARY/'astra_reference.json'),
        'primary_packet':str(PRIMARY/'packet.json'),'primary_packet_sha256':digest(PRIMARY/'packet.json'),
        'old_association_inputs_sha256':digest(PRIMARY/'associations/inputs.json'),
        'candidate_answers_supplied':False,'old_association_answers_supplied':False,'prior_results_known_to_designer':True,
        'independent_new_acquisition':False,'primary_references_replaced':False,'protocol':protocol,'items':items,
        'schema':{'event_id':'source event ID','unit_reference_id':'frozen primary unit ID or null',
            'association_status':['matched_reference','no_physical_vehicle','unresolved'],
            'event_evidence_kind':['front_body','later_vehicle_part','illumination_proxy','geometric_anchor_offset','unrelated_background','unresolved'],
            'point_occupancy':['physical_vehicle','nonvehicle','unresolved'],
            'track_continuity':['supported','switch_or_mismatch','insufficient','not_applicable'],
            'reason':'Evidence-based explanation; distinguish point occupancy from event association.',
            'evidence':'List source images actually inspected; cite source times and observed correspondence.',
            'reference_concern':'Any concern about primary enumeration/type, or null.'},
        'code_sha256':digest(Path(__file__))}
    save(DATA/'inputs.json',manifest)
    for i in range(3):
        subset=[item for item in items if i*120<=item['session_time_s']<((i+1)*120 if i<2 else float('inf'))]
        save(DATA/f'part_{i+1}/inputs.json',dict(manifest,items=subset,window=[i*120,(i+1)*120]))
    (DATA/'source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'events':len(items),'frames':sum(len(i['trajectory_frames']) for i in items),'manifest':str(DATA/'inputs.json')}))


if __name__=='__main__':prepare()
