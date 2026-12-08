"""Prepare every earlier presence-cohort event for a separate trajectory audit."""
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .event_trajectory_audit import observations
from .evidence import SourceStore
from .prepare import digest

ROOT=Path('traffic_analysis/traffic_review_data/event_cohort_audit_v1')
PREVIOUS=Path('traffic_analysis/traffic_review_data/negative_confirmation_v1/inputs.json')
PROTOCOL=Path('traffic_analysis/traffic_review_data/event_trajectory_audit_v1/inputs.json')


def read(path):return json.loads(path.read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def frame_file(folder,name,pixels,meta):
    path=folder/name
    assert cv2.imwrite(str(path),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
    return dict(meta,path=str(path),sha256=digest(path))


def prepare():
    if ROOT.exists():raise ValueError('Preserve existing packets')
    prior=read(PREVIOUS);template=read(PROTOCOL);cohorts={}
    for name,spec in prior['cohorts'].items():
        data=Path(spec['source_data']);store=SourceStore(data)
        assert digest(data/'source_events.json')==spec['source_manifest_sha256']
        package=Path(spec['reference_package_for_later_scoring']);manifest=read(package/'manifest.json')
        assert len(manifest['clips'])==1
        clip=manifest['clips'][0]['clip_id'];primary=package/clip
        original=read(primary/'associations/inputs.json');source={r['event_id']:r for r in original['items']}
        assert set(source)==set(store.events)
        folder=ROOT/name;items=[]
        for event in sorted(store.events.values(),key=lambda e:e['session_time_s']):
            key=event['event_id'];output=folder/'evidence'/key.replace(':','_');output.mkdir(parents=True)
            frames=[];panels=[];selected=observations(event)
            if not selected:selected=[{'session_time_s':event['session_time_s'],'kind':'no_nearby_observation_context'}]
            for i,obs in enumerate(selected):
                if not 0<=obs['session_time_s']<store.session_durations[event['session']]:continue
                pixels,meta=store.frame(event['session'],obs['session_time_s'])
                raw=frame_file(output,f'source_{i}.png',pixels,meta)
                marked=pixels.copy();box=obs.get('box_pixels')
                if box:cv2.rectangle(marked,tuple(round(v) for v in box[:2]),tuple(round(v) for v in box[2:]),(255,255,0),1)
                cv2.line(marked,(125,300),(420,300),(120,120,120),1)
                x,y=[round(v) for v in event['target_xy']]
                cv2.drawMarker(marked,(x,y),(0,255,255),cv2.MARKER_CROSS,9,1)
                header=np.zeros((28,640,3),np.uint8)
                cv2.putText(header,f'{key} {meta["session_time_s"]:.3f}s; AUTO box; FIXED event point',
                    (3,19),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
                panels.append(np.concatenate([header,marked],axis=0))
                frames.append(dict(raw,automatic_observation=obs,detector_identity_verified=False,
                    marker_coordinates=event['target_xy'],marker_is_fixed_road_point=True))
            assert panels
            trajectory=frame_file(output,'trajectory.png',np.concatenate(panels,axis=1),{})
            pixels,meta=store.frame(event['session'],event['session_time_s'])
            anchor=frame_file(output,'target_source.png',pixels,meta)
            x,y=[round(v) for v in event['target_xy']];left,top=max(0,x-40),max(0,y-30)
            right,bottom=min(640,x+40),min(480,y+30)
            crop=cv2.resize(pixels[top:bottom,left:right],((right-left)*3,(bottom-top)*3),interpolation=cv2.INTER_NEAREST)
            close=frame_file(output,'target_crop.png',crop,{**meta,'source_box_pixels':[left,top,right,bottom],
                'nearest_neighbor_scale':3,'marker_applied':False,'source_path':anchor['path'],
                'target_center_in_crop_xy':[(x-left)*3,(y-top)*3]})
            old=source[key]
            items.append({'event_id':key,'session_time_s':event['session_time_s'],'target_xy':event['target_xy'],
                'source_evidence':event['source_evidence'],'track_association':event['track_association'],
                'motion_observation':event['motion_observation'],'source_event_identity_verified':False,
                'initial_contact_sheet':old['sheet'],'initial_contact_sha256':old['sheet_sha256'],'initial_frames':old['frames'],
                'trajectory_sheet':trajectory['path'],'trajectory_sha256':trajectory['sha256'],'trajectory_frames':frames,
                'target_source_frame':anchor,'target_crop':close})
        packet={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'posthoc_whole_event_reference_audit',
            'cohort':name,'clip_id':clip,'selection':f'All {len(items)} source events in this cohort; no reference-status filtering.',
            'source_data':str(data),'source_manifest_sha256':digest(data/'source_events.json'),
            'source_video_sha256':digest(Path(next(iter(store.events.values()))['video'])),
            'primary_reference':str(primary/'astra_reference.json'),'primary_reference_sha256':digest(primary/'astra_reference.json'),
            'primary_packet':str(primary/'packet.json'),'primary_packet_sha256':digest(primary/'packet.json'),
            'old_association_inputs_sha256':digest(primary/'associations/inputs.json'),
            'candidate_answers_supplied':False,'old_association_answers_supplied':False,'prior_results_known_to_designer':True,
            'independent_new_acquisition':False,'primary_references_replaced':False,
            'protocol':template['protocol'],'schema':template['schema'],'items':items,
            'reviewer_context_rule':'Reused reviewers must disclose prior same-acquisition exposure. No claim of fresh context; no old answer files may be read for this audit.',
            'preparation_code_sha256':digest(Path(__file__)),'observation_selector_code_sha256':digest(Path(__file__).with_name('event_trajectory_audit.py'))}
        save(folder/'inputs.json',packet)
        cohorts[name]={'inputs':str(folder/'inputs.json'),'inputs_sha256':digest(folder/'inputs.json'),
            'original_package':str(package),'clip_id':clip,'source_events':len(items),
            'trajectory_panels':sum(len(r['trajectory_frames']) for r in items),'target_crops':len(items),
            'source_data':str(data),'primary_reference_sha256':packet['primary_reference_sha256']}
    save(ROOT/'manifest.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'cohorts':cohorts,
        'source_prior_cohort_manifest_sha256':digest(PREVIOUS),'source_protocol_manifest_sha256':digest(PROTOCOL),
        'all_source_events':sum(c['source_events'] for c in cohorts.values()),'additional_candidate_http_requests':0,
        'primary_enumerations_replaced':False,'independent_validation':False,'code_sha256':digest(Path(__file__))})
    (ROOT/'source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'cohorts':{k:v['source_events'] for k,v in cohorts.items()},
        'trajectory_panels':sum(v['trajectory_panels'] for v in cohorts.values()),'target_crops':sum(v['target_crops'] for v in cohorts.values())}))


if __name__=='__main__':prepare()
