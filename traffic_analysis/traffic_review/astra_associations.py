"""Prepare source-event identity questions, separately from full-clip blind references."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .prepare_workload import initial_frames


def prepare(package,selected_clips=None):
    manifest=json.loads((package/'manifest.json').read_text())
    candidate_inputs=json.loads((package/'candidate_inputs.json').read_text())
    store=SourceStore(candidate_inputs['source_data'])
    clip_ids={c['clip_id'] for c in manifest['clips']}
    if selected_clips is not None and not set(selected_clips)<=clip_ids:
        raise ValueError('Association selection must use frozen reference clips')
    groups=defaultdict(set)
    for identity,event in store.events.items():
        if event['clip_id'] in clip_ids:groups[event['clip_id']].add(identity)
    pairs=json.loads((package/'pairs/inputs.json').read_text())['pairs']
    for pair in pairs:
        for here,other in ((pair['event_a'],pair['event_b']),(pair['event_b'],pair['event_a'])):
            if store.events[here]['clip_id'] in clip_ids:groups[store.events[here]['clip_id']].add(other)
    for clip,identities in groups.items():
        if selected_clips is not None and clip not in selected_clips:continue
        output=package/clip/'associations'
        if (output/'inputs.json').exists():raise ValueError('Association input packet is frozen')
        items=[]
        for identity in sorted(identities,key=lambda key:store.events[key]['session_time_s']):
            event=store.events[identity]
            evidence=EventEvidence(store,identity,output/'images'/identity.replace(':','_'),
                {'images':[],'image_sha256':[],'frame_times_s':[]})
            sources=initial_frames(evidence);cards=[]
            for frame in sources:
                pixels=cv2.imread(frame['path']);header=np.zeros((28,640,3),np.uint8)
                cv2.putText(header,f"{identity}  session {frame['session_time_s']:.3f}s",(5,19),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                cards.append(np.concatenate([header,pixels],axis=0))
            sheet=np.concatenate([np.concatenate(cards[:2],axis=1),np.concatenate(cards[2:],axis=1)],axis=0)
            image=output/'images'/identity.replace(':','_')/'contact.jpg'
            if not cv2.imwrite(str(image),sheet,[cv2.IMWRITE_JPEG_QUALITY,96]):raise IOError('Cannot save association evidence')
            items.append({'event_id':identity,'event_clip_id':event['clip_id'],
                'target_session_time_s':event['session_time_s'],'target_clip_time_s':event['target_time_s'],
                'target_xy':event['target_xy'],'primary_clip_id':clip,'within_primary_clip':event['clip_id']==clip,
                'sheet':str(image.resolve()),'sheet_sha256':digest(image),'frames':sources})
        reference=package/clip/'astra_reference.json'
        packet={'primary_clip_id':clip,'reference_kind':'astra_source_event_association',
            'reference_full_clip_file':str(reference.resolve()),'reference_sha256':digest(reference),
            'source_manifest_sha256':digest(store.data_dir/'source_events.json'),
            'candidate_model_outputs_supplied':False,'historical_labels_supplied':False,
            'detector_proposals_supplied':True,'items':items,
            'limits':'Secondary association stage sees source event anchors. Original full-clip enumeration was blind to these proposals. Unmatched units must not automatically be called false triggers.'}
        (output/'inputs.json').write_text(json.dumps(packet,indent=2)+'\n')
    return {clip:len(identities) for clip,identities in groups.items()
            if selected_clips is None or clip in selected_clips}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=Path('traffic_analysis/traffic_review_data/astra_validation_v1'))
    p.add_argument('--clips',nargs='+')
    a=p.parse_args()
    print(json.dumps(prepare(a.package,a.clips),indent=2))
