"""Twelve actual source frames in four chronological three-panel images."""
import cv2
import numpy as np

from .evidence import EventEvidence
from .prepare import digest


class TimelineEvidence(EventEvidence):
    def pair_anchors(self,other_alias):
        if not self.allow_video: raise ValueError('Additional video frames are disabled in this condition')
        other=self.neighbour_aliases[other_alias]
        views=[]
        for name,event,color in [('A',self.event,(0,255,255)),('B',other,(255,255,0))]:
            for role,offset in [('CONTEXT',-.3),('ANCHOR',0.)]:
                t=max(0.,event['session_time_s']+offset)
                pixels,meta=self.store.frame(event['session'],t)
                if pixels.shape[:2]!=(480,640): raise ValueError('Anchor markers require the original calibrated view')
                pixels=pixels.copy()
                cv2.drawMarker(pixels,tuple(round(x) for x in event['target_xy']),color,cv2.MARKER_CROSS,16,1)
                cv2.rectangle(pixels,(0,0),(639,27),(0,0,0),-1)
                caption=f"EVENT {name} {role}  frame {meta['session_time_s']:.3f}s  event {event['session_time_s']:.3f}s"
                cv2.putText(pixels,caption,(6,19),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
                views.append((pixels,dict(meta,operation='event_bound_pair_frame',bound_event_id=event['event_id'],
                    bound_event_name=name,bound_event_role=role,bound_event_time_s=event['session_time_s'],
                    marked_original_xy=event['target_xy'])))
        views.sort(key=lambda x:(x[1]['session_time_s'],x[1]['bound_event_name'],x[1]['bound_event_role']))
        previous=list(self.visible);returned=[]
        for pixels,meta in views:
            key=f'v{len(self.items)}';path=self.output/f'{key}.jpg'
            if not cv2.imwrite(str(path),pixels,[cv2.IMWRITE_JPEG_QUALITY,95]): raise IOError('Failed to save bound event frame')
            self.items[key]=dict(meta,id=key,path=str(path),sha256=digest(path),width=640,height=480)
            returned.append(key)
        self.visible=returned
        self.trace.append({'action':'pair_anchors:'+other_alias,'previous_ids':previous,'returned_ids':returned,
            'source_frame_ids':sorted({meta['source_id'] for _,meta in views})})
        return [{k:self.items[key][k] for k in ('id','session_time_s','bound_event_name','bound_event_role','bound_event_time_s','marked_original_xy')}
                for key in self.visible]

    def timeline(self, other_alias=None):
        if not self.allow_video:
            raise ValueError('Additional video frames are disabled in this condition')
        center = self.event['session_time_s']
        duration = self.store.session_durations[self.event['session']]
        other = self.neighbour_aliases[other_alias] if other_alias else None
        if other:
            start = max(0.,center-3.,min(center,other['session_time_s'])-.6)
            end = min(duration-.04,center+3.,max(center,other['session_time_s'])+.6)
        else:
            end = min(duration-.04,center+.6)
            start = max(0.,end-2.2)
            end = min(duration-.04,max(end,start+2.2))
        decoded = [self.store.frame(self.event['session'],float(t)) for t in np.linspace(start,end,12)]
        if len({m['source_id'] for _,m in decoded}) != 12:
            raise ValueError('Timeline must contain twelve distinct source frames')
        previous = list(self.visible)
        views = []
        for offset in range(0,12,3):
            panels, sources = [],[]
            for index,(pixels,meta) in enumerate(decoded[offset:offset+3],offset+1):
                if pixels.shape[:2] != (480,640):
                    raise ValueError('Timeline markers require the calibrated original 640x480 view')
                pixels = pixels.copy()
                xy = tuple(round(x) for x in self.event['target_xy'])
                cv2.drawMarker(pixels,xy,(0,255,255),cv2.MARKER_CROSS,14,1)
                if other:
                    other_xy = tuple(round(x) for x in other['target_xy'])
                    cv2.drawMarker(pixels,other_xy,(255,255,0),cv2.MARKER_TILTED_CROSS,16,1)
                cv2.rectangle(pixels,(0,0),(639,23),(0,0,0),-1)
                caption = f"Panel {index}: session {meta['session_time_s']:.3f}s, target offset {meta['session_time_s']-center:+.3f}s"
                cv2.putText(pixels,caption,(5,16),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
                panels.append(pixels)
                sources.append(dict(meta,panel_number=index,panel_box_pixels=[0,(index-1)%3*480,640,((index-1)%3+1)*480]))
            sheet = np.concatenate(panels,axis=0)
            metadata = {'operation':'source_timeline_three_panels','session_time_s':sources[0]['session_time_s'],
                'panels':sources,'source_box_pixels':[0,0,640,480],
                'source_image_size':[640,480],'target_event_id':self.event['event_id'],
                'comparison_event_id':other['event_id'] if other else None,
                'candidate_track':None}
            key = f'v{len(self.items)}'
            path = self.output/f'{key}.jpg'
            if not cv2.imwrite(str(path),sheet,[cv2.IMWRITE_JPEG_QUALITY,95]):
                raise IOError('Failed to save timeline evidence')
            self.items[key] = dict(metadata,id=key,path=str(path),sha256=digest(path),
                                   width=sheet.shape[1],height=sheet.shape[0])
            views.append(key)
        self.visible = views
        self.trace.append({'action':'pair_timeline:'+other_alias if other_alias else 'timeline',
            'previous_ids':previous,'returned_ids':views,'source_frame_ids':[m['source_id'] for _,m in decoded]})
        return self.describe_timeline()

    def describe_timeline(self):
        return [{'image_id':key,'panels':[{'number':p['panel_number'],'clip_id':p['clip_id'],
                'clip_time_s':p['clip_time_s'],'session_time_s':p['session_time_s']} for p in self.items[key]['panels']]}
                for key in self.visible]
