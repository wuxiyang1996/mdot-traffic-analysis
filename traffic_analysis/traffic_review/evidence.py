"""Source video/track tools with real presentation timestamps and bounded access."""
import bisect
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np

from ..agentic_review.tools import safe_path
from ..measure import session as clip_session
from .prepare import digest, read_csv


class SourceStore:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.source = json.loads((self.data_dir/'source_events.json').read_text())
        self.root = Path(self.source['asset_root'])
        self.events = {e['event_id']:e for e in self.source['events']}
        receipt = json.loads((self.data_dir/'track_bank_receipt.json').read_text())
        bank = safe_path(self.root,receipt['path'])
        if digest(bank) != receipt['sha256']:
            raise ValueError('Track bank checksum mismatch')
        self.track_bank_sha256 = receipt['sha256']
        self.tracks = json.loads(gzip.decompress(bank.read_bytes()))['tracks']
        self.track_times = {key:[p['session_time_s'] for p in points] for key,points in self.tracks.items()}
        self.track_sessions = defaultdict(list)
        for key in self.tracks:
            self.track_sessions[key.split(':')[0]].append(key)
        index = self.artifact_path('clip_index', 'MDOT_CHART/video_index.csv')
        video_root = Path(self.source.get('video_root', 'MDOT_CHART'))
        clips = [c for c in read_csv(index)
                 if c['camera_id'] == self.source['camera_id']]
        if not clips or len({c['clip_id'] for c in clips}) != len(clips):
            raise ValueError('Source index needs unique clips for the requested camera')
        clips.sort(key=lambda c:(clip_session(c),c['received_et']))
        self.clips, self.session_clips, clocks = {}, defaultdict(list), defaultdict(float)
        for c in clips:
            s = clip_session(c)
            item = {'clip_id':c['clip_id'],'session':s,'offset_s':clocks[s],
                    'duration_s':float(c['duration_s']),'video':str(video_root/c['relative_file']),
                    'sha256':c['sha256']}
            safe_path(self.root,item['video'])
            self.clips[c['clip_id']] = item
            self.session_clips[s].append(item)
            clocks[s] += item['duration_s']
        self.session_durations = dict(clocks)
        self.verified = set()
        for e in self.events.values():
            expected = self.clips[e['clip_id']]['offset_s']+e['target_time_s']
            if abs(expected-e['session_time_s']) > .002:
                raise ValueError('Session clocks disagree with the original event ledger')

    def artifact_path(self, name, default):
        """Resolve a dataset-bound index, pose or speed artifact without mixing ledgers."""
        record = self.source.get('artifacts', {}).get(name)
        if record is None:
            return safe_path(self.root, default)
        path = safe_path(self.root, record['path'])
        if digest(path) != record['sha256']:
            raise ValueError('Source artifact checksum mismatch: ' + name)
        return path

    def resolve_time(self, session, time_s):
        if not math.isfinite(time_s) or not 0 <= time_s < self.session_durations[session]:
            raise ValueError('Requested frame is outside this continuous recording session')
        for c in self.session_clips[session]:
            if c['offset_s'] <= time_s < c['offset_s']+c['duration_s']:
                return c, time_s-c['offset_s']
        raise ValueError('No source clip contains the requested time')

    def frame(self, session, time_s):
        clip, local = self.resolve_time(session,time_s)
        path = safe_path(self.root,clip['video'])
        if clip['clip_id'] not in self.verified:
            if digest(path) != clip['sha256']:
                raise ValueError('Source video checksum mismatch')
            self.verified.add(clip['clip_id'])
        with av.open(str(path)) as reader:
            stream = reader.streams.video[0]
            stream.thread_type = 'AUTO'
            first = next(reader.decode(stream))
            if first.pts is None:
                raise ValueError('Source frame lacks a presentation timestamp')
            origin = first.pts*first.time_base
            reader.seek(int((float(origin)+local)/float(stream.time_base)),stream=stream,backward=True,any_frame=False)
            before, chosen = None, None
            for frame in reader.decode(stream):
                if frame.pts is None:
                    raise ValueError('Source frame lacks a presentation timestamp')
                t = float(frame.pts*frame.time_base-origin)
                if t >= local:
                    chosen = (frame,t)
                    if before is not None and local-before[1] <= t-local:
                        chosen = before
                    break
                before = (frame,t)
            if chosen is None:
                chosen = before
            if chosen is None or abs(chosen[1]-local) > .12:
                raise ValueError('No nearby decoded frame at the requested timestamp')
            frame,t = chosen
            pixels = frame.to_ndarray(format='bgr24')
            record = {'clip_id':clip['clip_id'],'video':clip['video'],'video_sha256':clip['sha256'],
                      'pts':frame.pts,'time_base':[frame.time_base.numerator,frame.time_base.denominator],
                      'source_id':f"{clip['sha256']}:{frame.pts}", 'clip_time_s':t,
                      'session_time_s':clip['offset_s']+t,'requested_session_time_s':time_s,
                      'source_box_pixels':[0,0,pixels.shape[1],pixels.shape[0]],
                      'operation':'decoded_original_frame'}
        return pixels,record

    def track_box(self, track_id, time_s):
        points, times = self.tracks[track_id], self.track_times[track_id]
        idx = bisect.bisect_left(times,time_s)
        if 0 < idx < len(points) and times[idx]-times[idx-1] <= .25:
            a,b = points[idx-1],points[idx]
            fraction = (time_s-a['session_time_s'])/(b['session_time_s']-a['session_time_s'])
            box = [(1-fraction)*x+fraction*y for x,y in zip(a['box_pixels'],b['box_pixels'])]
            return box, {'method':'interpolated_detector_box','source_times_s':[times[idx-1],times[idx]],
                         'score':min(a['detector_score'],b['detector_score'])}
        candidates = [p for j in (idx-1,idx) if 0 <= j < len(points) for p in [points[j]]]
        nearest = min(candidates,key=lambda p:abs(p['session_time_s']-time_s))
        if abs(nearest['session_time_s']-time_s) > .12:
            raise ValueError('No detector box close enough to this frame; extrapolation is disabled')
        return nearest['box_pixels'], {'method':'nearest_detector_box','source_times_s':[nearest['session_time_s']],
                                      'score':nearest['detector_score']}

    def candidates(self, event, limit=3):
        x,y = event['target_xy']
        target = event['session_time_s']
        associated = event['track_association']['track_id']
        associated = f"{event['session']}:{associated}" if associated else None
        ranked = []
        for key in self.track_sessions[event['session']]:
            times = self.track_times[key]
            if target < times[0]-.12 or target > times[-1]+.12:
                continue
            try:
                box,provenance = self.track_box(key,target)
            except ValueError:
                continue
            left,top,right,bottom = box
            dx,dy = max(left-x,0,x-right),max(top-y,0,y-bottom)
            if key != associated and (dx > 30 or dy > 35):
                continue
            distance = math.hypot(dx/30,dy/35) + .25*abs((left+right)/2-x)/max(right-left,20)
            ranked.append((0 if key==associated else 1,distance,key,box,provenance))
        ranked.sort()
        return [{'alias':f'T{i+1}','track_id':key,'box_at_target':box,
                 'automatic_association':key==associated,'identity_verified':False,
                 'geometry_source':provenance}
                for i,(_,_,key,box,provenance) in enumerate(ranked[:limit])]


class EventEvidence:
    def __init__(self, store, event_id, output, initial=None, allow_video=True):
        self.store, self.event = store,store.events[event_id]
        self.output = Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.items, self.visible, self.trace = {},[],[]
        self.allow_video = allow_video
        self.tracks = store.candidates(self.event)
        self.neighbours = [store.events[key] for key in self.event['nearby_event_ids'][:6]]
        self.neighbour_aliases = {f'E{i+1}':e for i,e in enumerate(self.neighbours)}
        if initial is not None:
            for i,relative in enumerate(initial['images']):
                path = safe_path(store.root,relative)
                if digest(path) != initial['image_sha256'][i]:
                    raise ValueError('Initial benchmark image checksum mismatch')
                pixels = cv2.imread(str(path))
                t = initial['frame_times_s'][i]
                metadata = {'clip_id':self.event['clip_id'],'clip_time_s':t,
                            'session_time_s':store.clips[self.event['clip_id']]['offset_s']+t,
                            'source_id':f"initial:{self.event['clip_id']}:{t:.6f}",
                            'source_box_pixels':[0,0,pixels.shape[1],pixels.shape[0]],'operation':'original_benchmark_image',
                            'path':str(path),'sha256':digest(path)}
                if initial.get('frame_sources'):
                    frame_source = initial['frame_sources'][i]
                    clip = store.clips[frame_source['clip_id']]
                    if clip['session'] != self.event['session'] or abs(
                            clip['offset_s']+t-frame_source['session_time_s']) > .002:
                        raise ValueError('Initial image source crosses sessions or has an inconsistent clock')
                    metadata.update({k:frame_source[k] for k in ('clip_id','session_time_s','source_id','pts','time_base','video_sha256')
                                     if k in frame_source})
                key = f'v{len(self.items)}'
                self.items[key] = dict(metadata,id=key,width=pixels.shape[1],height=pixels.shape[0])
                self.visible.append(key)
        else:
            self.sample_offsets([-.6,0,.6,1.2],initial=True)
        self.initial_ids = list(self.visible)

    def _save(self,pixels,metadata,mark=True):
        pixels = pixels.copy()
        if mark:
            xy = tuple(round(x) for x in self.event['target_xy'])
            cv2.drawMarker(pixels,xy,(0,255,255),cv2.MARKER_CROSS,14,1)
        stamp = f"t={metadata['session_time_s']:.3f}s  target={self.event['session_time_s']:.3f}s"
        cv2.putText(pixels,stamp,(6,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1,cv2.LINE_AA)
        key = f'v{len(self.items)}'
        path = self.output/f'{key}.jpg'
        if not cv2.imwrite(str(path),pixels,[cv2.IMWRITE_JPEG_QUALITY,95]):
            raise IOError('Failed to save evidence frame')
        self.items[key] = dict(metadata,id=key,path=str(path),sha256=digest(path),
                              width=pixels.shape[1],height=pixels.shape[0])
        return key

    def paths(self):
        return [self.items[key]['path'] for key in self.visible]

    def describe(self):
        keys = ('id','clip_id','session_time_s','source_box_pixels','operation','candidate_track')
        return [{k:self.items[key][k] for k in keys if k in self.items[key]} for key in self.visible]

    def _times(self,times,operation):
        if not self.allow_video:
            raise ValueError('Additional video frames are disabled in this condition')
        center = self.event['session_time_s']
        if not 1 <= len(times) <= 4 or any(not math.isfinite(t) or abs(t-center)>3 for t in times):
            raise ValueError('Request 1-4 source times within three seconds of this event')
        decoded = [self.store.frame(self.event['session'],t) for t in sorted(times)]
        if len({r['source_id'] for _,r in decoded}) != len(decoded):
            raise ValueError('Requested times resolve to duplicate source frames')
        self.visible = [self._save(pixels,dict(meta,operation=operation)) for pixels,meta in decoded]
        return self.describe()

    def sample_offsets(self,offsets,initial=False):
        if not isinstance(offsets,list) or any(not isinstance(x,(int,float)) for x in offsets):
            raise ValueError('Offsets must be numeric')
        return self._times([self.event['session_time_s']+x for x in offsets],
                           'initial_source_frames' if initial else 'additional_source_frames')

    def compare_event(self,alias):
        other = self.neighbour_aliases[alias]
        center = self.event['session_time_s']
        times = sorted({other['session_time_s']-.2,other['session_time_s']+.2,center-.2,center+.2})
        times = [t for t in times if abs(t-center)<=3 and 0<=t<self.store.session_durations[self.event['session']]]
        return self._times(times,f'compare_target_with_candidate_{alias}')

    def inspect_track(self,alias):
        if not self.allow_video:
            raise ValueError('Track-frame retrieval is disabled in this condition')
        candidate = next(t for t in self.tracks if t['alias']==alias)
        points = [p for p in self.store.tracks[candidate['track_id']]
                  if abs(p['session_time_s']-self.event['session_time_s'])<=1.2]
        def score(p):
            x1,y1,x2,y2 = p['box_pixels']
            clipped = x1<2 or y1<2 or x2>638 or y2>478
            return (x2-x1)*(y2-y1)*p['detector_score']*(.25 if clipped else 1)
        selected = []
        for p in sorted(points,key=score,reverse=True):
            if all(abs(p['session_time_s']-q['session_time_s'])>=.18 for q in selected):
                selected.append(p)
            if len(selected)==3:
                break
        if not selected:
            raise ValueError('No usable detector samples for this candidate track')
        context,meta = self.store.frame(self.event['session'],self.event['session_time_s'])
        views = [(context,meta,True)]
        for point in selected:
            pixels,meta = self.store.frame(self.event['session'],point['session_time_s'])
            box,provenance = self.store.track_box(candidate['track_id'],meta['session_time_s'])
            x1,y1,x2,y2 = box
            px,py = max(16,(x2-x1)*.25),max(12,(y2-y1)*.25)
            left,top = max(0,math.floor(x1-px)),max(0,math.floor(y1-py))
            right,bottom = min(pixels.shape[1],math.ceil(x2+px)),min(pixels.shape[0],math.ceil(y2+py))
            crop = pixels[top:bottom,left:right]
            if crop.size==0:
                continue
            scale = min(2,640/crop.shape[1],480/crop.shape[0])
            crop = cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)),interpolation=cv2.INTER_CUBIC)
            views.append((crop,dict(meta,source_box_pixels=[left,top,right,bottom],
                                   operation='candidate_track_crop_interpolation_only',candidate_track=alias,
                                   track_geometry=provenance,identity_verified=False),False))
        views.sort(key=lambda view:view[1]['session_time_s'])
        self.visible = [self._save(pixels,meta,mark) for pixels,meta,mark in views]
        return self.describe()

    def execute(self,action):
        before = list(self.visible)
        if action=='earlier':
            result = self.sample_offsets([-1.2,-.8,-.4,0])
        elif action=='later':
            result = self.sample_offsets([0,.4,.8,1.2])
        elif action.startswith('track:'):
            result = self.inspect_track(action.split(':',1)[1])
        elif action.startswith('compare:'):
            result = self.compare_event(action.split(':',1)[1])
        else:
            raise ValueError('Unsupported evidence action')
        self.trace.append({'action':action,'previous_ids':before,'returned_ids':list(self.visible)})
        return result
