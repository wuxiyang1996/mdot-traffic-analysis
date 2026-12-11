"""One shared detector, isolated camera trackers and explicit counting geometry."""
from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
import time
from types import SimpleNamespace

import av
import cv2
import numpy as np

from .common import save_json, timing
from ..measure import Hit, Track, match_frame

CLASSES = {2: 'passenger_vehicle', 3: 'motorcycle', 5: 'bus', 7: 'truck'}


class PTSTracker:
    """Reuse the project's motion/footpoint assignment with actual source time."""
    def __init__(self):
        self.active=[]
        self.next_id=1

    def update(self, boxes, t):
        observations=[Hit(np.asarray(row[:4],float),CLASSES[int(row[5])],float(row[4]),t,0,'live',t)
                      for row in boxes.data if row[4]>=.10 and row[3]>=125 and min(row[2]-row[0],row[3]-row[1])>1]
        self.active=[track for track in self.active if t-track.hits[-1].t<=.55]
        assigned=set();updated=[]
        for i,j in match_frame(self.active,observations,t):
            self.active[i].add(observations[j]);assigned.add(j);updated.append(self.active[i])
        for j,hit in enumerate(observations):
            if j not in assigned and hit.score>=.23:
                track=Track(self.next_id);self.next_id+=1;track.add(hit)
                self.active.append(track);updated.append(track)
        reverse={v:k for k,v in CLASSES.items()}
        return np.asarray([list(tr.hits[-1].box)+[tr.ident,tr.hits[-1].score,reverse[tr.hits[-1].label],0]
                           for tr in updated],np.float32)


def video_frames(path, hz, camera):
    with av.open(str(path)) as reader:
        first = last = None
        next_slot = 0
        for index, frame in enumerate(reader.decode(video=0)):
            if frame.pts is None:
                raise ValueError('Untimed source frame')
            stamp = float(frame.pts * frame.time_base)
            if first is None:
                first = stamp
            if last is not None and stamp <= last:
                raise ValueError('Non-monotonic source frame PTS')
            last = stamp
            t = stamp-first
            slot = int((t+1e-6)*hz)
            if slot < next_slot:
                continue
            next_slot = slot+1
            yield dict(camera=camera, frame=index, t_sec=t, pts_s=stamp,
                       image=frame.to_ndarray(format='bgr24'))


def merged_frames(cameras, capture_root, hz):
    heap = []
    for i, c in enumerate(cameras):
        iterator = video_frames(capture_root/c['key']/'window.mp4', hz, c['key'])
        first = next(iterator, None)
        if first:
            heapq.heappush(heap, (first['t_sec'], i, first, iterator))
    try:
        while heap:
            _, i, item, iterator = heapq.heappop(heap)
            yield item
            item = next(iterator, None)
            if item:
                heapq.heappush(heap, (item['t_sec'], i, item, iterator))
    finally:
        for _, _, _, iterator in heap:
            iterator.close()


def quality(path):
    frames = []
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        duration = float(stream.duration*stream.time_base)
        for sec in [duration*.1, duration*.5, duration*.9]:
            reader.seek(int(sec/stream.time_base)+(stream.start_time or 0), stream=stream)
            frame = next(reader.decode(stream))
            gray = frame.to_ndarray(format='gray')
            frames.append(dict(dark_fraction=float(np.mean(gray < 20)), mean_luma=float(gray.mean()),
                               spatial_std=float(gray.std())))
    # A daytime black/error feed must not be reported as zero traffic.
    bad = all(x['dark_fraction'] > .85 for x in frames)
    return dict(status='rejected_black_feed' if bad else 'usable', frames=frames)


class CameraTracker:
    def __init__(self, config, hz):
        self.config = config
        if config.get('tracker','pts_hungarian')=='bytetrack':
            from ultralytics.trackers.byte_tracker import BYTETracker
            self.tracker = BYTETracker(SimpleNamespace(track_high_thresh=.25, track_low_thresh=.10,
                                       new_track_thresh=.25, track_buffer=30, match_thresh=.8,
                                       fuse_score=True), frame_rate=hz)
        else:
            self.tracker = PTSTracker()
        self.last = {}
        self.counted = set()
        self.histories = defaultdict(list)
        self.events = []
        self.rows = []

    def update(self, item, boxes, out):
        cfg = self.config
        t = item['t_sec']
        image = item['image']
        tracked = self.tracker.update(boxes,t) if isinstance(self.tracker,PTSTracker) else self.tracker.update(boxes)
        for x1, y1, x2, y2, ident, score, cls, _ in tracked:
            ident = int(ident)
            anchor = np.array([(x1+x2)/2, y2])
            history = self.histories[ident]
            history.append(dict(t=t, x=float(anchor[0]), y=float(anchor[1]), score=float(score),
                                width=float(x2-x1),height=float(y2-y1),
                                category=CLASSES.get(int(cls), 'uncertain')))
            previous = self.last.get(ident)
            crossing = False
            cross_t = t
            if cfg['kind'] == 'freeway':
                gate = cfg['gate']
                if previous and 0 < t-previous['t'] <= .7:
                    a, b = previous['xy'], anchor
                    direction = gate.get('direction', 1)
                    if direction*(a[1]-gate['y']) < 0 <= direction*(b[1]-gate['y']):
                        ratio = (gate['y']-a[1])/(b[1]-a[1])
                        x = float(a[0]+ratio*(b[0]-a[0]))
                        crossing = gate['x'][0] <= x <= gate['x'][1]
                        cross_t = previous['t']+ratio*(t-previous['t'])
                        cross_x = x
            else:
                polygon = np.asarray(cfg['polygon'], dtype=np.float32)
                inside = cv2.pointPolygonTest(polygon, tuple(map(float, anchor)), True)
                old_inside = previous.get('inside', 0) if previous else 0
                crossing = bool(previous and t-previous['t'] <= .7 and old_inside < -3 and inside >= 3)
                # Keep the last confidently outside sample across the boundary band.
                if -3 <= inside < 3 and previous:
                    inside = old_inside
            self.last[ident] = dict(t=t, xy=anchor,
                                    inside=inside if cfg['kind']=='intersection' else None)
            if crossing and ident not in self.counted and len(history) >= 3:
                self.counted.add(ident)
                event_id = f"{cfg['key']}_{ident}"
                event = dict(event_id=event_id, camera=cfg['key'], kind=cfg['kind'], track_id=ident,
                             t_sec=float(cross_t), frame=item['frame'], detector_class=Counter(
                                 h['category'] for h in history).most_common(1)[0][0],
                             confidence=float(score), anchor_xy=anchor.tolist(),
                             speed_mph=None, speed_status='not_requested' if cfg['kind']=='intersection' else 'pending')
                if cfg['kind']=='freeway':
                    event['gate_x'] = cross_x
                    h, w = image.shape[:2]
                    pad_x, pad_y = .15*(x2-x1), .15*(y2-y1)
                    xa, ya = max(0,int(x1-pad_x)), max(0,int(y1-pad_y))
                    xb, yb = min(w,int(x2+pad_x)), min(h,int(y2+pad_y))
                    crop = image[ya:yb, xa:xb]
                    if crop.size:
                        path = out/'crops'/f'{event_id}.jpg'
                        path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(path), crop)
                        event['crop'] = str(path.resolve())
                self.events.append(event)
        self.rows.append(dict(frame=item['frame'], t_sec=t, detections=len(boxes), tracks=len(tracked),
                              cumulative_crossings=len(self.events)))

    def finalize(self):
        cfg = self.config
        for event in self.events:
            if cfg['kind'] != 'freeway':
                continue
            # Later segments can invalidate an earlier fit. Do not retain an
            # old numeric speed alongside a newly rejected status.
            event['speed_mph'] = None
            for field in ['speed_source','speed_trajectory_n','speed_span_s','speed_residual_p90_m']:
                event.pop(field,None)
            cal = cfg.get('speed')
            if not cal:
                event['speed_status'] = 'calibration_unavailable'
                continue
            points = [p for p in self.histories[event['track_id']] if
                      abs(p['t']-event['t_sec']) <= 3 and cal['valid_y'][0] <= p['y'] <= cal['valid_y'][1]]
            if cal.get('gate_x_range') and not cal['gate_x_range'][0] <= event['gate_x'] <= cal['gate_x_range'][1]:
                event['speed_status'] = 'outside_calibrated_lanes'
                continue
            if len(points) < 6 or points[-1]['t']-points[0]['t'] < .5:
                event['speed_status'] = 'insufficient_trajectory'
                continue
            ts = np.array([p['t'] for p in points])
            ys = np.array([p['y'] for p in points])
            if np.diff(ts).max() > .7 or abs(ys[-1]-ys[0]) < 25:
                event['speed_status'] = 'gapped_or_short_trajectory'
                continue
            if cal['method']=='vehicle_size_proxy':
                if event['detector_class']!='passenger_vehicle':
                    event['speed_status']='object_scale_unknown_vehicle_length'
                    continue
                xy=np.array([[p['x'],p['y']] for p in points])
                direction=xy[-1]-xy[0]
                direction=direction/max(np.linalg.norm(direction),1e-6)
                extent=np.median([abs(direction[0])*p['width']+abs(direction[1])*p['height'] for p in points])
                meters=(xy@direction)*cal['assumed_vehicle_length_m']/max(extent,1)
            elif cal['method']=='projective_y':
                meters = cal['A']+cal['B']/(ys-cal['h'])
            else:
                xy = np.array([[p['x'],p['y']] for p in points],np.float32)[None]
                transform = cv2.getPerspectiveTransform(np.array(cal['image_quad'],np.float32),
                    np.array([[0,0],[cal['lane_width_m'],0],[cal['lane_width_m'],cal['distance_m']],
                              [0,cal['distance_m']]],np.float32))
                meters = cv2.perspectiveTransform(xy,transform)[0,:,1]
            a,b = np.triu_indices(len(ts),1)
            keep = ts[b]-ts[a] >= .25
            slopes = (meters[b[keep]]-meters[a[keep]])/(ts[b[keep]]-ts[a[keep]])
            if not len(slopes):
                event['speed_status']='insufficient_time_span'
                continue
            slope=float(np.median(slopes))
            residual=meters-(np.median(meters-slope*ts)+slope*ts)
            mph=abs(slope)*2.2369362921
            if not np.isfinite(mph) or mph > 120 or np.percentile(abs(residual),90)>2.5:
                event['speed_status']='trajectory_fit_rejected'
                continue
            event.update(speed_mph=round(mph,2),speed_status=('rough_object_scale_proxy' if cal['method']=='vehicle_size_proxy' else 'provisional'),speed_source=cal['source'],
                         speed_trajectory_n=len(points),speed_span_s=float(ts[-1]-ts[0]),
                         speed_residual_p90_m=float(np.percentile(abs(residual),90)))
        return self.events


class Detector:
    def __init__(self, weights, device='0', imgsz=640):
        from ultralytics import YOLO
        self.device, self.imgsz = device, imgsz
        self.model = YOLO(str(weights))
        self.predict([np.zeros((480,640,3),np.uint8)])

    def predict(self, images):
        return self.model.predict(images,imgsz=self.imgsz,rect=False,conf=.10,iou=.55,
                                  classes=list(CLASSES),agnostic_nms=True,device=self.device,
                                  half=True,verbose=False,max_det=120)

    def run(self, cameras, capture_root, out, batch_size=16, hz=10):
        out.mkdir(parents=True,exist_ok=False)
        trackers={c['key']:CameraTracker(c,hz) for c in cameras}
        batch=[]; latencies=[]; frames=0; first_result=None
        start=time.perf_counter()
        def flush():
            nonlocal frames,first_result
            tick=time.perf_counter()
            results=self.predict([f['image'] for f in batch])
            for item,result in zip(batch,results):
                trackers[item['camera']].update(item,result.boxes.cpu().numpy(),out)
            elapsed=time.perf_counter()-tick
            latencies.append(elapsed)
            frames+=len(batch)
            if first_result is None:first_result=time.perf_counter()-start
            batch.clear()
        for item in merged_frames(cameras,capture_root,hz):
            batch.append(item)
            if len(batch)>=batch_size:flush()
        if batch:flush()
        events=[]
        for tracker in trackers.values():events.extend(tracker.finalize())
        seconds=time.perf_counter()-start
        durations={c['key']:json.loads((capture_root/c['key']/'capture.json').read_text())['video_metadata']['duration_s'] for c in cameras}
        summary=dict(batch_size=batch_size,hz=hz,imgsz=self.imgsz,wall_s=seconds,frames=frames,
                     tracker='source_PTS_Hungarian_footpoint',
                     frames_per_minute=frames*60/seconds,video_minutes_per_minute=sum(durations.values())/seconds,
                     sixty_second_camera_windows_per_minute=sum(durations.values())/seconds,
                     first_batch_response_s=first_result,batch_latency=timing(latencies),
                     latency_definition='Offline replay detector+tracking batch service time; excludes HLS lag and queue wait',
                     cameras={c['key']:dict(duration_s=durations[c['key']],
                       sampled_frames=len(trackers[c['key']].rows),crossings=len(trackers[c['key']].events),
                       flow_vehicles_per_minute=len(trackers[c['key']].events)*60/durations[c['key']],
                       type_counts=dict(Counter(e['detector_class'] for e in trackers[c['key']].events)) if c['kind']=='freeway' else None,
                       provisional_speed_count=sum(e['speed_mph'] is not None for e in trackers[c['key']].events)) for c in cameras})
        save_json(out/'events.json',events)
        save_json(out/'summary.json',summary)
        for key,tracker in trackers.items():
            save_json(out/f'{key}_frames.json',tracker.rows)
            save_json(out/f'{key}_trajectories.json',dict(tracker.histories))
        return events,summary
