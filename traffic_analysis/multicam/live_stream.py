"""Independent live HLS producers and one bounded, resident GPU analysis worker."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from queue import Empty, Queue
import time

import av
import torch

from ..chart_stream import CATALOG, capture, fetch, select_camera, utc
from .common import GPUMonitor, save_json, timing
from .engine import CameraTracker, Detector, quality
from .gemma import GemmaReviewer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('cameras.json'))
    p.add_argument('--cameras',nargs='+',help='Camera keys; omitted uses cameras with live_enabled=true')
    p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--precision',choices=['bf16','nf4'],default='bf16')
    p.add_argument('--soft-tokens',type=int,choices=[70,280],default=280)
    p.add_argument('--gemma-batch',type=int,default=8)
    p.add_argument('--prefetch',action='store_true',help='Prepare one following crop batch on CPU during GPU inference')
    p.add_argument('--queue-segments',type=int,default=15)
    a=p.parse_args()
    if not 10<=a.seconds<=240 or a.queue_segments<1 or a.gemma_batch<1:p.error('Invalid bounded acquisition, queue or batch length')
    a.output.mkdir(parents=True,exist_ok=False)
    config=json.loads(a.config.read_text())
    cameras=[c for c in config['cameras'] if c['key'] in a.cameras] if a.cameras else [c for c in config['cameras'] if c.get('live_enabled',True)]
    if not cameras or (a.cameras and set(a.cameras)!={c['key'] for c in cameras}):p.error('Unknown or empty camera selection')
    config['cameras']=cameras
    by_id={c['id']:c for c in cameras}
    project=Path(__file__).resolve().parents[2]
    report=dict(status='starting',config=config,started_utc=utc(),accuracy_evaluated=False,
                camera_exposure_latency_measurable=False,
                latency_definition='Segment received by this host -> final Gemma result for that segment; camera-side HLS delay is excluded',
                queue_capacity_segments=a.queue_segments,image_soft_tokens=a.soft_tokens,
                precision=a.precision,gemma_batch_size=a.gemma_batch,cpu_prefetch=a.prefetch,
                gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    monitor=GPUMonitor().start();startup=time.perf_counter()
    queue=Queue(maxsize=a.queue_segments)
    try:
        reviewer=GemmaReviewer(project/'.models/Gemma-4-12B',a.precision);reviewer.soft_tokens=a.soft_tokens
        report['checkpoint']=reviewer.checkpoint
        detector=Detector(project/'.models/yolo11s.pt')
        report['startup_s']=time.perf_counter()-startup
        trackers={c['key']:CameraTracker(c,10) for c in cameras}
        origins={};previous_pts={};next_slot={c['key']:0 for c in cameras};last_sequence={}
        frames=0;batch_times=[];segment_times=[];queue_waits=[];service_times=[];review_times=[]
        reviews=[];records=[];peak_queue=0;first_result=None
        capture_root=a.output/'capture';capture_root.mkdir()
        analysis=a.output/'analysis';analysis.mkdir()
        catalog=fetch(CATALOG);available=json.loads(catalog)['data']
        capture_start=time.perf_counter();report['capture_started_utc']=utc()

        def enqueue(item):
            # Backpressure is bounded. A persistent overload is a visible failure,
            # never an unbounded memory queue or a silently dropped video segment.
            queue.put(item,timeout=20)

        with ThreadPoolExecutor(max_workers=len(cameras)) as pool, (a.output/'updates.jsonl').open('w') as journal:
            futures={c['key']:pool.submit(capture,select_camera(available,c['id']),a.seconds,
                         capture_root/c['key'],catalog,enqueue) for c in cameras}
            while not all(f.done() for f in futures.values()) or not queue.empty():
                try:item=queue.get(timeout=.2)
                except Empty:continue
                peak_queue=max(peak_queue,queue.qsize()+1)
                processing_start=time.perf_counter()
                key=by_id[item['camera_id']]['key'];tracker=trackers[key]
                if key in last_sequence and item['sequence']!=last_sequence[key]+1:
                    raise ValueError(f'Segment sequence gap in {key}')
                last_sequence[key]=item['sequence']
                queue_waits.append(processing_start-item['received_monotonic'])
                before=len(tracker.events);batch=[];segment_frames=0

                def flush():
                    nonlocal frames,segment_frames
                    tick=time.perf_counter()
                    predictions=detector.predict([x['image'] for x in batch])
                    for frame,result in zip(batch,predictions):
                        tracker.update(frame,result.boxes.cpu().numpy(),analysis)
                    batch_times.append(time.perf_counter()-tick)
                    frames+=len(batch);segment_frames+=len(batch);batch.clear()

                with av.open(io.BytesIO(item['data']),format='mpegts') as container:
                    for index,frame in enumerate(container.decode(video=0)):
                        if frame.pts is None:raise ValueError('Untimed live frame')
                        expected=by_id[item['camera_id']]
                        if (frame.width,frame.height)!=(expected['width'],expected['height']):
                            raise ValueError(f'Camera dimensions changed in {key}; geometry invalid')
                        stamp=float(frame.pts*frame.time_base)
                        if key in previous_pts and stamp<=previous_pts[key]:
                            raise ValueError(f'Non-monotonic source PTS in {key}')
                        previous_pts[key]=stamp;origins.setdefault(key,stamp)
                        relative=stamp-origins[key];slot=int((relative+1e-6)*10)
                        if slot<next_slot[key]:continue
                        next_slot[key]=slot+1
                        batch.append(dict(camera=key,t_sec=relative,pts_s=stamp,
                                          frame=item['sequence']*10000+index,
                                          image=frame.to_ndarray(format='bgr24')))
                        if len(batch)>=16:flush()
                    if batch:flush()
                tracker.finalize()
                new=tracker.events[before:]
                reviewable=[e for e in new if 'crop' in e]
                reviewed={}
                for result,latency in reviewer.classify_many(reviewable,a.gemma_batch,a.prefetch):
                    reviews.extend(result);review_times.append(latency)
                    reviewed.update({r['event_id']:r for r in result})
                for event in reviewable:event['gemma_class']=reviewed[event['event_id']]['gemma_class']
                finished=time.perf_counter();latency=finished-item['received_monotonic']
                segment_times.append(latency);service_times.append(finished-processing_start)
                if first_result is None:first_result=finished-capture_start
                record=dict(camera=key,sequence=item['sequence'],source_duration_s=item['duration_s'],
                            frames=segment_frames,queue_wait_s=processing_start-item['received_monotonic'],
                            service_s=finished-processing_start,receipt_to_result_s=latency,
                            total_crossings=len(tracker.events),new_events=json.loads(json.dumps(new)),published_utc=utc())
                records.append(record);journal.write(json.dumps(record)+'\n');journal.flush()
                queue.task_done()
            failures=[]
            for key,future in futures.items():
                try:future.result()
                except Exception as error:failures.append(dict(camera=key,error=str(error)))
            report['capture_failures']=failures
            if failures:raise RuntimeError('One or more camera producers failed; see preserved segment journal')
        wall=time.perf_counter()-capture_start
        health={c['key']:quality(capture_root/c['key']/'window.mp4') for c in cameras}
        report['health']=health
        if any(h['status']!='usable' for h in health.values()):raise RuntimeError('Captured camera failed image health check')
        events=[]
        for tracker in trackers.values():events.extend(tracker.finalize())
        duration=sum(r['source_duration_s'] for r in records)
        report.update(status='completed',completed_utc=utc(),live_wall_s=wall,source_video_seconds=duration,
                      frames=frames,completed_frames_per_minute=frames*60/wall,
                      camera_minutes_completed_per_minute=duration/wall,
                      crossing_records=len(events),reviewed_freeway_vehicles=len(reviews),
                      completed_vehicle_reviews_per_minute=len(reviews)*60/wall,
                      first_result_after_capture_request_s=first_result,queue_peak_segments=peak_queue,
                      segment_receipt_to_result=timing(segment_times),segment_queue_wait=timing(queue_waits),
                      segment_service=timing(service_times),detector_batch_response=timing(batch_times),
                      gemma_batch_response=timing([r['response_s'] for r in review_times]),
                      all_segments_processed=len(records),all_segments_timed=True,
                      cameras={k:dict(crossings=len(t.events),last_source_t_sec=t.rows[-1]['t_sec'],sampled_frames=len(t.rows),
                                      speed_statuses=dict(Counter(e['speed_status'] for e in t.events))) for k,t in trackers.items()})
        save_json(a.output/'final_events.json',events);save_json(a.output/'reviews.json',reviews)
        save_json(a.output/'segments.json',records)
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['gpu_memory']=monitor.stop();report['total_wall_s']=time.perf_counter()-startup
        save_json(a.output/'live_result.json',report)
    print(json.dumps({k:report[k] for k in ['status','live_wall_s','completed_frames_per_minute',
            'camera_minutes_completed_per_minute','segment_receipt_to_result','queue_peak_segments']}),flush=True)


if __name__=='__main__':main()
