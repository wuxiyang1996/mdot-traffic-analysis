"""Benchmark five real camera captures with detector and resident Gemma models."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import torch

from .common import GPUMonitor, save_json
from .engine import Detector, quality
from .gemma import GemmaReviewer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('cameras.json'))
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--precision',choices=['bf16','nf4'],default='bf16')
    p.add_argument('--events',type=Path,help='Reuse the identical crop/event set for precision comparison')
    p.add_argument('--hz',type=int,default=10)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--gemma-batches',type=int,nargs='+',default=[1,8])
    p.add_argument('--pipeline-batch',type=int,default=8,help='0 chooses the fastest measured Gemma batch')
    p.add_argument('--prefetch',action='store_true',help='Overlap one CPU image-preparation batch with GPU inference')
    p.add_argument('--end-to-end',action='store_true',help='Also time one complete decode-to-final-review replay')
    p.add_argument('--test-70-tokens',action='store_true',help='Benchmark a reduced visual-token budget, then use it for final replay')
    a=p.parse_args()
    if min(a.gemma_batches)<1 or a.pipeline_batch<0:p.error('Invalid batch size')
    a.output.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    cameras=json.loads(a.config.read_text())['cameras']
    health={c['key']:quality(a.capture/c['key']/'window.mp4') for c in cameras}
    save_json(a.output/'health.json',health)
    for c in cameras:
        metadata=json.loads((a.capture/c['key']/'capture.json').read_text())['video_metadata']
        if (metadata['width'],metadata['height']) != (c['width'],c['height']):
            raise ValueError(f"Camera dimensions changed: {c['key']}")
    if any(v['status']!='usable' for v in health.values()):
        raise ValueError('Unusable feed; refusing to report it as zero traffic')
    monitor=GPUMonitor().start()
    root=Path(__file__).resolve().parents[2]
    report=dict(precision=a.precision,config=json.loads(a.config.read_text()),accuracy_evaluated=False,
                benchmark_kind='offline_replay_of_real_HLS_captures',
                gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                versions={m:importlib.metadata.version(m) for m in ['torch','transformers','ultralytics','av','bitsandbytes']})
    try:
        print('Loading resident Gemma',a.precision,flush=True)
        reviewer=GemmaReviewer(root/'.models/Gemma-4-12B',a.precision)
        print('Loading detector alongside Gemma',flush=True)
        detector=Detector(root/'.models/yolo11s.pt')
        report['co_resident_torch_allocated_bytes']=[torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())]
        report['startup_s']=time.perf_counter()-start
        if not a.events:
            report['detector_runs']=[]
            for batch in [1,16]:
                for repeat in range(a.repeats):
                    events,summary=detector.run(cameras,a.capture,a.output/f'detector_batch{batch}_repeat{repeat}',batch,a.hz)
                    report['detector_runs'].append(dict(summary,repeat=repeat))
                    print(json.dumps(dict(stage='detector',batch=batch,repeat=repeat,wall_s=summary['wall_s'],
                                          frames_per_minute=summary['frames_per_minute'])),flush=True)
            event_path=a.output/f'detector_batch16_repeat{a.repeats-1}/events.json'
        else:
            event_path=a.events
            # Measure the detector with the quantized model co-resident too.
            _,summary=detector.run(cameras,a.capture,a.output/'detector_batch16_repeat0',16,a.hz)
            report['detector_runs']=[dict(summary,repeat=0)]
        events=json.loads(event_path.read_text())
        report['review_event_path']=str(event_path.resolve())
        report['gemma_runs']=reviewer.benchmark(events,a.output/'gemma',batch_sizes=a.gemma_batches,repeats=a.repeats,prefetch=a.prefetch)
        pipeline_batch=a.pipeline_batch
        if not pipeline_batch:
            rates={b:sum(r['vehicles'] for r in report['gemma_runs'] if r['batch_size']==b)/
                     sum(r['wall_s'] for r in report['gemma_runs'] if r['batch_size']==b) for b in a.gemma_batches}
            pipeline_batch=max(rates,key=rates.get)
        if a.test_70_tokens:
            reviewer.soft_tokens=70
            report['gemma_70_runs']=reviewer.benchmark(events,a.output/'gemma70',batch_sizes=(8,),repeats=a.repeats)
        if a.end_to_end:
            tick=time.perf_counter()
            final_events,detector_stats=detector.run(cameras,a.capture,a.output/'pipeline',16,a.hz)
            reviewable=[e for e in final_events if 'crop' in e]
            reviews=[];latencies=[]
            for result,latency in reviewer.classify_many(reviewable,pipeline_batch,a.prefetch):
                reviews.extend(result);latencies.append(latency)
            by_id={r['event_id']:r for r in reviews}
            for event in final_events:
                if event['event_id'] in by_id:
                    event['gemma_class']=by_id[event['event_id']]['gemma_class']
            pipeline_wall=time.perf_counter()-tick
            duration=sum(c['duration_s'] for c in detector_stats['cameras'].values())
            pipeline=dict(wall_s=pipeline_wall,source_video_seconds=duration,
                          precision=a.precision,image_soft_tokens=reviewer.soft_tokens,gemma_batch_size=pipeline_batch,cpu_prefetch=a.prefetch,
                          frames=detector_stats['frames'],frames_per_minute=detector_stats['frames']*60/pipeline_wall,
                          sixty_second_camera_windows_per_minute=duration/pipeline_wall,
                          observed_crossing_records=len(final_events),reviewed_freeway_vehicles=len(reviews),
                          crossing_records_per_minute=len(final_events)*60/pipeline_wall,
                          latency_definition='Actual offline decode->detection->tracking->speed->Gemma completion; startup and HLS capture excluded',
                          review_batches=latencies)
            save_json(a.output/'pipeline/final_events.json',final_events)
            save_json(a.output/'pipeline/reviews.json',reviews)
            save_json(a.output/'pipeline/end_to_end.json',pipeline)
            report['end_to_end']=pipeline
        report['status']='completed'
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['gpu_memory']=monitor.stop()
        report['wall_s']=time.perf_counter()-start
        save_json(a.output/'benchmark.json',report)


if __name__=='__main__':main()
