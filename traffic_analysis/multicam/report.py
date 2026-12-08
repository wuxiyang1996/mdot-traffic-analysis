"""Measured per-minute throughput; BF16/280 is the primary configuration."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image, ImageDraw

from .common import save_json


def read(path):
    return json.loads(path.read_text())


def summarize_profile(root, name, folder, batch):
    trials=[read(p) for p in sorted((root/folder).glob(f'batch{batch}_repeat*.json'))]
    if not trials:return None
    latencies=[b['response_s'] for t in trials for b in t['batches']]
    total=sum(t['metrics']['vehicles'] for t in trials)
    wall=sum(t['metrics']['wall_s'] for t in trials)
    return dict(profile=name,batch_size=batch,review_requests=total,repeats=len(trials),
                reviews_per_minute=total*60/wall,response_p50_s=float(np.percentile(latencies,50)),
                response_p95_s=float(np.percentile(latencies,95)),sampled_batches=len(latencies))


def agreement(a,b):
    left={x['event_id']:x['gemma_class'] for x in a['outputs']}
    right={x['event_id']:x['gemma_class'] for x in b['outputs']}
    if left.keys()!=right.keys():raise ValueError('Comparison event IDs differ')
    equal=sum(left[k]==right[k] for k in left)
    return dict(same_label=equal,total=len(left),agreement_fraction=equal/len(left),
                note='Configuration agreement, NOT ground-truth accuracy')


def memory(report):
    m=report['gpu_memory']
    return dict(peak_process_gpu_gib=m['peak_process_total_bytes']/1024**3,
                peak_process_gpu_gib_per_device=[v/1024**3 for v in m['peak_process_bytes_by_gpu'].values()])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--live-dir',default='live_bf16_280')
    p.add_argument('--selected-replay',default='bf16_pts')
    a=p.parse_args();root=a.root
    bf=read(root/'bf16_pts/benchmark.json')
    selected=read(root/a.selected_replay/'benchmark.json')
    live=read(root/a.live_dir/'live_result.json')
    if any(x['status']!='completed' for x in [bf,selected,live]):raise ValueError('A required run is incomplete')
    if selected['precision']!='bf16' or live['precision']!='bf16' or live['image_soft_tokens']!=280:
        raise ValueError('Primary report must preserve BF16 weights and 280 image tokens')
    if selected['end_to_end'].get('image_soft_tokens',280)!=280:
        raise ValueError('Primary replay must preserve 280 image tokens')
    reports={'bf16_pts':bf}
    for folder in ['bf16_batches','bf16_prefetch','nf4_pts']:
        path=root/folder/'benchmark.json'
        if path.exists() and read(path)['status']=='completed':reports[folder]=read(path)
    profiles=[];pipeline=[];detector=[];comparisons={}
    reference=read(root/'bf16_pts/gemma/batch8_repeat0.json')
    for folder,report in reports.items():
        label=f"{report['precision'].upper()} / {folder}"
        for sub in ['gemma','gemma70']:
            summary=root/folder/sub/'summary.json'
            if not summary.exists():continue
            batches=sorted({r['batch_size'] for r in read(summary)['runs']})
            for batch in batches:
                profiles.append(summarize_profile(root,label+(' / 70 tokens' if sub=='gemma70' else ' / 280 tokens'),f'{folder}/{sub}',batch))
                if folder!='bf16_pts' or batch!=8:
                    comparisons[f'{folder}/{sub}/batch{batch}_vs_bf16_batch8']=agreement(
                        reference,read(root/folder/sub/f'batch{batch}_repeat0.json'))
        for batch in sorted({r['batch_size'] for r in report['detector_runs']}):
            runs=[r for r in report['detector_runs'] if r['batch_size']==batch]
            detector.append(dict(profile=folder,batch_size=batch,repeats=len(runs),
                frames_per_minute=sum(r['frames'] for r in runs)*60/sum(r['wall_s'] for r in runs),
                frames_per_run=runs[0]['frames'],tracker=runs[0]['tracker']))
        if 'end_to_end' in report:
            e=report['end_to_end']
            pipeline.append(dict(profile=label,selected=folder==a.selected_replay,
                precision=report['precision'],image_soft_tokens=e.get('image_soft_tokens',280 if report['precision']=='bf16' else 70),
                gemma_batch_size=e.get('gemma_batch_size',8),wall_s=e['wall_s'],frames_per_minute=e['frames_per_minute'],
                sixty_second_camera_windows_per_minute=e['sixty_second_camera_windows_per_minute'],
                gpu_count=len(report['gpu_names']),source_video_seconds=e['source_video_seconds'],frames=e['frames'],
                **memory(report),memory_scope='Whole process peak, including startup, all tested batches and detector'))
    final=read(root/a.selected_replay/'pipeline/final_events.json')
    stats=read(root/a.selected_replay/'pipeline/summary.json')
    cameras=[]
    for config in selected['config']['cameras']:
        key=config['key'];events=[e for e in final if e['camera']==key]
        row=dict(camera=key,kind=config['kind'],scope=config['scope'],
                 duration_s=stats['cameras'][key]['duration_s'],tracked_crossings=len(events),
                 class_counts=dict(Counter(e.get('gemma_class','uncertain') for e in events)) if config['kind']=='freeway' else None,
                 speed_statuses=dict(Counter(e['speed_status'] for e in events)))
        for status in ['provisional','rough_object_scale_proxy']:
            speeds=[e['speed_mph'] for e in events if e['speed_status']==status]
            row[status+'_median_mph']=statistics.median(speeds) if speeds else None
        cameras.append(row)
    live_summary={k:live[k] for k in ['precision','image_soft_tokens','gpu_names','startup_s','live_wall_s','frames',
        'completed_frames_per_minute','camera_minutes_completed_per_minute','reviewed_freeway_vehicles',
        'completed_vehicle_reviews_per_minute','first_result_after_capture_request_s','segment_receipt_to_result',
        'segment_queue_wait','segment_service','gemma_batch_response','queue_peak_segments','queue_capacity_segments',
        'all_segments_processed','cameras']}
    live_summary.update(memory(live))
    live_failures=[]
    for path in sorted(root.glob('live_*/live_result.json')):
        previous=read(path)
        if previous['status']=='failed':
            live_failures.append(dict(directory=path.parent.name,error=previous.get('error'),
                                      camera_failures=previous.get('capture_failures',[])))
    excluded_live_cameras=sorted({c['camera'] for c in cameras}-set(live['cameras']))
    result=dict(model='google/gemma-4-12B',primary_precision='bf16',primary_image_soft_tokens=280,
        selected_replay=a.selected_replay,live_directory=a.live_dir,accuracy_evaluated=False,
        accuracy_note='Deferred at user request; agreement is not accuracy',
        precision_profiles=profiles,detector_profiles=detector,end_to_end_replay=pipeline,
        class_label_agreement=comparisons,cameras=cameras,live=live_summary,
        excluded_live_cameras=excluded_live_cameras,failed_live_attempts=live_failures,
        throughput_note='Replay measures capacity. Live achieved throughput is source-arrival limited. Sampling is capped at 10 Hz/camera.',
        speed_note='I95 aerial scale; MD97 assumed 12.192 m dash repeat; River Rd rough 4.5 m car-length proxy. No independent speed truth.')
    save_json(root/'report.json',result)
    with (root/'throughput.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(profiles[0]));writer.writeheader();writer.writerows(profiles)
    lines=[f"# {len(cameras)} 路摄像头回放 / {len(live['cameras'])} 路直播 / Gemma 4 12B 实测",'',
           '**主方案保留 12B、原始 BF16 权重和 280 视觉 token 预算。4-bit 与 70 token 仅保留为对照。**',
           f'选用回放配置：`{a.selected_replay}`；真实直播：`{a.live_dir}`。准确率按用户要求暂不评估。','',
           '## BF16 回放容量','',
           '| 配置 | GPU 数 | 采样帧/分钟 | 60 秒摄像头窗口/分钟 | 完整回放耗时 | 进程峰值显存 |',
           '|---|---:|---:|---:|---:|---:|']
    for r in pipeline:
        if r['precision']=='bf16':lines.append(f"| {r['profile']} / batch {r['gemma_batch_size']} / {'采用' if r['selected'] else '对照'} | {r['gpu_count']} | {r['frames_per_minute']:.0f} | {r['sixty_second_camera_windows_per_minute']:.2f} | {r['wall_s']:.2f} s | {r['peak_process_gpu_gib']:.2f} GiB 合计 |")
    lines+=['','计时包括解码、检测、跟踪、测速、Gemma 车型复核，模型加载和 HLS 采集另计。采样上限为每路 10 Hz；源视频可变帧率会使实际采样低于该值。容量是回放实测，不能直接认定为最大线上并发数。',
            '显存由 NVML 按当前进程采样，含检测器、模型和运行时；峰值覆盖整个测试进程，包括所有试验批次。','',
            '## BF16 车型复核','',
            '| 配置 | Batch | 车辆裁剪请求/分钟 | 批次 P50 | 批次 P95 |',
            '|---|---:|---:|---:|---:|']
    for r in profiles:
        if r['profile'].startswith('BF16'):lines.append(f"| {r['profile']} | {r['batch_size']} | {r['reviews_per_minute']:.0f} | {r['response_p50_s']:.3f} s | {r['response_p95_s']:.3f} s |")
    lines+=['','每个请求是一辆过线轨迹的裁剪图。Gemma 用一次前向计算五个候选类别得分；计数和测速由检测/跟踪完成。这不是自由问答或 Gemma 单独处理整段视频的吞吐测试。批次服务时间包括预处理与推理，不含到达队列等待；预取模式的 CPU 时间可与前一批 GPU 时间重叠。',
            '本轮选择 batch 8 + CPU 预取。batch 16/32 的吞吐增益有限且标签变化，因此只保留为对照。固定权重也不保证不同批次下输出完全一致；下方列出全部配置一致率。','',
            f"## {len(live['cameras'])} 路真实直播 / BF16",'',
            f"共处理 {live['frames']} 个采样帧、{live['all_segments_processed']} 个 HLS 分段，用时 {live['live_wall_s']:.2f} 秒，实际完成 {live['completed_frames_per_minute']:.0f} 帧/分钟。",
            f"分段收到 → 结果完成：P50 {live['segment_receipt_to_result']['p50_s']:.3f} 秒，P95 {live['segment_receipt_to_result']['p95_s']:.3f} 秒；队列峰值 {live['queue_peak_segments']}/{live['queue_capacity_segments']} 分段。",
            f"进程显存峰值合计 {live_summary['peak_process_gpu_gib']:.2f} GiB；各卡峰值 {[round(v,2) for v in live_summary['peak_process_gpu_gib_per_device']]} GiB。模型及检测器初始化耗时 {live['startup_s']:.2f} 秒（文件缓存状态未控制）。",
            '直播吞吐受源流到达速率限制；分段延迟包含实际排队，但不含无法确认的摄像头曝光、编码及上游 HLS 缓冲延迟。该运行是有界验证，结束后释放 GPU，尚非全天候服务。','',
            f"未纳入本次成功直播的摄像头：{excluded_live_cameras or '无'}。失败直播尝试共 {len(live_failures)} 次，详细源站错误及部分采集证据均保留于 `report.json` 与各目录。",'',
            '## 各摄像头回放输出','',
            '| 摄像头 | 任务 | 源视频秒数 | 过线/进入记录 | 车型 | 速度中位数 mph / 方法 |',
            '|---|---|---:|---:|---|---|']
    for r in cameras:
        speed=(f"{r['provisional_median_mph']} / 道路尺度暂定值" if r['provisional_median_mph'] is not None else
               f"{r['rough_object_scale_proxy_median_mph']} / 假定车长粗估" if r['rough_object_scale_proxy_median_mph'] is not None else '—')
        lines.append(f"| {r['camera']} | {r['kind']} | {r['duration_s']:.2f} | {r['tracked_crossings']} | {r['class_counts'] or '仅计数'} | {speed} |")
    lines+=['','只覆盖配置的车道方向/路口区域。速度缺失原因保留在事件中；假定车长的粗估值与道路尺度结果分开汇总。以上均为自动输出，未用人工真值评估。','',
            '## 配置一致率与未采用的性能对照','',
            '同一组裁剪图的标签一致率不是准确率，也不能证明某一配置更正确。NF4 和缩减视觉 token 均不作为默认配置。','',
            '| 对照（相对 BF16 / batch 8） | 相同标签 | 一致率 |','|---|---:|---:|']
    for name,r in comparisons.items():lines.append(f"| {name} | {r['same_label']}/{r['total']} | {r['agreement_fraction']:.1%} |")
    lines+=['','NF4 的耗时与显存、逐批次响应样本、完整事件、裁剪图和原始时间戳见 `report.json` 及各测试目录。失败采集也保留，未计入正常样本。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    canvas=Image.new('RGB',(1280,3*520),(25,25,25));draw=ImageDraw.Draw(canvas)
    for i,config in enumerate(selected['config']['cameras']):
        im=Image.open(root/'capture'/config['key']/'preview.jpg').convert('RGB');overlay=ImageDraw.Draw(im)
        if config['kind']=='freeway':
            gate=config['gate'];overlay.line([(gate['x'][0],gate['y']),(gate['x'][1],gate['y'])],fill='red',width=4)
        else:overlay.polygon([tuple(p) for p in config['polygon']],outline='red',width=4)
        im.thumbnail((640,480));x=(i%2)*640;y=(i//2)*520
        canvas.paste(im,(x,y+30));draw.text((x+8,y+8),config['key']+' | '+config['kind'],fill='white')
    canvas.save(root/'camera_overview.jpg')
    print(json.dumps({k:result[k] for k in ['selected_replay','live_directory','primary_precision']},indent=2))


if __name__=='__main__':main()
