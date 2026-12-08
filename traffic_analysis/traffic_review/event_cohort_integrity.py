"""Seal the complete earlier-cohort trajectory reference audit and unchanged replays."""
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np

from .event_cohort_audit import ROOT, read
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')


def main():
    code=Path(__file__).parent;manifest=read(ROOT/'manifest.json')
    report_path=RUNS/'event_cohort_audit_report_v1.json';report=read(report_path)
    assert report['manifest_sha256']==digest(ROOT/'manifest.json')
    assert report['report_code_sha256']==digest(code/'event_cohort_report.py')
    assert manifest['code_sha256']==digest(code/'event_cohort_audit.py')==digest(ROOT/'source.py')
    assert report['source_events']==manifest['all_source_events']==175
    assert report['new_candidate_http_requests']==0 and report['new_astra_task_submissions']==4
    artifacts={};counts={};snapshots={}
    def check(path,expected=None):
        path=Path(path);actual=digest(path)
        if expected is not None:assert actual==expected,str(path)
        artifacts[str(path)]=actual
        return actual
    check(ROOT/'manifest.json');check(report_path)
    for path,sha in report['preserved_original_artifact_sha256'].items():check(path,sha)
    for name,spec in manifest['cohorts'].items():
        packet=read(Path(spec['inputs']));check(spec['inputs'],spec['inputs_sha256'])
        assert packet['preparation_code_sha256']==digest(code/'event_cohort_audit.py')
        assert packet['observation_selector_code_sha256']==digest(code/'event_trajectory_audit.py')
        primary=Path(packet['primary_reference']);check(primary,packet['primary_reference_sha256'])
        check(packet['primary_packet'],packet['primary_packet_sha256'])
        annotation=Path(report['cohorts'][name]['audit_provenance']['path'])
        check(annotation,report['cohorts'][name]['audit_provenance']['sha256'])
        needed=defaultdict(list)
        for item in packet['items']:
            check(item['initial_contact_sheet'],item['initial_contact_sha256'])
            for frame in item['initial_frames']:check(frame['path'],frame['sha256'])
            check(item['trajectory_sheet'],item['trajectory_sha256'])
            for index,frame in enumerate(item['trajectory_frames']):
                check(frame['path'],frame['sha256']);needed[frame['pts']].append(('trajectory',item,index,frame))
            for key in ('target_source_frame','target_crop'):
                frame=item[key];check(frame['path'],frame['sha256']);needed[frame['pts']].append((key,item,None,frame))
        video=Path(packet['items'][0]['target_source_frame']['video']);check(video,packet['source_video_sha256'])
        seen=[];verified=defaultdict(int)
        with av.open(str(video)) as container:
            stream=container.streams.video[0]
            for frame in container.decode(stream):
                if frame.pts not in needed:continue
                pixels=frame.to_ndarray(format='bgr24');t=float((frame.pts-stream.start_time)*frame.time_base)
                for kind,item,index,meta in needed[frame.pts]:
                    assert abs(t-meta['clip_time_s'])<1e-9
                    assert meta['time_base']==[frame.time_base.numerator,frame.time_base.denominator]
                    if kind in ('trajectory','target_source_frame'):
                        np.testing.assert_array_equal(pixels,cv2.imread(meta['path']))
                        if kind=='trajectory':
                            marked=pixels.copy();box=meta['automatic_observation'].get('box_pixels')
                            if box:cv2.rectangle(marked,tuple(round(v) for v in box[:2]),tuple(round(v) for v in box[2:]),(255,255,0),1)
                            cv2.line(marked,(125,300),(420,300),(120,120,120),1)
                            x,y=[round(v) for v in item['target_xy']]
                            cv2.drawMarker(marked,(x,y),(0,255,255),cv2.MARKER_CROSS,9,1)
                            np.testing.assert_array_equal(marked,cv2.imread(item['trajectory_sheet'])[28:,index*640:(index+1)*640])
                    else:
                        x0,y0,x1,y1=meta['source_box_pixels'];scale=meta['nearest_neighbor_scale']
                        expected=cv2.resize(pixels[y0:y1,x0:x1],((x1-x0)*scale,(y1-y0)*scale),interpolation=cv2.INTER_NEAREST)
                        np.testing.assert_array_equal(expected,cv2.imread(meta['path']))
                        assert meta['marker_applied'] is False
                    verified[kind]+=1
                seen.append(frame.pts)
        assert set(seen)==set(needed)
        assert verified['trajectory']==spec['trajectory_panels']
        assert verified['target_crop']==verified['target_source_frame']==spec['source_events']
        counts[name]=dict(verified,unique_source_frames_redecoded=len(seen))
        for suffix in ('parent','initial'):
            check(RUNS/f'event_cohort_{suffix}_identity_{name}_v1.json')
        check(RUNS/f'event_cohort_type_scores_{name}_v1.json')
        for condition in report['conditions']:check(RUNS/f'event_cohort_{condition}_identity_{name}_v1.json')
    for name in ('event_cohort_audit.py','event_cohort_report.py','event_cohort_integrity.py'):
        path=RUNS/'event_cohort_audit_source_v1'/name;path.parent.mkdir(exist_ok=True)
        if path.exists():assert path.read_bytes()==(code/name).read_bytes()
        else:path.write_bytes((code/name).read_bytes())
        snapshots[name]=check(path)
    # Preserve the already sealed v7 semantic correction as well as older runs.
    prior=read(RUNS/'event_trajectory_integrity_v1.json')
    check(RUNS/'event_trajectory_audit_report_v1.json',prior['report_sha256'])
    subprocess.run(['git','diff','--check'],check=True,capture_output=True)
    subprocess.run(['git','diff','--exit-code','--','MDOT_CHART','traffic_analysis/results','traffic_analysis/vehicle_review'],check=True,capture_output=True)
    secrets=[]
    def collect(value):
        if isinstance(value,dict):
            for key,child in value.items():
                if any(s in key.lower() for s in ('key','token','password','secret')) and isinstance(child,str) and len(child)>=8:secrets.append(child.encode())
                else:collect(child)
        elif isinstance(value,list):
            for child in value:collect(child)
    collect(read(Path('.runtime/gemma-original/access.json')));assert secrets
    scanned=0
    for raw in set(subprocess.check_output(['git','ls-files','-co','--exclude-standard','-z']).split(b'\0')):
        if not raw:continue
        path=Path(raw.decode())
        if path.suffix.lower() not in ('.py','.json','.jsonl','.csv','.md','.txt','.sh','.sbatch'):continue
        data=path.read_bytes();scanned+=1
        assert not any(secret in data for secret in secrets),'Credential in exportable artifact'
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':digest(report_path),
        'artifact_sha256':artifacts,'source_snapshots':snapshots,'source_pixel_checks':counts,
        'trajectory_panels_verified':sum(c['trajectory'] for c in counts.values()),
        'target_crops_verified':sum(c['target_crop'] for c in counts.values()),
        'unique_source_frames_redecoded':sum(c['unique_source_frames_redecoded'] for c in counts.values()),
        'source_events':175,'full_cohorts':4,'new_astra_task_submissions':4,'new_candidate_http_requests':0,'new_gpu_jobs':0,
        'unchanged_candidate_dashboards_rescored':32,'old_primary_enumerations_unchanged':True,
        'old_point_associations_preserved':True,'original_candidate_answers_unchanged':True,
        'original_tracked_outputs_unchanged':True,'git_diff_check_passed':True,'exportable_text_files_scanned':scanned,
        'credential_occurrences':0,'is_new_independent_test':False,'model_quality_improved':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,'validated_for_automatic_updates':False,
        'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'event_cohort_integrity_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('source_events','trajectory_panels_verified','target_crops_verified',
        'unique_source_frames_redecoded','new_astra_task_submissions','new_candidate_http_requests','credential_occurrences')},indent=2))


if __name__=='__main__':main()
