"""Verify original pixels, preserved candidates and scope of the event audit."""
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np

from .event_trajectory_audit import DATA, PRIMARY, SOURCE, read
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')


def main():
    manifest=read(DATA/'inputs.json');report_path=RUNS/'event_trajectory_audit_report_v1.json';report=read(report_path)
    code=Path(__file__).parent
    assert report['manifest_sha256']==digest(DATA/'inputs.json')
    assert report['report_code_sha256']==digest(code/'event_trajectory_report.py')
    assert digest(code/'event_trajectory_audit.py')==manifest['code_sha256']==digest(DATA/'source.py')
    prior=read(RUNS/'presence_holdout_integrity_v7.json')
    for path,sha in prior['artifact_sha256'].items():assert digest(Path(path))==sha
    assert digest(PRIMARY/'astra_reference.json')==manifest['primary_reference_sha256']
    assert report['represented_distinct_units']==90 and report['reference_units']==96
    assert report['new_candidate_http_requests']==0 and report['new_astra_task_submissions']==3
    assert not report['is_new_model_performance_improvement'] and not report['is_new_independent_test_acquisition']
    artifacts={};needed=defaultdict(list);trajectory_by_event={}
    def check(path,sha=None):
        path=Path(path);actual=digest(path)
        if sha is not None:assert actual==sha,str(path)
        artifacts[str(path)]=actual
        return actual
    check(report_path);check(DATA/'inputs.json');check(PRIMARY/'astra_reference.json')
    check(PRIMARY/'astra_associations.json');check(SOURCE/'source_events.json',manifest['source_manifest_sha256'])
    for item in manifest['items']:
        check(item['initial_contact_sheet'],item['initial_contact_sha256'])
        for frame in item['initial_frames']:check(frame['path'],frame['sha256'])
        check(item['trajectory_sheet'],item['trajectory_sha256']);trajectory_by_event[item['event_id']]=item
        for i,frame in enumerate(item['trajectory_frames']):
            check(frame['path'],frame['sha256'])
            needed[frame['pts']].append(('trajectory',item,i,frame))
    for p in sorted(DATA.glob('part_*/*/frames.json')):
        check(p)
        for frame in read(p):
            check(frame['path'],frame['sha256'])
            needed[frame['pts']].append(('detail',frame))
    for item in report['association_provenance']:check(item['path'],item['sha256'])
    video=Path(manifest['items'][0]['trajectory_frames'][0]['video']);check(video,manifest['source_video_sha256'])
    observed=[];trajectory_frames=0;detail_frames=0
    with av.open(str(video)) as container:
        stream=container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts not in needed:continue
            pixels=frame.to_ndarray(format='bgr24');time_s=float((frame.pts-stream.start_time)*frame.time_base)
            for job in needed[frame.pts]:
                spec=job[-1]
                assert abs(time_s-spec['clip_time_s'])<1e-9
                tb=spec['time_base'];actual_tb=[frame.time_base.numerator,frame.time_base.denominator]
                assert tb==actual_tb or tb==str(frame.time_base)
                if job[0]=='trajectory':
                    _,item,index,spec=job
                    np.testing.assert_array_equal(pixels,cv2.imread(spec['path']))
                    marked=pixels.copy();box=spec['automatic_observation'].get('box_pixels')
                    if box:cv2.rectangle(marked,tuple(round(v) for v in box[:2]),tuple(round(v) for v in box[2:]),(255,255,0),1)
                    cv2.line(marked,(125,300),(420,300),(120,120,120),1)
                    x,y=[round(v) for v in item['target_xy']]
                    cv2.drawMarker(marked,(x,y),(0,255,255),cv2.MARKER_CROSS,9,1)
                    sheet=cv2.imread(item['trajectory_sheet'])
                    np.testing.assert_array_equal(marked,sheet[28:,index*640:(index+1)*640])
                    trajectory_frames+=1
                else:
                    x0,y0,x1,y1=spec.get('crop_xyxy',spec.get('source_box_pixels'));scale=spec.get('nearest_neighbor_scale',1)
                    expected=pixels[y0:y1,x0:x1]
                    if scale!=1:expected=cv2.resize(expected,((x1-x0)*scale,(y1-y0)*scale),interpolation=cv2.INTER_NEAREST)
                    np.testing.assert_array_equal(expected,cv2.imread(spec['path']));detail_frames+=1
            observed.append(frame.pts)
    assert set(observed)==set(needed)
    assert trajectory_frames==291 and detail_frames==97
    check(report['reference_overlay'],report['reference_overlay_sha256'])
    overlay=read(Path(report['reference_overlay']))
    assert overlay['validated_for_automatic_updates'] is False
    assert overlay['offline_reference_audit']['scope']=='evaluation_only_not_runtime_model_inputs'
    assert len(overlay['events'])==97
    for name in ('gemma_and_verified_pairs','plus_qwen_guard','plus_initial_jev','plus_conditional_jev'):
        check(RUNS/f'event_trajectory_{name}_identity_v1.json')
    check(RUNS/'event_trajectory_type_scores_v1.json');check(RUNS/'event_trajectory_pair_scores_v1.json')
    check(RUNS/'event_trajectory_scope_inventory_v1.json')
    snapshots={}
    for name in ('event_trajectory_audit.py','event_trajectory_report.py','event_trajectory_integrity.py'):
        dest=RUNS/'event_trajectory_audit_source_v1'/name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==(code/name).read_bytes()
        else:dest.write_bytes((code/name).read_bytes())
        snapshots[name]=check(dest)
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
        value=path.read_bytes();scanned+=1
        assert not any(secret in value for secret in secrets),'Credential in exportable artifact'
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':digest(report_path),
        'artifact_sha256':artifacts,'source_snapshots':snapshots,'unique_source_frames_redecoded':len(observed),
        'trajectory_panels_verified':trajectory_frames,'exact_point_crops_verified':detail_frames,
        'all_old_audited_candidate_artifacts_unchanged':True,'frozen_primary_enumeration_unchanged':True,
        'original_point_associations_unchanged':True,'original_tracked_outputs_unchanged':True,
        'new_candidate_http_requests':0,'new_astra_task_submissions':3,'new_gpu_jobs':0,
        'is_new_model_quality_improvement':False,'is_new_independent_test_acquisition':False,
        'git_diff_check_passed':True,'exportable_text_files_scanned':scanned,'credential_occurrences':0,
        'original_32_evaluated':False,'absolute_speed_validated':False,'validated_for_automatic_updates':False,
        'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'event_trajectory_integrity_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('unique_source_frames_redecoded','trajectory_panels_verified','exact_point_crops_verified',
        'new_candidate_http_requests','new_astra_task_submissions','all_old_audited_candidate_artifacts_unchanged','credential_occurrences')},indent=2))


if __name__=='__main__':main()
