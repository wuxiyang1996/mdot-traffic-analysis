"""Seal the complete prior-cohort regression and separate Astra diagnostic."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np

from .point_presence import DATA, RUNS, verify_selected
from .prepare import digest


def read(path):return json.loads(path.read_text())


def main():
    verify_selected();code=Path(__file__).parent
    report_path=RUNS/'point_presence_regression_report_v1.json';report=read(report_path)
    assert digest(code/'point_presence_report.py')==report['report_code_sha256']
    assert digest(DATA/'inputs.json')==report['manifest_sha256']
    manifest=read(DATA/'inputs.json')
    for name,spec in manifest['datasets'].items():
        local=read(Path(spec['inputs']));run=Path(spec['point_run'])
        assert digest(run/'results.jsonl')==report['resources'][name]['results_sha256']
        for relative,sha in local['code_sha256'].items():
            assert digest(code.parent/relative)==digest(Path(spec['inputs']).parent/'source'/relative)==digest(run/'source'/relative)==sha
        dataset=report['datasets'][name]
        assert digest(Path(dataset['dashboard']))==dataset['dashboard_sha256']
        for provenance in dataset['reference_provenance']:
            assert digest(Path(provenance['annotation_file']))==provenance['annotation_sha256']
    assert report['actual_new_http_requests']==117 and report['new_astra_tasks']==1
    assert report['source_frames_redecoded']==117 and report['evidence_files_verified']==234
    assert not report['regression_checks']['passes_all_regression_checks']
    diagnostic_path=Path(report['diagnostic']['path']);diagnostic=read(diagnostic_path)
    assert digest(diagnostic_path)==report['diagnostic']['sha256']
    for field in ('previously_viewed_live_v3_window','candidate_model_outputs_seen',
                  'historical_labels_seen','primary_reference_answers_seen'):
        assert diagnostic[field] is False
    for source in diagnostic['sources']:assert digest(Path(source['path']))==source['sha256']
    archive=diagnostic['evidence_archive']
    assert digest(Path(archive['montage_path']))==archive['montage_sha256']
    panels={r['source_pts']:r for r in archive['panels']};verified=[]
    with av.open(diagnostic['sources'][0]['path']) as container:
        stream=container.streams.video[0]
        container.seek(min(panels),stream=stream,backward=True)
        for frame in container.decode(stream):
            if frame.pts>max(panels):break
            if frame.pts not in panels:continue
            spec=panels[frame.pts];x0,y0,x1,y1=spec['source_crop_xyxy'];scale=spec['nearest_neighbor_scale']
            assert str(frame.time_base)==spec['time_base']
            assert abs(float((frame.pts-stream.start_time)*frame.time_base)-spec['clip_time_s'])<1e-9
            crop=frame.to_ndarray(format='bgr24')[y0:y1,x0:x1]
            expected=cv2.resize(crop,((x1-x0)*scale,(y1-y0)*scale),interpolation=cv2.INTER_NEAREST)
            np.testing.assert_array_equal(expected,cv2.imread(spec['path']))
            assert digest(Path(spec['path']))==spec['sha256'];verified.append(frame.pts)
    assert set(verified)==set(panels) and len(verified)==12
    snapshots={}
    for name in ('point_presence.py','point_presence_assemble.py','point_presence_report.py','point_presence_integrity.py'):
        dest=RUNS/'point_presence_audit_source_v1'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert dest.read_bytes()==(code/name).read_bytes()
        else:dest.write_bytes((code/name).read_bytes())
        snapshots[name]=digest(dest)
    subprocess.run(['git','diff','--check'],check=True,capture_output=True)
    subprocess.run(['git','diff','--exit-code','--','MDOT_CHART','traffic_analysis/results',
                    'traffic_analysis/vehicle_review'],check=True,capture_output=True)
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
    assert not subprocess.check_output(['squeue','-h','-j','8761835','-o','%i %T'],text=True).strip()
    accounting=subprocess.check_output(['sacct','-j','8761835','--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states={line.split('|')[0]:line.split('|')[1:] for line in accounting.splitlines()}
    assert states['8761835'][0].startswith('CANCELLED') and states['8761835'][2]=='0:0'
    assert states['8761835.0'][0]=='COMPLETED' and states['8761835.0'][2]=='0:0'
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':digest(report_path),
        'manifest_sha256':digest(DATA/'inputs.json'),'audit_source_snapshots':snapshots,
        'original_selected_inference_code_unchanged':True,'original_tracked_outputs_unchanged':True,
        'source_frames_redecoded':117,'model_input_images_reconstructed':234,
        'generic_wrapper_compatibility_replayed_events':58,'new_http_requests':117,'new_astra_tasks':1,
        'diagnostic_sha256':digest(diagnostic_path),'diagnostic_panels_redecoded_and_verified':len(verified),
        'diagnostic_is_outcome_selected':True,'original_references_replaced':False,
        'test_scope':'Actual source-pixel and accounting replay checks; no new unit tests or repeated broad suite.',
        'git_diff_check_passed':True,'exportable_text_files_scanned':scanned,'credential_occurrences':0,
        'slurm_accounting':accounting,'gpu_job_released':True,
        'development_reuse':True,'regression_passed':False,'independent_validation_complete':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,
        'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'point_presence_regression_integrity_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('new_http_requests','new_astra_tasks','diagnostic_panels_redecoded_and_verified',
        'exportable_text_files_scanned','credential_occurrences','gpu_job_released','regression_passed')},indent=2))


if __name__=='__main__':main()
