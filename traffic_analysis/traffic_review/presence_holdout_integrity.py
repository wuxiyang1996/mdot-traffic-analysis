"""Seal the prospective presence trial, unchanged references and failed outcome."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np

from .prepare import digest
from .presence_holdout_index import CAPTURE, PACKAGE, POLICY, verify_policy
from .presence_holdout_report import RUNS, read


def main():
    verify_policy();code=Path(__file__).parent
    report_path=RUNS/'presence_holdout_report_v7.json';report=read(report_path)
    assert report['report_code_sha256']==digest(code/'presence_holdout_report.py')
    assert report['frozen_test_policy_sha256']==digest(PACKAGE/'frozen_policy.json')
    assert report['selection_policy_sha256']==digest(POLICY)
    assert report['actual_new_http_requests']==254 and report['astra_review_tasks']['total']==10
    assert report['point_source_frames_redecoded']==97
    assert report['point_and_confirmation_input_images_verified']==200
    assert report['reference_units']==96 and report['source_events']==97
    assert not report['acceptance']['passes_observed_count_identity_false_trigger_checks']
    assert not report['acceptance']['false_trigger_check_inconclusive']
    assert len(report['known_real_vehicle_exclusions'])==1
    assert report['known_real_vehicle_exclusions'][0]['event_id']=='B:live_v7:-40'
    artifacts={}
    def check(path, expected=None):
        path=Path(path);actual=digest(path)
        if expected is not None:assert actual==expected,str(path)
        artifacts[str(path)]=actual
        return actual
    check(report_path);check(POLICY);check(PACKAGE/'frozen_policy.json')
    check(PACKAGE/'pre_acquisition_plan.json');check(CAPTURE/'capture.json');check(CAPTURE/'window.mp4')
    check(PACKAGE/'source_index_adapter_receipt.json');check(PACKAGE/'wrapper_compatibility.json')
    check(PACKAGE/'candidate_inputs.json');check(PACKAGE/'pairs/inputs.json')
    for key,name in [('types','gemma'),('pairs','pairs'),('qwen_guard','qwen'),
                     ('initial_points','point'),('conditional_confirmation','confirmation')]:
        run=RUNS/f'presence_holdout_{name}_v7';resource=report['resources'][key]
        check(run/'results.jsonl',resource['results_sha256']);check(run/'config.json');check(run/'http_journal.jsonl')
        assert resource['case_errors']==0
        if key=='initial_points':
            assert resource['documented_interrupted_http_attempts']==1
            assert resource['unfinished_or_unbound_http_attempts']==1 and resource['unexpected_unbound_http_attempts']==0
            check(run/'interruption_recovery.json',resource['recovery_receipt_sha256'])
        else:assert resource['unfinished_or_unbound_http_attempts']==0
    for item in report['reference_provenance']:
        check(item['annotation_file'],item['annotation_sha256'])
    for item in report['association_provenance']:
        check(PACKAGE/item['clip_id']/'astra_associations.json',item['association_sha256'])
        check(PACKAGE/item['clip_id']/'endpoint_audit.json',item['endpoint_audit_sha256'])
    for item in report['reference_refinement']['window_provenance']:
        path=Path(item['annotation_file']);check(path,item['annotation_sha256'])
        check(path.with_name('astra_reference_initial.json'),item['initial_annotation_sha256'])
    check(report['dashboard'],report['dashboard_sha256'])
    for name in ('gemma_and_verified_pairs','plus_qwen_guard','plus_initial_jev','plus_conditional_jev'):
        check(RUNS/f'presence_holdout_{name}_identity_v7.json')
    diagnostic_path=Path(report['diagnostic']['path']);check(diagnostic_path,report['diagnostic']['sha256'])
    check(PACKAGE/'diagnostic_selection_receipt.json',report['diagnostic']['selection_receipt_sha256'])
    diagnostic=read(diagnostic_path);verified=[]
    for item in diagnostic['items']:
        for frame in item['viewed_source_frames']:check(frame['path'],frame['sha256'])
        archive=item['supplemental_evidence'];check(archive['manifest'],archive['manifest_sha256'])
        manifest=read(Path(archive['manifest']))
        assert manifest=={k:v for k,v in archive.items() if k not in ('manifest','manifest_sha256')}
        check(manifest['video'],manifest['video_sha256']);check(manifest['path'],manifest['sha256'])
        image=cv2.imread(manifest['path']);specs={r['pts']:r for r in manifest['frames']};found=[]
        assert len(specs)==9 and sorted(r['panel'] for r in specs.values())==list(range(9))
        with av.open(manifest['video']) as container:
            stream=container.streams.video[0];container.seek(min(specs),stream=stream,backward=True)
            for frame in container.decode(stream):
                if frame.pts>max(specs):break
                if frame.pts not in specs:continue
                spec=specs[frame.pts];x0,y0,x1,y1=spec['source_crop_xyxy'];scale=spec['nearest_neighbor_scale']
                assert [frame.time_base.numerator,frame.time_base.denominator]==spec['time_base']
                assert abs(float((frame.pts-stream.start_time)*frame.time_base)-spec['clip_time_s'])<1e-9
                crop=frame.to_ndarray(format='bgr24')[y0:y1,x0:x1]
                expected=cv2.resize(crop,((x1-x0)*scale,(y1-y0)*scale),interpolation=cv2.INTER_NEAREST)
                h,w=expected.shape[:2];r,c=divmod(spec['panel'],3)
                assert image.shape==(3*(h+20),3*w,3)
                np.testing.assert_array_equal(expected,image[r*(h+20):r*(h+20)+h,c*w:(c+1)*w])
                found.append(frame.pts)
        assert set(found)==set(specs)
        verified.extend((item['event_id'],pts) for pts in found)
    correction=RUNS/'presence_holdout_reporting_correction_v7/receipt.json';receipt=read(correction)
    check(correction);check(code/'astra_evaluate.py',receipt['after_sha256'])
    check(correction.parent/'astra_evaluate_before.py',receipt['before_sha256'])
    snapshots={}
    for name in ('presence_holdout_setup.py','presence_holdout_index.py','presence_holdout_review.py',
                 'presence_reference_merge.py','presence_holdout_report.py','presence_holdout_integrity.py','astra_evaluate.py'):
        path=RUNS/'presence_holdout_audit_source_v7'/name;path.parent.mkdir(exist_ok=True)
        if path.exists():assert path.read_bytes()==(code/name).read_bytes()
        else:path.write_bytes((code/name).read_bytes())
        snapshots[name]=check(path)
    prior=read(RUNS/'negative_confirmation_integrity_v1.json')
    check(RUNS/'negative_confirmation_report_v1.json',prior['report_sha256'])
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
    assert not subprocess.check_output(['squeue','-h','-j','8762094,8762243','-o','%i %T'],text=True).strip()
    accounting=subprocess.check_output(['sacct','-j','8762094,8762243','--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states={line.split('|')[0]:line.split('|')[1:] for line in accounting.splitlines()}
    assert states['8762094'][0]=='COMPLETED' and states['8762094'][2]=='0:0'
    assert states['8762243'][0].startswith('CANCELLED') and states['8762243'][2]=='0:0'
    assert states['8762243.0'][0].startswith('CANCELLED') and states['8762243.0'][2]=='0:9'
    assert states['8762243.2'][0]=='COMPLETED' and states['8762243.2'][2]=='0:0'
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':digest(report_path),
        'audit_source_snapshots':snapshots,'artifact_sha256':artifacts,
        'prospective_capture_after_policy_freeze':True,'frozen_candidate_runtime_unchanged':True,
        'new_http_requests':254,'completed_result_http_requests':253,'documented_interrupted_http_requests':1,
        'interrupted_dispatch_response_available':False,'new_astra_task_submissions':10,
        'primary_reference_windows':3,'diagnostic_is_outcome_selected':True,'original_references_replaced':False,
        'source_frames_redecoded':97,'model_input_images_verified':200,'diagnostic_panels_redecoded':len(verified),
        'candidate_dashboards_audited':4,'report_only_evidence_schema_correction':str(correction),
        'original_tracked_outputs_unchanged':True,'git_diff_check_passed':True,
        'exportable_text_files_scanned':scanned,'credential_occurrences':0,'slurm_accounting':accounting,'gpu_jobs_released':True,
        'validation_complete':True,'acceptance_passed':False,'validated_for_automatic_updates':False,
        'test_scope':'Actual source-pixel reconstruction, frozen runtime checks, accounting replay and immutable reference checks; no repeated broad test suite.',
        'original_32_evaluated':False,'absolute_speed_validated':False,'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'presence_holdout_integrity_v7.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('new_http_requests','new_astra_task_submissions','diagnostic_panels_redecoded',
        'exportable_text_files_scanned','credential_occurrences','gpu_jobs_released','acceptance_passed')},indent=2))


if __name__=='__main__':main()
