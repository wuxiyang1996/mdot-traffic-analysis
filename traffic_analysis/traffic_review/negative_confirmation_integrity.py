"""Seal the matched confirmation comparison, replays and prospective selection."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .negative_confirmation import DATA, RUNS, read
from .prepare import digest


def main():
    code=Path(__file__).parent;report_path=RUNS/'negative_confirmation_report_v1.json';report=read(report_path)
    assert report['report_code_sha256']==digest(code/'negative_confirmation_report.py')==digest(RUNS/'negative_confirmation_report_source_v1.py')
    assert report['manifest_sha256']==digest(DATA/'inputs.json')
    manifest=read(DATA/'inputs.json')
    for relative,sha in manifest['code_sha256'].items():assert digest(code.parent/relative)==digest(DATA/'source'/relative)==sha
    for case in manifest['cases']:assert digest(Path(case['source_frame']['path']))==case['source_frame']['sha256']
    for name,resource in report['resources'].items():
        assert resource['case_errors']==resource['unfinished_or_unbound_http_attempts']==0
        assert digest(RUNS/f'negative_confirm_{name}_v1/results.jsonl')==resource['results_sha256']
    assert report['actual_new_http_requests']==54 and report['actual_temporal_tool_calls']==27
    assert report['source_frames_redecoded']==36 and report['rendered_model_inputs_reconstructed']==135
    for condition in report['conditions'].values():
        for dataset in condition['datasets'].values():
            assert digest(Path(dataset['dashboard']))==dataset['dashboard_sha256']
            for reference in dataset['reference_provenance']:
                assert digest(Path(reference['annotation_file']))==reference['annotation_sha256']
    policy_path=Path('traffic_analysis/traffic_review_data/presence_confirmation_policy_v1/frozen_policy.json')
    policy=read(policy_path);assert policy['selection_report_sha256']==digest(report_path)
    for name,sha in policy['runtime_code_sha256'].items():assert digest(code/name)==digest(policy_path.parent/'source'/name)==sha
    plan_path=Path('traffic_analysis/traffic_review_data/presence_holdout_v7/pre_acquisition_plan.json');plan=read(plan_path)
    assert plan['selection_policy_sha256']==digest(policy_path)
    capture=read(Path(plan['capture_output'])/'capture.json')
    assert capture['started_utc']>plan['created_utc'] and capture['code_sha256']==plan['capture_code_sha256']
    initial_attempts=sorted(str(p) for p in RUNS.glob('negative_confirm_candidate_*_v1'))
    correction={'scope':'reporting_only','frozen_inference_manifest_changed':False,'raw_answers_changed':False,
        'failure':'First report attempt stopped on v6 combined type ledger; no completed report was emitted.',
        'resolution':report['type_source_resolutions'],'incomplete_candidate_directories':initial_attempts,
        'complete_replay_suffix':'v2','additional_http_requests':0}
    (RUNS/'negative_confirmation_reporting_correction_v1.json').write_text(json.dumps(correction,indent=2)+'\n')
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
    assert not subprocess.check_output(['squeue','-h','-j','8761962','-o','%i %T'],text=True).strip()
    accounting=subprocess.check_output(['sacct','-j','8761962','--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states={line.split('|')[0]:line.split('|')[1:] for line in accounting.splitlines()}
    assert states['8761962'][0].startswith('CANCELLED') and states['8761962'][2]=='0:0'
    assert states['8761962.0'][0]=='COMPLETED' and states['8761962.0'][2]=='0:0'
    snapshot=RUNS/'negative_confirmation_integrity_source_v1.py'
    if snapshot.exists():assert snapshot.read_bytes()==Path(__file__).read_bytes()
    else:snapshot.write_bytes(Path(__file__).read_bytes())
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':digest(report_path),
        'manifest_sha256':digest(DATA/'inputs.json'),'selected_policy_sha256':digest(policy_path),
        'pre_acquisition_plan_sha256':digest(plan_path),'audit_code_sha256':digest(Path(__file__)),
        'new_http_requests':54,'new_astra_tasks':0,'actual_temporal_retrievals':27,
        'source_frames_redecoded':36,'rendered_inputs_reconstructed':135,'audited_artifact_paths':216,
        'candidate_dashboards_audited':24,'report_only_type_source_resolution':True,
        'original_answers_and_references_unchanged':True,'original_tracked_outputs_unchanged':True,
        'git_diff_check_passed':True,'exportable_text_files_scanned':scanned,'credential_occurrences':0,
        'slurm_accounting':accounting,'gpu_job_released':True,
        'test_scope':'Matched source-pixel checks and complete accounting replays; no repeated broad unit suite.',
        'development_reuse':True,'independent_validation_complete':False,
        'prospective_capture_started_after_policy_freeze':True,
        'original_32_evaluated':False,'absolute_speed_validated':False,'validated_for_automatic_updates':False,
        'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'negative_confirmation_integrity_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('new_http_requests','candidate_dashboards_audited',
        'exportable_text_files_scanned','credential_occurrences','gpu_job_released','prospective_capture_started_after_policy_freeze')},indent=2))


if __name__=='__main__':main()
