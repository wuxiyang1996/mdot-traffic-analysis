"""Seal the matched point comparison, corrected candidate replay and probe."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .anchor_point_review import DATA, read, rows
from .live_report import audit_ledger
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')


def main():
    report_path=RUNS/'anchor_point_report_v1.json';report=read(report_path)
    code=Path(__file__).parent;manifest=read(DATA/'inputs.json')
    assert report['report_code_sha256']==digest(code/'anchor_point_report.py')
    assert report['manifest_sha256']==digest(DATA/'inputs.json')
    for name,sha in manifest['code_sha256'].items():assert digest(code.parent/name)==digest(DATA/'source'/name)==sha
    for name,resource in report['resources'].items():
        assert digest(RUNS/f'anchor_point_{name}_v1/results.jsonl')==resource['results_sha256']
        assert resource['unfinished_or_unbound_http_attempts']==0 and resource['case_errors']==0
    old=read(RUNS/'anchor_holdout_integrity_v6.json')
    assert digest(RUNS/'anchor_holdout_report_v6.json')==old['report_sha256']
    old_report=read(RUNS/'anchor_holdout_report_v6.json')
    assert digest(Path(old_report['dashboard']))==old['dashboard_sha256']
    candidate_path=RUNS/'anchor_point_candidate_report_v2.json';candidate=read(candidate_path)
    assert candidate['point_report_sha256']==digest(report_path)
    assert candidate['dashboard_sha256']==digest(Path(candidate['dashboard']))
    payload=audit_ledger(Path(candidate['dashboard']),Path(manifest['source_data']))
    correction=candidate['provenance_correction']
    assert digest(Path(correction['supersedes_report']))==correction['superseded_report_sha256']
    assert correction['numerical_event_scenarios_unchanged']
    point_pair=RUNS/'anchor_point_jev_candidate_v2/pairs'
    assert read(point_pair/'config.json')['derivation_code_sha256']==digest(code/'anchor_point_assemble.py')
    for row in rows(point_pair/'results.jsonl'):
        assert 'anchor_contradiction' not in row
        assert 'box_mask_spatial_conflict' not in row.get('decision_origin','')
    probe=RUNS/'anchor_reasoning_probe_v1';probe_cfg=read(probe/'config.json');probe_rows=rows(probe/'results.jsonl')
    assert len(probe_rows)==1 and probe_rows[0]['case_id']==probe_cfg['case_id']
    assert digest(probe/'source.py')==probe_cfg['code_sha256']==digest(code/'anchor_reasoning_probe.py')
    journal=rows(probe/'http_journal.jsonl');started=[r for r in journal if r['event']=='started'];finished=[r for r in journal if r['event']=='finished']
    ids=[r['attempt_id'] for r in probe_rows[0]['http_attempts']]
    assert len(ids)==len(set(ids))==len(started)==len(finished)==probe_rows[0]['http_requests']
    assert set(ids)=={r['attempt_id'] for r in started}=={r['attempt_id'] for r in finished}
    assert all(r['started_utc']>probe_cfg['frozen_utc'] for r in started)
    for frame in probe_rows[0]['evidence']:assert digest(Path(frame['path']))==frame['sha256']
    snapshots={}
    for name in ('anchor_point_report.py','anchor_point_assemble.py','anchor_point_integrity.py',
                 'anchor_reasoning_probe.py','test_anchor_point.py','test_anchor_point_assemble.py'):
        dest=RUNS/'anchor_point_audit_source_v1'/name;dest.parent.mkdir(parents=True,exist_ok=True)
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
    assert not subprocess.check_output(['squeue','-h','-j','8761623','-o','%i %T'],text=True).strip()
    accounting=subprocess.check_output(['sacct','-j','8761623','--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states={line.split('|')[0]:line.split('|')[1:] for line in accounting.splitlines()}
    assert states['8761623'][0].startswith('CANCELLED') and states['8761623'][2]=='0:0'
    for key in ('8761623.0','8761623.1'):assert states[key][0]=='COMPLETED' and states[key][2]=='0:0'
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'comparison_report_sha256':digest(report_path),
        'candidate_report_sha256':digest(candidate_path),'candidate_dashboard_sha256':digest(Path(candidate['dashboard'])),
        'probe_results_sha256':digest(probe/'results.jsonl'),'manifest_sha256':digest(DATA/'inputs.json'),
        'prior_prospective_report_and_dashboard_unchanged':True,'original_tracked_outputs_unchanged':True,
        'audit_source_snapshots':snapshots,'original_frames_redecoded':report['original_frames_redecoded'],
        'rendered_evidence_files_verified':report['evidence_files_verified'],'matched_http_requests':report['actual_new_http_requests'],
        'probe_http_requests':probe_rows[0]['http_requests'],'total_new_http_requests':report['actual_new_http_requests']+probe_rows[0]['http_requests'],
        'new_astra_tasks':0,'new_coordinate_tests_passed':2,'new_provenance_test_passed':1,
        'test_scope':'Focused tests executed this stage; prior full-suite receipts are retained, not represented as rerun.',
        'git_diff_check_passed':True,'exportable_text_files_scanned':scanned,'credential_occurrences':0,
        'slurm_accounting':accounting,'gpu_job_released':True,
        'development_reuse':True,'independent_validation_complete':False,'original_32_evaluated':False,
        'absolute_speed_validated':False,'validated_for_automatic_updates':False,
        'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'anchor_point_integrity_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('total_new_http_requests','new_astra_tasks','rendered_evidence_files_verified',
        'exportable_text_files_scanned','credential_occurrences','gpu_job_released')},indent=2))


if __name__=='__main__':main()
