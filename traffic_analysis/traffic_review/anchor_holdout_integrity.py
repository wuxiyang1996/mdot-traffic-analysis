"""Seal the completed v6 report, preserved sources and released resources."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .anchor_holdout_report import CAPTURE, COMBINED, PACKAGE, RUNS
from .anchor_tool import read, verify_policy
from .evidence import SourceStore
from .live_report import audit_ledger
from .prepare import digest


def main():
    verify_policy()
    report_path=RUNS/'anchor_holdout_report_v6.json';report=read(report_path)
    code=Path(__file__).parent
    assert report['report_code_sha256']==digest(code/'anchor_holdout_report.py')
    assert report['frozen_test_policy_sha256']==digest(PACKAGE/'frozen_policy.json')
    assert report['dashboard_sha256']==digest(Path(report['dashboard']))
    data=CAPTURE/'review';store=SourceStore(data)
    for name in store.source['artifacts']:store.artifact_path(name,Path('unused'))
    policy=read(PACKAGE/'frozen_policy.json')
    for name,sha in policy['runtime_code_sha256'].items():
        assert digest(code/name)==sha==digest(PACKAGE/'source'/name)
    for name,sha in report['prior_report_hashes'].items():assert digest(RUNS/name)==sha
    prior=read(RUNS/'guard_holdout_report_v5.json')
    old_dashboards=dict(prior['previous_dashboard_hashes'])
    old_dashboards.update({path:prior['dashboard_sha256'][k] for k,path in prior['dashboard_paths'].items()})
    for item in read(RUNS/'anchor_contradiction_report_v1.json')['datasets'].values():
        old_dashboards[item['dashboard']]=item['dashboard_sha256']
    for path,sha in old_dashboards.items():assert digest(Path(path))==sha
    final=audit_ledger(Path(report['dashboard']),data)
    by_id={e['event_id']:e for e in final['events']}
    for group in report['identity_groups']['plus_anchor_contradiction']:
        for key in group['members']:assert by_id[key]['scenario']['provisional_mph'] is None
    for case in report['proposed_exclusions']:
        scenario=by_id[case['event_id']]['scenario']
        assert not scenario['counted'] and scenario['provisional_mph'] is None
    for diagnostic in report['diagnostic_counterchecks']:
        assert digest(Path(diagnostic['path']))==diagnostic['sha256']
        for path,sha in diagnostic['evidence_sha256'].items():assert digest(Path(path))==sha
    snapshots={}
    for name in ('anchor_holdout_report.py','anchor_holdout_integrity.py','astra_identity_evaluate.py',
                 'astra_evaluate.py','live_report.py','merge_live_reference.py'):
        source=code/name;dest=RUNS/'anchor_holdout_audit_source_v6'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert dest.read_bytes()==source.read_bytes()
        else:dest.write_bytes(source.read_bytes())
        snapshots[name]=digest(dest)
    subprocess.run(['git','diff','--check'],check=True,capture_output=True)
    subprocess.run(['git','diff','--exit-code','--','MDOT_CHART','traffic_analysis/results',
                    'traffic_analysis/vehicle_review'],check=True,capture_output=True)
    # Inspect values privately; never print credentials or matched content.
    private=[]
    def collect(v):
        if isinstance(v,dict):
            for key,child in v.items():
                if any(s in key.lower() for s in ('key','token','password','secret')) and isinstance(child,str) and len(child)>=8:
                    private.append(child.encode())
                else:collect(child)
        elif isinstance(v,list):
            for child in v:collect(child)
    collect(read(Path('.runtime/gemma-original/access.json')))
    assert private
    scanned=0
    for raw in set(subprocess.check_output(['git','ls-files','-co','--exclude-standard','-z']).split(b'\0')):
        if not raw:continue
        path=Path(raw.decode())
        if path.suffix.lower() not in ('.py','.json','.jsonl','.csv','.md','.txt','.sh','.sbatch'):continue
        value=path.read_bytes();scanned+=1
        assert not any(secret in value for secret in private),'Credential in exportable artifact'
    jobs='8761399,8761409,8761433'
    assert not subprocess.check_output(['squeue','-h','-j',jobs,'-o','%i %T'],text=True).strip()
    accounting=subprocess.check_output(['sacct','-j',jobs,'--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states={r.split('|')[0]:r.split('|')[1:] for r in accounting.splitlines()}
    for job in ('8761399','8761409','8761433.0'):
        assert states[job][0]=='COMPLETED' and states[job][2]=='0:0'
    assert states['8761433'][0].startswith('CANCELLED') and states['8761433'][2]=='0:0'
    old_tests=RUNS/'anchor_grounding_integrity_v1.json';tests=read(old_tests)
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),
        'report_sha256':digest(report_path),'dashboard_sha256':digest(Path(report['dashboard'])),
        'frozen_test_policy_sha256':digest(PACKAGE/'frozen_policy.json'),
        'frozen_inference_sources_unchanged':True,'source_artifacts_verified':len(store.source['artifacts']),
        'model_evidence_files_verified_by_report':report['evidence_files_verified'],
        'prior_report_hashes':report['prior_report_hashes'],'prior_dashboards_verified':len(old_dashboards),
        'original_tracked_outputs_unchanged':True,'audit_source_snapshots':snapshots,
        'test_receipt':{'path':str(old_tests),'sha256':digest(old_tests),
            'review_tests_passed':tests['review_tests_passed'],'client_tests_passed':tests['client_tests_passed'],
            'scope':'Previously completed suite on unchanged core decision functions; not rerun for this report.',
            'new_validation':'Frozen-wrapper replay compatibility, all actual HTTP results, native mask reconstruction, report execution and source compilation.'},
        'git_diff_check_passed':True,'exportable_text_files_scanned':scanned,'credential_occurrences':0,
        'new_http_requests':report['actual_new_http_requests'],'new_local_image_inferences':report['actual_new_local_image_inferences'],
        'new_astra_tasks':report['astra_review_tasks']['total'],'unfinished_or_unbound_http_attempts':0,
        'slurm_accounting':accounting,'gpu_jobs_released':True,'server_release_deliberate_after_completed_inference':True,
        'prospective_validation_complete':True,'overall_acceptance_passed':False,
        'human_review_required':False,'reference_kind':report['reference_kind'],
        'original_32_evaluated':False,'absolute_speed_validated':False,
        'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'anchor_holdout_integrity_v6.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('prospective_validation_complete','overall_acceptance_passed',
        'exportable_text_files_scanned','credential_occurrences','new_http_requests','new_astra_tasks','gpu_jobs_released')},indent=2))


if __name__=='__main__':main()
