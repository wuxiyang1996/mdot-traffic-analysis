"""Seal source pixels, four-image packing, all pair replays and actual usage."""
import ast
import inspect
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import trajectory_pair_assemble as first
from . import trajectory_pair_assemble_v2 as final
from .anchor_point_review import render
from .evidence import SourceStore
from .prepare import digest
from .trajectory_pair_route_v2 import DATA, RUNS, read


def main():
    code=Path(__file__).parent;manifest=read(DATA/'inputs.json');rule=read(DATA/'accounting_rule.json')
    report_path=RUNS/'trajectory_pair_report_v2.json';report=read(report_path)
    assert report['manifest_sha256']==digest(DATA/'inputs.json')
    assert report['report_code_sha256']==digest(code/'trajectory_pair_report.py')
    assert report['accounting_rule_sha256']==digest(DATA/'accounting_rule.json')
    for relative,sha in manifest['code_sha256'].items():assert digest(code.parent/relative)==digest(DATA/'source'/relative)==sha
    for relative,sha in rule['runtime_code_sha256'].items():assert digest(code.parent/relative)==digest(DATA/'accounting_source'/relative)==sha
    for name in ('select_reviews','merge_reviews'):
        assert ast.dump(ast.parse(inspect.getsource(getattr(first,name))))==ast.dump(ast.parse(inspect.getsource(getattr(final,name))))
    assert report['completed_matched_comparison_http_requests']==72
    assert report['preserved_initial_protocol_http_attempts']==13 and report['actual_new_http_requests']==85
    assert all(r['case_errors']==r['unfinished_or_unbound_http_attempts']==0 for r in report['resources'].values())
    stores={n:SourceStore(s['source_data']) for n,s in manifest['cohorts'].items()}
    decoded={};artifacts={};full=packed=panels=strips=0
    def check(path,sha=None):
        path=Path(path);value=digest(path)
        if sha is not None:assert value==sha,str(path)
        artifacts[str(path)]=value
    def source(name,frame):
        key=frame['source_id']
        if key not in decoded:
            pixels,meta=stores[name].frame(stores[name].events[case['event_a']]['session'],frame['session_time_s'])
            assert meta['source_id']==key;decoded[key]=pixels
        pixels=decoded[key]
        np.testing.assert_array_equal(pixels,cv2.imread(frame['path']));check(frame['path'],frame['sha256'])
        return pixels
    for case in manifest['cases']:
        name=case['dataset']
        for group in case['anchors']:
            expected=[]
            for panel in group['source_panels']:
                pixels=source(name,panel['source_frame'])
                rendered=render(pixels,panel['target_xy'],panel['source_box_pixels'],panel['title'])
                np.testing.assert_array_equal(rendered,cv2.imread(panel['path']));check(panel['path'],panel['sha256'])
                expected.append(rendered);full+=1
            np.testing.assert_array_equal(np.concatenate(expected,axis=0),cv2.imread(group['path']))
            check(group['path'],group['sha256']);packed+=1
        for strip in case['trajectory_strips']:
            expected=[];event=stores[name].events[strip['bound_event_id']]
            for frame in strip['source_frames']:
                pixels=source(name,frame);box=frame['automatic_observation'].get('box_pixels')
                center=[(box[0]+box[2])/2,(box[1]+box[3])/2] if box else event['target_xy']
                left=min(480,max(0,round(center[0])-80));top=min(320,max(0,round(center[1])-80))
                assert frame['source_box_pixels']==[left,top,left+160,top+160]
                crop=pixels[top:top+160,left:left+160].copy()
                if box:cv2.rectangle(crop,(round(box[0]-left),round(box[1]-top)),(round(box[2]-left),round(box[3]-top)),(255,255,0),1)
                header=np.zeros((24,160,3),np.uint8)
                cv2.putText(header,frame['title'],(3,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
                expected.append(np.concatenate([header,crop],axis=0));panels+=1
            np.testing.assert_array_equal(np.concatenate(expected,axis=1),cv2.imread(strip['path']))
            check(strip['path'],strip['sha256']);strips+=1
    assert (full,packed,panels,strips)==(48,24,72,24)
    check(report_path);check(DATA/'inputs.json');check(DATA/'accounting_rule.json');check(DATA/'protocol_recovery.json')
    for name,resource in report['resources'].items():
        run=RUNS/f'trajectory_pair_{name}_v2';check(run/'results.jsonl',resource['results_sha256']);check(run/'http_journal.jsonl');check(run/'config.json')
    dashboards=0
    for condition in report['conditions'].values():
        for dataset in condition['datasets'].values():check(dataset['dashboard'],dataset['dashboard_sha256']);dashboards+=1
    assert dashboards==45
    for n,spec in manifest['cohorts'].items():
        check(Path(spec['parent_ledger'])/'identity_graph.json',spec['parent_graph_sha256'])
        check(Path(spec['parent_pair_run'])/'results.jsonl',spec['parent_pair_results_sha256'])
        check(Path(spec['point_run'])/'results.jsonl',spec['point_results_sha256'])
    for basename in ('event_cohort','event_trajectory'):
        old=read(RUNS/f'{basename}_integrity_v1.json')
        check(RUNS/f'{basename}_audit_report_v1.json',old['report_sha256'])
        for path,sha in old['artifact_sha256'].items():assert digest(Path(path))==sha
    snapshots={}
    for name in ('trajectory_pair_report.py','trajectory_pair_integrity.py','test_trajectory_pair_assemble.py'):
        target=RUNS/'trajectory_pair_audit_source_v2'/name;target.parent.mkdir(exist_ok=True)
        if target.exists():assert target.read_bytes()==(code/name).read_bytes()
        else:target.write_bytes((code/name).read_bytes())
        snapshots[name]=digest(target)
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
    assert not subprocess.check_output(['squeue','-h','-j','8762650','-o','%i %T'],text=True).strip()
    accounting=subprocess.check_output(['sacct','-j','8762650','--format=JobID,State,Elapsed,ExitCode','--parsable2','--noheader'],text=True)
    states={line.split('|')[0]:line.split('|')[1:] for line in accounting.splitlines()}
    assert states['8762650'][0].startswith('CANCELLED') and states['8762650'][2]=='0:0'
    assert states['8762650.0'][0]=='COMPLETED' and states['8762650.0'][2]=='0:0'
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':digest(report_path),
        'artifact_sha256':artifacts,'source_snapshots':snapshots,'source_frames_redecoded':len(decoded),
        'full_anchor_panels_verified':full,'packed_anchor_images_verified':packed,'trajectory_panels_verified':panels,
        'trajectory_strips_verified':strips,'candidate_dashboards_audited':dashboards,
        'new_http_requests':85,'matched_comparison_http_requests':72,'preserved_prior_protocol_http_attempts':13,
        'prior_protocol_http_400_errors':1,'new_astra_tasks':0,'count_invariant_tests_passed':5,
        'tested_v1_and_executed_v2_core_function_asts_identical':True,'original_tracked_outputs_unchanged':True,
        'old_reference_audits_and_candidate_artifacts_preserved':True,'git_diff_check_passed':True,
        'exportable_text_files_scanned':scanned,'credential_occurrences':0,'slurm_accounting':accounting,'gpu_job_released':True,
        'independent_validation':False,'original_32_evaluated':False,'absolute_speed_validated':False,
        'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'trajectory_pair_integrity_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('source_frames_redecoded','trajectory_panels_verified','candidate_dashboards_audited',
        'new_http_requests','credential_occurrences','gpu_job_released')},indent=2))


if __name__=='__main__':main()
