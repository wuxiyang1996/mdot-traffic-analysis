"""Run the selected local policy from a frozen, reference-free workload."""
import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import synchronized_guard_tool as guard
from . import unit_crossing_tool as crossing
from .evidence import SourceStore
from .local_pipeline_overlay import combine, apply_crossings, veto
from .pair_accounting import build
from .prepare import digest
from .protocol import CLASS_OPTIONS
from .trajectory_pair_route import read, rows, save

CODE = Path(__file__).parent.parent
# Freeze only execution/source-preparation dependencies, leaving evaluation separate.
MODULES = ('local_review_pipeline local_pipeline_overlay synchronized_guard_tool '
    'local_holdout_setup capture_long_holdout anchor_holdout_setup prepare_live_source '
    'candidate_run type_taxonomy protocol short_review timeline transport evidence track_bank '
    'prepare prepare_workload prepare_short routing geometry export pair_accounting '
    'verify_pairs pair_review synchronized_pair_evidence trajectory_pair_route unit_crossing_tool '
    'astra_reference anchor_point_review event_trajectory_audit').split()
TOP_FILES = ('qwen_client.py','measure.py','motion.py','fuse.py','speed.py','infer.py',
    'check_pose.py','live_holdout_detector.sbatch','traffic_server.sbatch','serve_jev.sh','jev_vllm_plugin.py',
    'camera_403028/geometry.json')


def utc():
    return datetime.now(timezone.utc).isoformat()


def audit_http(run,policy,evidence):
    cfg=read(run/'config.json');raw=rows(run/'results.jsonl')
    key='case_id' if 'requested_case_ids' in cfg else 'pair_id'
    expected=cfg['requested_case_ids' if key=='case_id' else 'requested_pair_ids']
    assert len(raw)==len(expected) and {r[key] for r in raw}==set(expected)
    for name,sha in cfg['code_sha256'].items():assert digest(run/'source'/name)==sha
    def inspect(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                evidence[value['path']]=digest(Path(value['path']))
                assert evidence[value['path']]==value['sha256']
            for child in value.values():inspect(child)
        elif isinstance(value,list):
            for child in value:inspect(child)
    for row in raw:
        inspect(row);assert row['http_requests']==len(row['http_attempts'])
    journal=rows(run/'http_journal.jsonl')
    starts=[r for r in journal if r['event']=='started'];ends=[r for r in journal if r['event']=='finished']
    ids=[a['attempt_id'] for r in raw for a in r['http_attempts']]
    assert len(starts)==len(ends)==len(ids)==len(set(ids))
    assert {r['attempt_id'] for r in starts}=={r['attempt_id'] for r in ends}==set(ids)
    assert all(r['started_utc']>policy['frozen_utc'] for r in starts)
    latency=sorted(r['latency_s'] for r in raw)
    return dict(records=len(raw),case_errors=sum(bool(r.get('error')) for r in raw),http_requests=len(ids),
        unfinished_or_unbound_http_attempts=0,model_operations=sum(r['model_calls'] for r in raw),
        tool_calls=sum(r['tool_calls'] for r in raw),median_latency_s=statistics.median(latency) if latency else None,
        p95_latency_s=latency[math.ceil(.95*len(latency))-1] if latency else None,results_sha256=digest(run/'results.jsonl'))


def freeze(selection, output, regression):
    assert not output.exists()
    selected, checked = read(selection), read(regression)
    assert checked['semantic_replay_passed'] and checked['new_http_requests'] == 0
    for name,sha in checked['generic_code_sha256'].items():assert digest(Path(name))==sha
    for name,sha in selected['evidence_sha256'].items():assert digest(Path(name))==sha
    files = [CODE/'traffic_review'/(n+'.py') for n in MODULES] + [CODE/n for n in TOP_FILES]
    policy = dict(frozen_utc=utc(), policy_id='local_jev_qwen_front_v1',
        selection=str(selection), selection_sha256=digest(selection), roles=selected['roles'],
        regression=str(regression), regression_sha256=digest(regression),
        runtime_code_sha256={str(p.relative_to(CODE)):digest(p) for p in files},
        detector_weights_path='.models/yolo11s.pt', detector_weights_sha256=digest(Path('.models/yolo11s.pt')),
        source_only_routing=True, references_available_to_candidate=False,
        automatic_updates_allowed=False, original_32_evaluated=False,
        absolute_speed_validated=False, policy_changes_require_new_validation=True)
    save(output/'frozen_policy.json',policy)
    for path in files:
        target=output/'source'/path.relative_to(CODE)
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    verify(output/'frozen_policy.json')
    return policy


def verify(path):
    policy=read(path)
    for name,sha in policy['runtime_code_sha256'].items():
        assert digest(CODE/name)==digest(path.parent/'source'/name)==sha,name
    assert digest(Path(policy['selection']))==policy['selection_sha256']
    assert digest(Path(policy['regression']))==policy['regression_sha256']
    assert digest(Path(policy['detector_weights_path']))==policy['detector_weights_sha256']
    return policy


def write_guarded_pairs(source,parent_run,graph_path,manifest,guard_run,output,policy_sha256):
    store=SourceStore(source)
    merged,expected=veto(store.events,read(graph_path),rows(parent_run/'results.jsonl'),
        guard.complete_reviews(manifest,rows(guard_run/'results.jsonl')))
    cfg=dict(read(parent_run/'config.json'),backend='qwen_parent_with_jev_synchronized_guard',
        selected_policy_sha256=policy_sha256,
        source_runs={str(p):digest(p/'results.jsonl') for p in (parent_run,guard_run)},
        raw_responses_preserved=True,source_operations_reused=True,assembly_additional_http_requests=0)
    save(output/'config.json',cfg)
    (output/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in merged))
    return expected


def empty_types(manifest,output):
    assert not manifest['cases'] and not output.exists()
    store=SourceStore(manifest['source_data'])
    save(output/'config.json',dict(dataset_id=manifest['dataset_id'],benchmark_kind=manifest['benchmark_kind'],
        backend='jev',mode='frozen_short_type_context_status',requested_case_ids=[],
        source_manifest_sha256=manifest['source_manifest_sha256'],track_bank_sha256=store.track_bank_sha256,
        type_labels=sorted(dict(CLASS_OPTIONS)),code_sha256={},empty_source_queue=True))
    (output/'results.jsonl').touch();(output/'http_journal.jsonl').touch()


def run(data,policy_path,output):
    policy=verify(policy_path)
    assert not output.exists(),'Use a fresh output; inspect partial attempts before any retry'
    typed,pairs=read(data/'candidate_inputs.json'),read(data/'pairs/inputs.json')
    assert all(c['task']=='vehicle_class' for c in typed['cases'])
    source=Path(typed['source_data']);store=SourceStore(source)
    assert pairs['source_data']==str(source)
    assert typed['source_manifest_sha256']==pairs['source_manifest_sha256']==digest(source/'source_events.json')
    input_freeze=read(data/'frozen_inputs.json')
    assert input_freeze['selection_policy_sha256']==digest(policy_path)
    assert input_freeze['candidate_input_sha256']==digest(data/'candidate_inputs.json')
    assert input_freeze['pair_input_sha256']==digest(data/'pairs/inputs.json')
    save(output/'pipeline_config.json',dict(started_utc=utc(),source_data=str(source),
        policy_path=str(policy_path),policy_sha256=digest(policy_path),
        input_freeze_sha256=digest(data/'frozen_inputs.json'),automatic_updates_allowed=False))
    started=time.perf_counter();stages=[]
    def stage(name,action):
        begin=utc();clock=time.perf_counter()
        try:
            value=action();state='completed';return value
        except BaseException:
            state='failed';raise
        finally:
            row=dict(stage=name,status=state,started_utc=begin,completed_utc=utc(),wall_time_s=time.perf_counter()-clock)
            stages.append(row)
            with (output/'stage_journal.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    def invoke(module,*args):
        subprocess.run([sys.executable,'-m','traffic_analysis.traffic_review.'+module,*map(str,args)],check=True)
    try:
        type_run=output/'types'
        stage('jev_types',lambda:invoke('candidate_run','--manifest',data/'candidate_inputs.json','--backend','jev','--output',type_run)
              if typed['cases'] else empty_types(typed,type_run))
        parent_run=output/'base_pairs'
        stage('qwen_pairs',lambda:invoke('verify_pairs','--data',data/'pairs','--backend','qwen','--output',parent_run))
        (parent_run/'http_journal.jsonl').touch(exist_ok=True)
        stage('parent_accounting',lambda:build(parent_run,store,output/'parent_accounting'))
        graph_path=output/'parent_accounting/identity_graph.json'
        manifest=stage('synchronized_prepare',lambda:guard.prepare(source,parent_run,graph_path,output/'guard_inputs'))
        guard_run=output/'guard'
        stage('jev_synchronized_guard',lambda:guard.run(output/'guard_inputs','jev',guard_run))
        expected=stage('guarded_pairs',lambda:write_guarded_pairs(source,parent_run,graph_path,manifest,guard_run,output/'guarded_pairs',digest(policy_path)))
        parent=stage('combined_accounting',lambda:combine(source,type_run,output/'guarded_pairs',output/'guarded',digest(policy_path)))
        assert read(output/'guarded/accounting/identity_graph.json')==expected
        stage('unit_prepare',lambda:crossing.prepare(source,output/'guarded/accounting/identity_graph.json',output/'unit_inputs'))
        stage('qwen_unit_crossings',lambda:crossing.run(output/'unit_inputs','qwen',output/'units'))
        (output/'units/http_journal.jsonl').touch(exist_ok=True)
        final=stage('dashboard',lambda:apply_crossings(parent,rows(output/'units/results.jsonl'),
            read(output/'unit_inputs/inputs.json'),output/'units',digest(output/'units/results.jsonl'),digest(policy_path)))
        evidence={}
        resources={name:audit_http(output/name,policy,evidence) for name in ('types','base_pairs','guard','units')}
        assert not any(r['case_errors'] for r in resources.values())
        assert sum(r['http_requests'] for r in resources.values())==final['selected_policy_resource_usage']['http_requests']
        all_attempts=[r['attempt_id'] for name in resources for r in rows(output/name/'http_journal.jsonl') if r['event']=='started']
        assert len(all_attempts)==len(set(all_attempts))
        save(output/'dashboard_review.json',final)
        save(output/'pipeline_receipt.json',dict(status='completed',completed_utc=utc(),stages=stages,
            wall_time_s=time.perf_counter()-started,resources=resources,evidence_sha256=evidence,
            policy_sha256=digest(policy_path),dashboard_sha256=digest(output/'dashboard_review.json'),
            actual_new_http_requests=len(all_attempts),reference_labels_loaded=False,
            includes_video_acquisition_and_detection_time=False,automatic_updates_allowed=False))
    except BaseException as error:
        save(output/'pipeline_failure.json',dict(failed_utc=utc(),error=f'{type(error).__name__}: {error}',
            stages=stages,wall_time_s=time.perf_counter()-started,partial_requests_preserved=True))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    c=s.add_parser('freeze');c.add_argument('--selection',type=Path,required=True);c.add_argument('--regression',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
    c=s.add_parser('run');c.add_argument('--data',type=Path,required=True);c.add_argument('--policy',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='freeze':freeze(a.selection,a.output,a.regression)
    else:run(a.data,a.policy,a.output)
