"""Continue the frozen local policy after a fully audited type-stage handoff."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import synchronized_guard_tool as guard
from . import unit_crossing_tool as crossing
from .evidence import SourceStore
from .local_pipeline_overlay import combine,apply_crossings
from .local_review_pipeline import verify,utc,audit_http,write_guarded_pairs
from .pair_accounting import build
from .prepare import digest
from .trajectory_pair_route import read,rows,save


def validate_types(data,policy_path,output):
    policy=verify(policy_path);inputs=read(data/'candidate_inputs.json')
    frozen=read(data/'frozen_inputs.json');original=read(output/'pipeline_config.json')
    assert original['policy_sha256']==frozen['selection_policy_sha256']==digest(policy_path)
    assert original['input_freeze_sha256']==digest(data/'frozen_inputs.json')
    assert frozen['candidate_input_sha256']==digest(data/'candidate_inputs.json')
    assert frozen['pair_input_sha256']==digest(data/'pairs/inputs.json')
    assert not (output/'base_pairs').exists(),'The original wrapper must not launch the next stage'
    config=read(output/'types/config.json');raw=rows(output/'types/results.jsonl')
    assert config['backend']=='jev' and config['mode']=='frozen_short_type_context_status'
    assert config['manifest_sha256']==digest(data/'candidate_inputs.json')
    assert config['requested_case_ids']==[r['case_id'] for r in inputs['cases']]
    assert len(raw)==len(inputs['cases']) and [r['case_id'] for r in raw]==config['requested_case_ids'],'Type stage is incomplete'
    assert not any(r.get('error') for r in raw)
    evidence={};resources=audit_http(output/'types',policy,evidence)
    store=SourceStore(inputs['source_data'])
    assert config['source_manifest_sha256']==digest(store.data_dir/'source_events.json')
    assert config['track_bank_sha256']==store.track_bank_sha256
    return resources,evidence


def checkpoint(data,policy,output):
    resources,evidence=validate_types(data,policy,output)
    handoff=read(data/'stage_boundary_handoff_plan.json')
    parent=Path('/proc')/str(handoff['wrapper_pid']);worker=Path('/proc')/str(handoff['type_worker_pid'])
    assert '\nState:\tT (stopped)\n' in (parent/'status').read_text()
    stat=(worker/'stat').read_text().rsplit(') ',1)[1].split()
    assert stat[0]=='Z' and int(stat[49])==0,'Verify the child has actually exited successfully'
    raw=rows(output/'types/results.jsonl')
    save(data/'type_checkpoint.json',dict(completed_utc=utc(),type_worker_exit_code=0,
        original_job_id=handoff['job_id'],wrapper_intentionally_held_before_base_pairs=True,
        policy_sha256=digest(policy),input_freeze_sha256=digest(data/'frozen_inputs.json'),
        type_config_sha256=digest(output/'types/config.json'),type_results_sha256=digest(output/'types/results.jsonl'),
        type_journal_sha256=digest(output/'types/http_journal.jsonl'),resources=resources,evidence_sha256=evidence,
        first_stage_started_utc=read(output/'pipeline_config.json')['started_utc'],
        last_type_completed_utc=max(r['completed_utc'] for r in raw),
        checkpoint_code_sha256=digest(Path(__file__)),new_model_requests=0))
    print(dict(checkpoint='complete',type_cases=len(raw),type_http_requests=resources['http_requests']))


def run(data,policy_path,output):
    policy=verify(policy_path);saved=read(data/'type_checkpoint.json')
    assert not (output/'continuation_config.json').exists()
    validate_types(data,policy_path,output)
    for suffix,key in [('config.json','type_config_sha256'),('results.jsonl','type_results_sha256'),('http_journal.jsonl','type_journal_sha256')]:
        assert digest(output/'types'/suffix)==saved[key]
    queued=subprocess.check_output(['squeue','-h','-j',str(saved['original_job_id'])],text=True)
    assert not queued.strip(),'Release the original allocation only after its type checkpoint succeeds'
    code=Path(__file__);expected=read(data/'continuation_plan.json')
    assert expected['code_sha256']==digest(code)==digest(data/'continuation_source'/code.name)
    save(output/'continuation_config.json',dict(started_utc=utc(),code_sha256=digest(code),
        type_checkpoint_sha256=digest(data/'type_checkpoint.json'),policy_sha256=digest(policy_path),
        input_freeze_sha256=digest(data/'frozen_inputs.json'),all_successful_type_answers_reused=True,
        inference_prompts_sampling_and_decision_code_unchanged=True))
    source=Path(read(data/'candidate_inputs.json')['source_data']);store=SourceStore(source)
    typed_elapsed=(datetime.fromisoformat(saved['last_type_completed_utc'])-datetime.fromisoformat(saved['first_stage_started_utc'])).total_seconds()
    stages=[dict(stage='jev_types',status='completed',started_utc=saved['first_stage_started_utc'],
        completed_utc=saved['last_type_completed_utc'],wall_time_s=typed_elapsed,
        reused_completed_stage=True,type_checkpoint_sha256=digest(data/'type_checkpoint.json'))]
    assert not (output/'stage_journal.jsonl').exists()
    (output/'stage_journal.jsonl').write_text(json.dumps(stages[0])+'\n')
    started=time.perf_counter()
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
        # Same stage bodies and frozen helpers as local_review_pipeline.run;
        # only the completed type stage and allocation boundary are reused.
        type_run=output/'types';parent_run=output/'base_pairs'
        stage('qwen_pairs',lambda:invoke('verify_pairs','--data',data/'pairs','--backend','qwen','--output',parent_run))
        (parent_run/'http_journal.jsonl').touch(exist_ok=True)
        stage('parent_accounting',lambda:build(parent_run,store,output/'parent_accounting'))
        graph_path=output/'parent_accounting/identity_graph.json'
        manifest=stage('synchronized_prepare',lambda:guard.prepare(source,parent_run,graph_path,output/'guard_inputs'))
        guard_run=output/'guard'
        stage('jev_synchronized_guard',lambda:guard.run(output/'guard_inputs','jev',guard_run))
        graph=stage('guarded_pairs',lambda:write_guarded_pairs(source,parent_run,graph_path,manifest,guard_run,output/'guarded_pairs',digest(policy_path)))
        parent=stage('combined_accounting',lambda:combine(source,type_run,output/'guarded_pairs',output/'guarded',digest(policy_path)))
        assert read(output/'guarded/accounting/identity_graph.json')==graph
        stage('unit_prepare',lambda:crossing.prepare(source,output/'guarded/accounting/identity_graph.json',output/'unit_inputs'))
        stage('qwen_unit_crossings',lambda:crossing.run(output/'unit_inputs','qwen',output/'units'))
        (output/'units/http_journal.jsonl').touch(exist_ok=True)
        final=stage('dashboard',lambda:apply_crossings(parent,rows(output/'units/results.jsonl'),
            read(output/'unit_inputs/inputs.json'),output/'units',digest(output/'units/results.jsonl'),digest(policy_path)))
        evidence={}
        resources={name:audit_http(output/name,policy,evidence) for name in ('types','base_pairs','guard','units')}
        assert not any(r['case_errors'] for r in resources.values())
        assert sum(r['http_requests'] for r in resources.values())==final['selected_policy_resource_usage']['http_requests']
        ids=[r['attempt_id'] for name in resources for r in rows(output/name/'http_journal.jsonl') if r['event']=='started']
        assert len(ids)==len(set(ids))
        save(output/'dashboard_review.json',final)
        end=utc();total_elapsed=(datetime.fromisoformat(end)-datetime.fromisoformat(saved['first_stage_started_utc'])).total_seconds()
        save(output/'pipeline_receipt.json',dict(status='completed',completed_utc=end,stages=stages,
            wall_time_s=total_elapsed,continuation_wall_time_s=time.perf_counter()-started,resources=resources,evidence_sha256=evidence,
            policy_sha256=digest(policy_path),dashboard_sha256=digest(output/'dashboard_review.json'),
            actual_new_http_requests=len(ids),request_scope='All unique inference attempts in the validation acquisition, across both allocations.',
            reused_type_stage_http_requests=resources['types']['http_requests'],continuation_new_http_requests=len(ids)-resources['types']['http_requests'],
            type_checkpoint_sha256=digest(data/'type_checkpoint.json'),allocation_handoff_included_in_wall_time=True,
            reference_labels_loaded=False,includes_video_acquisition_and_detection_time=False,automatic_updates_allowed=False))
    except BaseException as error:
        save(output/'continuation_failure.json',dict(failed_utc=utc(),error=f'{type(error).__name__}: {error}',
            stages=stages,continuation_wall_time_s=time.perf_counter()-started,partial_requests_preserved=True))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('checkpoint','run'))
    p.add_argument('--data',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();globals()[a.action](a.data,a.policy,a.output)
