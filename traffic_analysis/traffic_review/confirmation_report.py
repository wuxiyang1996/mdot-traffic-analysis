"""Audit the frozen second sample and summarize identity-aware model agreement."""
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import references
from .prepare import digest


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    root=Path('traffic_analysis');data=root/'traffic_review_data';runs=root/'traffic_review_runs'
    package=data/'astra_confirmation_v2';policy=read(package/'frozen_policy.json')
    manifest,clips,units,segments,associations,provenance,receipts=references(package)
    assert digest(package/'candidate_inputs.json')==policy['candidate_input_sha256']
    assert digest(package/'pairs/inputs.json')==policy['pair_input_sha256']
    assert set(clips)==set(policy['selected_clips'])
    for name,expected in policy['code_sha256'].items():assert digest(package/'source'/name)==expected
    evidence={}
    def check_evidence(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                name=value['path']
                if name not in evidence:evidence[name]=digest(Path(name))
                assert evidence[name]==value['sha256']
            for child in value.values():check_evidence(child)
        elif isinstance(value,list):
            for child in value:check_evidence(child)
    resources={}
    for name in ('gemma','pairs'):
        run=runs/f'astra_confirmation_{name}_v2';config=read(run/'config.json');completed=rows(run/'results.jsonl')
        for path,expected in config['code_sha256'].items():assert digest(run/'source'/path)==expected
        key='case_id' if name=='gemma' else 'pair_id'
        requested=config['requested_case_ids' if name=='gemma' else 'requested_pair_ids']
        assert len(completed)==len(requested) and {r[key] for r in completed}==set(requested)
        assert not any(r.get('error') for r in completed)
        for row in completed:
            check_evidence(row)
            assert row['http_requests']==len(row['http_attempts'])
        journal=rows(run/'http_journal.jsonl')
        starts={r['attempt_id']:r for r in journal if r['event']=='started'}
        finishes={r['attempt_id']:r for r in journal if r['event']=='finished'}
        recorded=[a['attempt_id'] for r in completed for a in r['http_attempts']]
        assert len(starts)==len(finishes)==len(recorded)==len(set(recorded))
        assert set(starts)==set(finishes)==set(recorded)
        assert all(r['started_utc']>policy['frozen_utc'] for r in starts.values())
        latency=sorted(r['latency_s'] for r in completed)
        resources[name]={'completed':len(completed),'errors':0,'http_requests':len(starts),
            'unfinished_http_attempts':0,'tool_calls':sum(r['tool_calls'] for r in completed),
            'median_candidate_latency_s':statistics.median(latency),'p95_candidate_latency_s':latency[int(.95*len(latency))],
            'results_sha256':digest(run/'results.jsonl')}
    for clip in clips:
        packet=read(package/clip/'associations/inputs.json')
        for item in packet['items']:
            for frame in item['frames']:check_evidence(frame)
    overlay_file=runs/'astra_confirmation_combined_v2/dashboard_review.json'
    overlay=read(overlay_file);fused_config=read(overlay_file.parent/'config.json')
    assert fused_config['policy_selection']=='predeclared_confirmation_on_new_clips'
    assert fused_config['frozen_selection_sha256']==digest(package/'frozen_policy.json')
    for run,expected in fused_config['source_runs'].items():assert digest(Path(run)/'results.jsonl')==expected
    assert digest(overlay_file.parent/'source/fuse_validated_candidates.py')==fused_config['fusion_code_sha256']
    assert overlay['validated_for_automatic_updates'] is False
    by_id={e['event_id']:e for e in overlay['events']};assert len(by_id)==len(overlay['events'])==675
    old_file=runs/'astra_posthoc_selected_gemma_v1/dashboard_review.json';old=read(old_file)
    assert digest(old_file)==read(old_file.parent/'astra_identity_evaluation.json')['overlay_sha256']
    assert {e['event_id']:e['baseline'] for e in overlay['events']}=={e['event_id']:e['baseline'] for e in old['events']}
    for event in overlay['events']:
        scenario=event['scenario'];parent=by_id[scenario['canonical_event_id']]
        assert scenario['validated'] is False
        assert parent['scenario']['canonical_event_id']==parent['event_id']
        if scenario['counted']:assert parent['event_id']==event['event_id']
        if scenario.get('class_identity_binding') or scenario.get('crossing_time_status'):
            assert scenario['provisional_mph'] is None
    for condition in ('baseline','scenario'):
        aggregate=overlay[condition+'_aggregates'];counted=[e for e in overlay['events'] if e[condition]['counted']]
        assert len(counted)==aggregate['vehicles']==sum(aggregate['classes'].values())
        assert sum(x['vehicles'] for x in aggregate['per_lane'])==len(counted)
        assert math.isclose(aggregate['all_lanes_flow_veh_h'],len(counted)*3600/aggregate['observed_seconds'])
        for lane in aggregate['per_lane']:
            assert lane['vehicles']==sum(e[condition]['lane']==lane['lane'] for e in counted)
            assert math.isclose(lane['flow_veh_h_lane'],lane['vehicles']*3600/lane['observed_seconds'])
    type_result=read(runs/'astra_confirmation_type_scores_v2.json')
    pair_result=read(runs/'astra_confirmation_pair_scores_v2.json')
    identity=read(runs/'astra_confirmation_identity_v2.json')
    geometric=read(runs/'astra_confirmation_geometric_v2.json')
    assert type_result['results_sha256']==resources['gemma']['results_sha256']
    assert pair_result['results_sha256']==resources['pairs']['results_sha256']
    assert identity['overlay_sha256']==geometric['overlay_sha256']==digest(overlay_file)
    graph=read(runs/'astra_confirmation_pair_accounting_v2/identity_graph.json')
    wrong=set(pair_result['stages']['final']['known_wrong_merges'])
    accepted_pairs={p for c in graph['components'] for p in c['supporting_pair_ids']}
    retained_wrong=sorted(wrong&accepted_pairs)
    false_ids=[key for key,a in associations.items() if a['association_status']=='no_physical_vehicle']
    assert all(by_id[key]['scenario']['counted'] for key in false_ids)
    eligible=[x for x in type_result['details'] if x['eligible']]
    progress={'type_improvements':sum(x['correct'] and not x['baseline_correct'] for x in eligible),
              'type_regressions':sum(x['baseline_correct'] and not x['correct'] for x in eligible)}
    subprocess.run(['git','diff','--check'],capture_output=True,check=True)
    subprocess.run(['git','diff','--exit-code','--','MDOT_CHART','traffic_analysis/results','traffic_analysis/vehicle_review'],capture_output=True,check=True)
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Frozen selected policy on reserved source clips; no tuning on their results.',
        'reference_kind':'astra_model_reference_not_human_gold','source_clips':sorted(clips),
        'source_seconds':sum(c['duration_s'] for c in clips.values()),'confirmed_crossings':len(units),
        'reference_type_counts':{k:sum(u['vehicle_class']==k for u in units.values()) for k in ('car','truck','uncertain')},
        'reference_provenance':provenance,'association_provenance':receipts,
        'reviewer_context':'Three reused Astra reviewer agents, with previous work on different clips. No current candidate answers shown; full-clip enumeration preceded source anchors.',
        'astra_review_tasks':{'full_clip':4,'association':4,'internal_tokens_exposed':False},
        'session_independent':False,'resources':resources,'http_requests_total':sum(x['http_requests'] for x in resources.values()),
        'source_evidence_files_verified':len(evidence),'type_scores':type_result['tasks']['vehicle_class'],
        'type_changes':progress,'pair_stages':pair_result['stages'],'accepted_known_wrong_pairs':retained_wrong,
        'rejected_components':graph['rejected_components'],'identity_conditions':identity['conditions'],
        'geometric_conditions':{k:{x:v['resolved_region'][x] for x in ('missed_reference_units','extra_predicted_units','ambiguous_matches')} for k,v in geometric['conditions'].items()},
        'model_reference_checks':identity['model_reference_checks'],
        'new_confirmed_false_trigger_anchors':len(false_ids),'retained_false_trigger_anchor_ids':false_ids,
        'all_675_event_accounting_verified':True,'original_outputs_unchanged':True,
        'previous_selected_dashboard_unchanged':True,'validated_for_automatic_updates':False,
        'original_astra_32_evaluated':False,'absolute_speed_validated':False,
        'remaining_limits':['The original 32 cases remain unavailable; do not claim the reported 26/32 target.',
            'Both evaluable unknown type records received definite model answers; four matched reference-uncertain units remain incorrectly classified in the whole-event scenario.',
            'Ten reference units remain unrepresented and nine extra counted anchors remain after the selected policy.',
            'Five lane disagreements remain among 86 unambiguously matched units.',
            'Raw verified pair answers still contain three wrong merges; graph contradiction rejection is necessary.',
            'The four new false-trigger anchors are retained: pair verification is not an independent false-trigger classifier.',
            'The new clips share the same camera/session and adjacent-file context. Astra labels are model references, with their own uncertainty.',
            'Geometric proximity matching hides identity errors and must not replace the identity-aware scores.'],
        'policy_sha256':digest(package/'frozen_policy.json'),'overlay_sha256':digest(overlay_file),
        'audit_code_sha256':digest(Path(__file__))}
    (runs/'astra_confirmation_report_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('confirmed_crossings','http_requests_total','source_evidence_files_verified','type_changes','accepted_known_wrong_pairs','model_reference_checks')},indent=2))


if __name__=='__main__':main()
