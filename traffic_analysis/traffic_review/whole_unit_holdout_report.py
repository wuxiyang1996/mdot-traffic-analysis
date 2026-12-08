"""Audit the frozen prospective whole-unit test, with no new inference calls."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import evaluate, pair_scores, references, task_scores
from .component_overlay import build as component_overlay
from .evidence import SourceStore
from .fuse_validated_candidates import fuse
from .live_report import audit_ledger, audit_run
from .prepare import digest
from .whole_unit_validation import BASE, CAPTURE, PACKAGE, read, save


RUNS=Path('traffic_analysis/traffic_review_runs')
TYPE=RUNS/'whole_unit_holdout_gemma_v4'
PAIRS=RUNS/'whole_unit_holdout_pairs_v4'
LEDGER=RUNS/'whole_unit_holdout_pair_accounting_v4'
COMPONENT=RUNS/'whole_unit_holdout_jev_v4'
DIRECT=RUNS/'whole_unit_holdout_direct_v4'
COMBINED=RUNS/'whole_unit_holdout_combined_v4'


def main():
    data=CAPTURE/'review';policy=read(PACKAGE/'frozen_policy.json');plan=read(PACKAGE/'pre_acquisition_plan.json')
    capture=read(CAPTURE/'capture.json');old=Path(plan['policy_file']);code=Path(__file__).parent
    assert digest(old)==plan['policy_sha256']==policy['selection_policy_sha256']
    assert digest(PACKAGE/'pre_acquisition_plan.json')==policy['pre_acquisition_plan_sha256']
    assert plan['created_utc']<capture['started_utc']<policy['frozen_utc']
    for path,key in [(PACKAGE/'candidate_inputs.json','candidate_input_sha256'),
                     (PACKAGE/'pairs/inputs.json','pair_input_sha256'),
                     (CAPTURE/'capture.json','capture_receipt_sha256'),
                     (CAPTURE/'window.mp4','source_video_sha256'),
                     (data/'source_events.json','source_manifest_sha256')]:assert digest(path)==policy[key]
    assert digest(CAPTURE/'window.ts')==capture['transport_sha256']
    for name,sha in policy['runtime_code_sha256'].items():
        assert digest(PACKAGE/'source'/name)==sha==digest(code/name)
    for name,sha in policy['preparation_code_sha256'].items():assert digest(PACKAGE/'source'/name)==sha
    assert digest(code.parent/'qwen_client.py')==policy['client_code_sha256']
    store=SourceStore(data)
    for name in store.source['artifacts']:store.artifact_path(name,Path('unused'))
    evidence={};resources={k:audit_run(run,policy,evidence) for k,run in [('types',TYPE),('pairs',PAIRS)]}
    graph=read(LEDGER/'identity_graph.json');groups=graph['components']
    component_rows=[json.loads(s) for s in (COMPONENT/'results.jsonl').read_text().splitlines()]
    assert {r['event_id'] for r in component_rows}=={g['canonical_event_id'] for g in groups}
    if groups:resources['whole_unit']=audit_run(COMPONENT,policy,evidence)
    else:resources['whole_unit']={'records':0,'http_requests':0,'tool_calls':0,'case_errors':0,
                                'note':'No accepted groups: conditional stage was not invoked.'}
    if not (DIRECT/'dashboard_review.json').exists():
        fuse(TYPE,PAIRS,LEDGER,DIRECT,PACKAGE/'frozen_policy.json',data)
    if not (COMBINED/'dashboard_review.json').exists():
        component_overlay(TYPE,COMPONENT,PAIRS,LEDGER,data,COMBINED)
    baseline=audit_ledger(DIRECT/'dashboard_review.json',data)
    combined=audit_ledger(COMBINED/'dashboard_review.json',data)
    before={e['event_id']:e for e in baseline['events']};after={e['event_id']:e for e in combined['events']}
    for key in before:
        for field in ('counted','lane','canonical_event_id','provisional_mph'):
            assert before[key]['scenario'][field]==after[key]['scenario'][field]
    # Preserve frozen runners' development metadata. Bind prospective scope in
    # a separate receipt rather than retroactively rewriting their config.
    binding={'scope':'prospective_new_acquisition_same_camera','pre_acquisition_plan_sha256':digest(PACKAGE/'pre_acquisition_plan.json'),
        'frozen_test_policy_sha256':digest(PACKAGE/'frozen_policy.json'),
        'inference_code_matches_development_selected_policy':True,
        'raw_component_metadata_retains_development_labels':True,
        'dashboard_sha256':digest(COMBINED/'dashboard_review.json'),
        'validated_for_automatic_updates':False}
    if not (COMBINED/'prospective_binding.json').exists():save(COMBINED/'prospective_binding.json',binding)
    else:assert read(COMBINED/'prospective_binding.json')==binding
    direct=evaluate(PACKAGE,DIRECT/'dashboard_review.json',RUNS/'whole_unit_holdout_direct_identity_v4.json')
    full=evaluate(PACKAGE,COMBINED/'dashboard_review.json',RUNS/'whole_unit_holdout_identity_v4.json')
    tasks=task_scores(PACKAGE,TYPE,RUNS/'whole_unit_holdout_type_scores_v4.json')
    pairs=pair_scores(PACKAGE,PAIRS,RUNS/'whole_unit_holdout_pair_scores_v4.json')
    _,clips,units,segments,associations,provenance,receipts=references(PACKAGE)
    component_scores=[];mapping={'car':'passenger_car','uncertain':'unknown','truck':'truck','bus':'bus','motorcycle':'motorcycle'}
    for row in component_rows:
        known={associations.get(k,{}).get('unit_reference_id') for k in row['component_members']}-{None}
        complete=all(associations.get(k,{}).get('unit_reference_id') is not None for k in row['component_members'])
        unit=units[next(iter(known))] if complete and len(known)==1 else None
        reference=mapping[unit['vehicle_class']] if unit else None
        component_scores.append({'event_id':row['event_id'],'members':row['component_members'],
            'reference_unit_ids':sorted(known),'reference_class':reference,'prediction':row['prediction'],
            'eligible':unit is not None,'correct':row['prediction']==reference if unit else None,
            'group_identity_unambiguous':complete and len(known)==1})
    accepted={p for g in groups for p in g['supporting_pair_ids']}
    retained_wrong=sorted(accepted & set(pairs['stages']['final']['known_wrong_merges']))
    false=[key for key,a in associations.items() if a['association_status']=='no_physical_vehicle']
    maps={name:{m['reference_id']:m for m in scores['matches'] if m['association_unambiguous']}
          for name,scores in [('automatic',direct['conditions']['baseline']),('selected',full['conditions']['scenario'])]}
    common=sorted(set(maps['automatic'])&set(maps['selected']))
    paired={'same_reference_units':len(common),
        'automatic_correct':sum(maps['automatic'][k]['class_agrees'] for k in common),
        'selected_correct':sum(maps['selected'][k]['class_agrees'] for k in common),
        'improved':[k for k in common if not maps['automatic'][k]['class_agrees'] and maps['selected'][k]['class_agrees']],
        'regressed':[k for k in common if maps['automatic'][k]['class_agrees'] and not maps['selected'][k]['class_agrees']],
        'note':'Only units with unambiguous identity in both conditions; separate count metrics retain losses caused by a false merge.'}
    counter_path=PACKAGE/'live_v4/pair_countercheck/astra_identity_check.json'
    counter=read(counter_path)
    assert counter['prior_candidate_answers_seen'] is False and counter['prior_association_answers_seen'] is False
    assert counter['relation']=='different_units'
    for path in counter['evidence']:assert Path(path).is_file()
    gate={'valid_single_unit_groups':sum(c['eligible'] for c in component_scores),
          'correct_types_on_valid_groups':sum(c['correct'] is True for c in component_scores),
          'known_mixed_identity_groups':sum(len(c['reference_unit_ids'])>1 for c in component_scores),
          'mixed_identity_groups_answering_unknown':sum(len(c['reference_unit_ids'])>1 and c['prediction']=='unknown' for c in component_scores),
          'note':'The whole-unit prompt requires unknown when anchors do not support one unit; a shared car label is not an identity check.'}
    past={}
    for name in ('live_direct_combined_v3','live_combined_v3','gemma_event_jev_whole_unit_live_development_v2'):
        path=RUNS/name/'dashboard_review.json';past[name]=digest(path)
    assert digest(BASE/'whole_unit_policy_v1/selection_evidence.snapshot.json')==read(old)['selection_evidence_sha256']
    prior_live=read(RUNS/'live_report_v3.json')
    assert past['live_direct_combined_v3']==prior_live['direct_overlay_sha256']
    assert past['live_combined_v3']==prior_live['overlay_sha256']
    prior_jev=read(RUNS/'gemma_event_jev_whole_unit_live_development_v2/astra_identity_evaluation.json')
    assert past['gemma_event_jev_whole_unit_live_development_v2']==prior_jev['overlay_sha256']
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':binding['scope'],
        'policy_id':policy['policy_id'],'frozen_test_policy_sha256':digest(PACKAGE/'frozen_policy.json'),
        'reference_kind':'astra_model_reference_not_human_gold','human_review_required':False,
        'same_camera_as_development':True,'new_acquisition':True,'camera_capture_wall_clock_verified':False,
        'source_seconds':sum(c['duration_s'] for c in clips.values()),'reference_units':len(units),
        'reference_types':dict(Counter(u['vehicle_class'] for u in units.values())),
        'unresolved_reference_segments':segments,'reference_provenance':provenance,'association_provenance':receipts,
        'original_three_class_type_scores':tasks['tasks']['vehicle_class'],
        'identity_conditions':{'automatic':direct['conditions']['baseline'],'gemma_and_verified_pairs':direct['conditions']['scenario'],
                               'plus_jev_whole_units':full['conditions']['scenario']},
        'whole_unit_details':component_scores,'pair_stages':pairs['stages'],
        'whole_unit_identity_and_type_check':gate,'paired_unique_unit_class_comparison':paired,
        'accepted_known_wrong_pairs':retained_wrong,'model_reference_checks':full['model_reference_checks'],
        'known_false_anchors':false,'retained_known_false_anchors':[k for k in false if after[k]['scenario']['counted']],
        'resources':resources,'actual_new_http_requests':sum(r['http_requests'] for r in resources.values()),
        'astra_review_tasks':{'full_video_windows':3,'source_associations':3,'targeted_identity_countercheck':1,
                              'reused_reviewers':3,'internal_token_usage_exposed':False},
        'false_merge_countercheck':dict(counter,annotation_sha256=digest(counter_path),
             scope='Targeted diagnostic after a disagreement, not another independent benchmark sample.'),
        'evidence_files_verified':len(evidence),'flow_and_speed':combined['scenario_aggregates'],
        'count_lane_and_speed_policy_unchanged_by_whole_unit_stage':True,
        'previous_dashboard_hashes':past,'runtime_policy_changed':False,'validated_for_automatic_updates':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,'uploaded':False,'pushed':False,'deployed':False,
        'acceptance_decision':{'automatic_count_changes_accepted':False,
            'reason':'One accepted component merges distinct cars and increases the missed-unit lower bound from three to four.',
            'additional_jev_type_gain_on_this_acquisition':0,
            'whole_unit_stage_identity_conflict_detected':False,
            'next_required_work':'Develop and separately test a source-identity check for proposed merges; retain the failed frozen result.'},
        'scope_binding':binding,'report_code_sha256':digest(Path(__file__))}
    (RUNS/'whole_unit_holdout_report_v4.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('reference_units','reference_types','whole_unit_details','actual_new_http_requests')},indent=2))


if __name__=='__main__':main()
