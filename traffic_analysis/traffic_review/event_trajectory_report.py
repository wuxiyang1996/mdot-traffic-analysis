"""Rescore unchanged candidates against a separately archived event-identity audit."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import evaluate, pair_scores, references, task_scores
from .event_trajectory_audit import DATA, PRIMARY, SOURCE, read
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')
PACKAGE=DATA/'evaluation_package'


def archive(path,value):
    text=json.dumps(value,indent=2)+'\n';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_text()==text,str(path)
    else:path.write_text(text)


def copy_exact(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():assert dest.read_bytes()==source.read_bytes()
    else:dest.write_bytes(source.read_bytes())


def main():
    manifest=read(DATA/'inputs.json');assert digest(PRIMARY/'astra_reference.json')==manifest['primary_reference_sha256']
    assert digest(SOURCE/'source_events.json')==manifest['source_manifest_sha256']
    old_report_path=RUNS/'presence_holdout_report_v7.json';old=read(old_report_path)
    seal=read(RUNS/'presence_holdout_integrity_v7.json');assert digest(old_report_path)==seal['report_sha256']
    for path,sha in seal['artifact_sha256'].items():assert digest(Path(path))==sha
    old_associations={r['event_id']:r for r in read(PRIMARY/'astra_associations.json')['items']}
    primary={v['reference_id']:v for v in read(PRIMARY/'astra_reference.json')['vehicles']}
    annotations=[];provenance=[]
    for i in (1,2,3):
        inputs=DATA/f'part_{i}/inputs.json';path=inputs.with_name('astra_event_associations.json');d=read(path)
        assert d['inputs_sha256']==digest(inputs)
        assert all(d[k] is False for k in ('candidate_model_outputs_seen','old_association_answers_seen_for_this_window','historical_labels_seen'))
        expected={r['event_id']:r for r in read(inputs)['items']}
        assert len(d['items'])==len(expected) and {r['event_id'] for r in d['items']}==set(expected)
        for row in d['items']:
            unit=row['unit_reference_id'];assert (row['association_status']=='matched_reference')==(unit is not None)
            assert unit is None or unit in primary
            for key in ('association_status','event_evidence_kind','point_occupancy','track_continuity'):
                assert row[key] in manifest['schema'][key]
            cited={str(Path(p['path'] if isinstance(p,dict) else p).resolve()) for p in row['evidence']}
            for p in row['evidence']:
                if isinstance(p,dict) and 'sha256' in p:assert digest(Path(p['path']))==p['sha256']
            source=expected[row['event_id']]
            assert {str(Path(source[k]).resolve()) for k in ('initial_contact_sheet','trajectory_sheet')}<=cited
            for p in cited:assert Path(p).is_file()
            annotations.append(dict(row,target_feature=row['event_evidence_kind'],
                vehicle_class=primary[unit]['vehicle_class'] if unit else 'uncertain'))
        provenance.append({'path':str(path),'sha256':digest(path),'inputs_sha256':digest(inputs),
            'reviewer_agent':d['reviewer_agent'],'reviewer_context':d['reviewer_context'],'items':len(d['items'])})
    assert {r['event_id'] for r in annotations}==set(old_associations) and len(annotations)==len(old_associations)
    for name in ('manifest.json','candidate_inputs.json','pairs/inputs.json'):
        copy_exact(PRIMARY.parent/name,PACKAGE/name)
    for name in ('astra_reference.json','packet.json','endpoint_audit.json','associations/inputs.json'):
        copy_exact(PRIMARY/name,PACKAGE/'live_v7'/name)
    for source in PRIMARY.glob('detail_*'):
        if source.is_dir():
            target=PACKAGE/'live_v7'/source.name
            if target.exists():assert target.resolve()==source.resolve()
            else:target.symlink_to(source.resolve(),target_is_directory=True)
    association={'clip_id':'live_v7','reviewer_model':'gpt-6.2-astra',
        'reference_kind':'astra_event_trajectory_association','candidate_model_outputs_seen':False,
        'historical_labels_seen':False,'detector_proposals_seen':True,
        'association_scope':'whole_source_event_trajectory_with_separate_exact_point_occupancy',
        'primary_reference_replaced':False,'items':annotations,'provenance':provenance}
    archive(PACKAGE/'live_v7/astra_associations.json',association)
    _,clips,units,segments,assoc,_,_=references(PACKAGE)
    paths={'gemma_and_verified_pairs':RUNS/'presence_holdout_base_v7/dashboard_review.json',
        'plus_qwen_guard':RUNS/'presence_holdout_qwen_combined_v7/dashboard_review.json',
        'plus_initial_jev':RUNS/'presence_holdout_initial_v7/combined/dashboard_review.json',
        'plus_conditional_jev':Path(old['dashboard'])}
    scores={name:evaluate(PACKAGE,path,RUNS/f'event_trajectory_{name}_identity_v1.json') for name,path in paths.items()}
    conditions={'automatic':scores['gemma_and_verified_pairs']['conditions']['baseline'],
        **{name:score['conditions']['scenario'] for name,score in scores.items()}}
    task=task_scores(PACKAGE,RUNS/'presence_holdout_gemma_v7',RUNS/'event_trajectory_type_scores_v1.json')
    pairs=pair_scores(PACKAGE,RUNS/'presence_holdout_pairs_v7',RUNS/'event_trajectory_pair_scores_v1.json')
    changes=[{'event_id':r['event_id'],'prior_point_based_unit':old_associations[r['event_id']]['unit_reference_id'],
        'audited_event_unit':r['unit_reference_id'],'point_occupancy':r['point_occupancy'],
        'event_evidence_kind':r['event_evidence_kind'],'reason':r['reason']}
        for r in annotations if r['unit_reference_id']!=old_associations[r['event_id']]['unit_reference_id']]
    event_false=[r for r in annotations if r['association_status']=='no_physical_vehicle']
    final_exclusions=[dict(r,event_unit_reference_id=assoc[r['event_id']]['unit_reference_id']) for r in old['proposed_exclusions']]
    physical_exclusions=[r for r in final_exclusions if r['event_unit_reference_id']]
    old_conditions=old['identity_conditions'];compared={}
    for name,current in conditions.items():
        previous=old_conditions[name];compared[name]={k:{'old_point_association':previous[k],'event_trajectory_association':current[k]}
            for k in ('counted_anchors','optimistic_unit_matches','missed_unit_lower_bound','extra_anchor_lower_bound',
                'unambiguous_unit_matches','lane_agreements','class_agreements')}
    final=conditions['plus_conditional_jev'];parent=conditions['plus_qwen_guard']
    contract={'point_label_scope':'Occupancy of a pixel in one decoded frame.',
        'event_label_scope':'Physical unit represented by a source trajectory and its crossing evidence.',
        'point_nonvehicle_implies_false_event':False,
        'outside_or_uncertain_point_can_have_supported_event_identity':True,
        'policy_review':'The point-only deletion premise is unsupported; no automatic-update acceptance is granted.',
        'unknown_type_changes_count':False}
    overlay=read(paths['gemma_and_verified_pairs'])
    overlay['offline_reference_audit']={'scope':'evaluation_only_not_runtime_model_inputs','package':str(PACKAGE),
        'association_sha256':digest(PACKAGE/'live_v7/astra_associations.json'),'primary_reference_sha256':manifest['primary_reference_sha256'],
        'conditions':{name:{k:v for k,v in value.items() if k not in ('matches','unrepresented_reference_units')}
            for name,value in conditions.items()},'contract':contract}
    for event in overlay['events']:
        row=assoc[event['event_id']]
        event['offline_reference_event']={k:row[k] for k in ('unit_reference_id','association_status','event_evidence_kind','point_occupancy','track_continuity')}
    dashboard=RUNS/'event_trajectory_reference_overlay_v1.json';archive(dashboard,overlay)
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':manifest['scope'],
        'is_new_model_performance_improvement':False,'is_new_independent_test_acquisition':False,
        'primary_vehicle_reference_unchanged':True,'original_point_associations_preserved':True,
        'all_candidate_predictions_unchanged':True,'prior_report_path':str(old_report_path),'prior_report_sha256':digest(old_report_path),
        'manifest_sha256':digest(DATA/'inputs.json'),'association_provenance':provenance,
        'source_records':len(annotations),'reference_units':len(units),
        'represented_distinct_units':len({r['unit_reference_id'] for r in annotations}-{None}),
        'event_association_statuses':dict(Counter(r['association_status'] for r in annotations)),
        'point_occupancy_groups':dict(Counter(r['point_occupancy'] for r in annotations)),
        'event_evidence_kinds':dict(Counter(r['event_evidence_kind'] for r in annotations)),
        'association_changes':changes,'identity_conditions':conditions,'prior_score_comparison':compared,
        'type_scores':task['tasks']['vehicle_class'],'prior_type_scores':old['original_three_class_type_scores'],
        'type_score_change_is_reference_eligibility_only':True,'pair_stages':pairs['stages'],
        'primary_reference_concerns':[{'event_id':r['event_id'],'concern':r['reference_concern']} for r in annotations if r.get('reference_concern')],
        'final_jev_proposed_exclusions':final_exclusions,
        'acceptance':{'misses_not_increased_vs_parent':final['missed_unit_lower_bound']<=parent['missed_unit_lower_bound'],
            'no_supported_vehicle_event_excluded':not physical_exclusions,
            'confirmed_false_event_coverage':len(event_false),'false_event_recall':None if not event_false else sum(not r['event_unit_reference_id'] for r in final_exclusions)/len(event_false),
            'false_event_recall_inconclusive':not event_false,'jev_automatic_deletion_accepted':False},
        'contract':contract,'reference_overlay':str(dashboard),'reference_overlay_sha256':digest(dashboard),
        'new_candidate_http_requests':0,'new_astra_task_submissions':3,'astra_internal_token_usage_exposed':False,
        'provisional_speed_estimates':old['provisional_speed_summary']['estimates'],'absolute_speed_validated':False,
        'original_32_evaluated':False,'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False,
        'report_code_sha256':digest(Path(__file__))}
    (RUNS/'event_trajectory_audit_report_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('source_records','reference_units','represented_distinct_units','point_occupancy_groups','acceptance','type_scores')},indent=2))


if __name__=='__main__':main()
