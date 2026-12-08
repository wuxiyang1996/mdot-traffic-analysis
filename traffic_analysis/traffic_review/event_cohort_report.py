"""Re-evaluate unchanged earlier policies using whole-event trajectory references."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .anchor_holdout_report import group_reference
from .astra_identity_evaluate import evaluate, references, task_scores
from .event_cohort_audit import ROOT, PREVIOUS, read
from .event_trajectory_report import archive, copy_exact
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')
METRICS=('counted_anchors','optimistic_unit_matches','missed_unit_lower_bound','extra_anchor_lower_bound',
    'unambiguous_unit_matches','class_agreements','lane_agreements')


def merge(name,spec):
    inputs=Path(spec['inputs']);packet=read(inputs);path=inputs.with_name('astra_event_associations.json');d=read(path)
    assert digest(inputs)==spec['inputs_sha256']==d['inputs_sha256']
    for key in ('candidate_model_outputs_read_for_this_audit','prior_association_file_read_for_this_audit','historical_labels_read_for_this_audit'):
        assert d[key] is False
    expected={r['event_id']:r for r in packet['items']};items=d['items']
    assert len(items)==len(expected) and {r['event_id'] for r in items}==set(expected)
    original=Path(spec['original_package']);clip=spec['clip_id'];primary=original/clip
    assert digest(primary/'astra_reference.json')==spec['primary_reference_sha256']
    units={r['reference_id']:r for r in read(primary/'astra_reference.json')['vehicles']};annotations=[]
    for row in items:
        unit=row['unit_reference_id'];assert (row['association_status']=='matched_reference')==(unit is not None)
        assert unit is None or unit in units
        for key in ('association_status','event_evidence_kind','point_occupancy','track_continuity'):
            assert row[key] in packet['schema'][key]
        cited={str(Path(e['path'] if isinstance(e,dict) else e).resolve()) for e in row['evidence']}
        source=expected[row['event_id']]
        assert {str(Path(p).resolve()) for p in (source['initial_contact_sheet'],source['trajectory_sheet'],source['target_crop']['path'])}<=cited,row['event_id']
        for p in cited:assert Path(p).is_file()
        for e in row['evidence']:
            if isinstance(e,dict) and 'sha256' in e:assert digest(Path(e['path']))==e['sha256']
        annotations.append(dict(row,target_feature=row['event_evidence_kind'],vehicle_class=units[unit]['vehicle_class'] if unit else 'uncertain'))
    package=ROOT/name/'evaluation_package'
    for relative in ('manifest.json','candidate_inputs.json','pairs/inputs.json'):
        copy_exact(original/relative,package/relative)
    for relative in ('astra_reference.json','packet.json','endpoint_audit.json','associations/inputs.json'):
        copy_exact(primary/relative,package/clip/relative)
    for directory in primary.glob('detail_*'):
        if directory.is_dir():
            target=package/clip/directory.name
            if target.exists():assert target.resolve()==directory.resolve()
            else:target.symlink_to(directory.resolve(),target_is_directory=True)
    archive(package/clip/'astra_associations.json',{'clip_id':clip,'reviewer_model':d['reviewer_model'],
        'reference_kind':'astra_whole_event_trajectory_association','candidate_model_outputs_seen':False,
        'historical_labels_seen':False,'detector_proposals_seen':True,'items':annotations,
        'source_audit_path':str(path),'source_audit_sha256':digest(path),'reviewer_context':d['reviewer_context'],
        'primary_vehicle_reference_replaced':False,'scope':'posthoc_whole_event_reference_audit'})
    return package,{'path':str(path),'sha256':digest(path),'reviewer_context':d['reviewer_context'],
        'inputs_sha256':digest(inputs),'items':len(annotations)}


def main():
    manifest=read(ROOT/'manifest.json');original=read(PREVIOUS)
    assert digest(PREVIOUS)==manifest['source_prior_cohort_manifest_sha256']
    old_path=RUNS/'negative_confirmation_report_v1.json';old=read(old_path)
    seal=read(RUNS/'negative_confirmation_integrity_v1.json');assert digest(old_path)==seal['report_sha256']
    initial_report=read(RUNS/'point_presence_regression_report_v1.json')
    cohorts={};all_conditions={key:{} for key in old['conditions']};preserved={str(old_path):digest(old_path)}
    def remember(path,sha=None):
        path=Path(path);value=digest(path)
        if sha is not None:assert value==sha,str(path)
        preserved[str(path)]=value
    for name,spec in manifest['cohorts'].items():
        package,provenance=merge(name,spec)
        _,clips,units,segments,associations,ref_provenance,receipts=references(package)
        prior=original['cohorts'][name];prior_package=Path(spec['original_package']);clip=spec['clip_id']
        old_associations={r['event_id']:r for r in read(prior_package/clip/'astra_associations.json')['items']}
        remember(prior_package/clip/'astra_associations.json')
        remember(prior_package/clip/'astra_reference.json',spec['primary_reference_sha256'])
        remember(Path(prior['point_run'])/'results.jsonl',prior['point_results_sha256'])
        parent_path=RUNS/f'negative_confirm_parent_{name}_v1/dashboard_review.json';remember(parent_path)
        before=evaluate(package,parent_path,RUNS/f'event_cohort_parent_identity_{name}_v1.json')['conditions']
        parent=before['scenario'];baseline=before['baseline']
        parent_groups=group_reference(read(Path(prior['parent_ledger'])/'identity_graph.json'),associations)
        genuine={tuple(g['members']) for g in parent_groups if g['reference_kind']=='same_vehicle'}
        initial_path=Path(initial_report['datasets'][name]['dashboard']) if name!='v6' else RUNS/'anchor_point_jev_candidate_v2/combined/dashboard_review.json'
        remember(initial_path)
        initial=evaluate(package,initial_path,RUNS/f'event_cohort_initial_identity_{name}_v1.json')['conditions']['scenario']
        type_run=Path(old['type_source_resolutions'][name]['resolved_raw_type_run'] if name in old['type_source_resolutions'] else prior['type_run'])
        remember(type_run/'results.jsonl')
        types=task_scores(package,type_run,RUNS/f'event_cohort_type_scores_{name}_v1.json')
        changes=[{'event_id':key,'old_unit_reference_id':old_associations[key]['unit_reference_id'],
            'audited_unit_reference_id':row['unit_reference_id'],'point_occupancy':row['point_occupancy'],
            'event_evidence_kind':row['event_evidence_kind'],'reason':row['reason']}
            for key,row in associations.items() if row['unit_reference_id']!=old_associations[key]['unit_reference_id']]
        cohorts[name]={'source_events':len(associations),'reference_units':len(units),
            'represented_distinct_units':len({r['unit_reference_id'] for r in associations.values()}-{None}),
            'event_statuses':dict(Counter(r['association_status'] for r in associations.values())),
            'point_occupancy':dict(Counter(r['point_occupancy'] for r in associations.values())),
            'association_changes':changes,'audit_provenance':provenance,'primary_reference_provenance':ref_provenance,
            'evaluation_association_provenance':receipts,'baseline':baseline,'parent':parent,'initial_jev':initial,
            'parent_groups':parent_groups,'type_scores':types['tasks'].get('vehicle_class'),
            'primary_reference_concerns':[{'event_id':k,'concern':r['reference_concern']} for k,r in associations.items() if r.get('reference_concern')]}
        for condition,old_condition in old['conditions'].items():
            previous=old_condition['datasets'][name];path=Path(previous['dashboard']);remember(path,previous['dashboard_sha256'])
            result=evaluate(package,path,RUNS/f'event_cohort_{condition}_identity_{name}_v1.json')['conditions']['scenario']
            payload=read(path);out=path.parent.parent
            groups=group_reference(read(out/'accounting/identity_graph.json'),associations)
            derived=RUNS/f'negative_confirm_point_{condition}_{name}_v2/results.jsonl';remember(derived)
            raw=[json.loads(s) for s in derived.read_text().splitlines()]
            negatives=[r['event_id'] for r in raw if not r.get('error') and r['prediction']=='nonvehicle']
            counted_before={m['reference_id'] for m in parent['matches']};counted_after={m['reference_id'] for m in result['matches']}
            details=[]
            for event in negatives:
                reference=associations[event];unit=reference['unit_reference_id']
                details.append({'event_id':event,'event_unit_reference_id':unit,'event_status':reference['association_status'],
                    'point_occupancy':reference['point_occupancy'],'event_evidence_kind':reference['event_evidence_kind'],
                    'unit_represented_elsewhere_after_exclusion':unit in counted_after if unit else None,
                    'unit_lost_relative_to_parent':unit in counted_before and unit not in counted_after if unit else None})
            same_before={m['reference_id']:m for m in parent['matches'] if m['association_unambiguous']}
            same_after={m['reference_id']:m for m in result['matches'] if m['association_unambiguous']};common=set(same_before)&set(same_after)
            all_conditions[condition][name]={'parent':parent,'candidate':result,'retained_groups':groups,
                'all_true_parent_groups_retained':genuine<={tuple(g['members']) for g in groups},
                'invalid_groups_remaining':sum(g['reference_kind'] in ('contains_nonvehicle','different_real_vehicles') for g in groups),
                'exclusions':details,'whole_event_false_reference_records':sum(r['association_status']=='no_physical_vehicle' for r in associations.values()),
                'correct_whole_event_false_exclusions':sum(r['event_status']=='no_physical_vehicle' for r in details),
                'supported_vehicle_event_exclusions':sum(r['event_unit_reference_id'] is not None for r in details),
                'known_units_lost_by_exclusion':sorted({r['event_unit_reference_id'] for r in details if r['unit_lost_relative_to_parent']}),
                'same_unambiguous_class_units':{'n':len(common),'before_correct':sum(same_before[k]['class_agrees'] for k in common),
                    'after_correct':sum(same_after[k]['class_agrees'] for k in common)},
                'old_point_based_scores':{k:previous['candidate'][k] for k in METRICS},
                'dashboard':str(path),'dashboard_sha256':digest(path),'candidate_runtime_and_answers_changed':False,
                'retained_provisional_speeds':sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in payload['events'])}
    aggregate={}
    for condition,datasets in all_conditions.items():
        aggregate[condition]={'parent_misses':sum(d['parent']['missed_unit_lower_bound'] for d in datasets.values()),
            'candidate_misses':sum(d['candidate']['missed_unit_lower_bound'] for d in datasets.values()),
            'parent_extras':sum(d['parent']['extra_anchor_lower_bound'] for d in datasets.values()),
            'candidate_extras':sum(d['candidate']['extra_anchor_lower_bound'] for d in datasets.values()),
            'whole_event_false_reference_records':sum(d['whole_event_false_reference_records'] for d in datasets.values()),
            'correct_whole_event_false_exclusions':sum(d['correct_whole_event_false_exclusions'] for d in datasets.values()),
            'supported_vehicle_event_exclusions':sum(d['supported_vehicle_event_exclusions'] for d in datasets.values()),
            'known_units_lost_by_exclusion':{k:d['known_units_lost_by_exclusion'] for k,d in datasets.items() if d['known_units_lost_by_exclusion']},
            'all_true_parent_groups_retained':all(d['all_true_parent_groups_retained'] for d in datasets.values()),
            'invalid_groups_remaining':sum(d['invalid_groups_remaining'] for d in datasets.values())}
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'posthoc_reference_semantics_audit_of_all_earlier_presence_cohorts',
        'manifest_sha256':digest(ROOT/'manifest.json'),'source_events':sum(c['source_events'] for c in cohorts.values()),
        'reference_units':sum(c['reference_units'] for c in cohorts.values()),'cohorts':cohorts,'conditions':all_conditions,
        'condition_summary':aggregate,'previously_selected_condition':'jev_anchor_only','prior_report_sha256':digest(old_path),
        'preserved_original_artifact_sha256':preserved,'new_candidate_http_requests':0,'new_astra_task_submissions':4,
        'candidate_answers_changed':False,'primary_enumerations_changed':False,'prior_point_associations_replaced':False,
        'independent_new_test':False,'model_quality_improved':False,'original_32_evaluated':False,'absolute_speed_validated':False,
        'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False,'report_code_sha256':digest(Path(__file__))}
    (RUNS/'event_cohort_audit_report_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
