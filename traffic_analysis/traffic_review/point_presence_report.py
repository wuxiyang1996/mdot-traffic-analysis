"""Score the unchanged JEV presence route on all three prior source cohorts."""
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_holdout_report import audit_http, group_reference
from .anchor_point_review import ordered_options, prompt, render
from .astra_identity_evaluate import evaluate, references
from .fuse_validated_candidates import fuse
from .live_report import audit_ledger
from .point_presence import DATA, PARENT, RUNS, verify_selected
from .point_presence_assemble import assemble
from .prepare import digest


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    verify_selected();manifest=read(DATA/'inputs.json')
    assert digest(PARENT)==manifest['parent_manifest_sha256']
    compatibility=read(DATA/'wrapper_compatibility.json');code=Path(__file__).parent
    assert compatibility['source_only_runner_adapter_sha256']==digest(code/'point_presence.py')
    assert compatibility['assembly_code_sha256']==digest(code/'point_presence_assemble.py')
    evidence={};resources={};datasets={};all_details=[]
    for name,spec in manifest['datasets'].items():
        inputs=Path(spec['inputs']);local=read(inputs);run=Path(spec['point_run']);cfg=read(run/'config.json')
        assert digest(inputs)==spec['inputs_sha256']==cfg['manifest_sha256']
        assert cfg['backend']=='jev' and cfg['condition']=='anchor_crop'
        resources[name]=audit_http(run,manifest,evidence)
        cases={c['case_id']:c for c in local['cases']};raw=rows(run/'results.jsonl')
        assert set(cfg['requested_case_ids'])==set(cases)
        for row in raw:
            case=cases[row['case_id']];source=case['source_frame']
            assert row['started_utc']>manifest['frozen_utc']
            assert digest(Path(source['path']))==source['sha256']
            pixels=cv2.imread(source['path'])
            if not row.get('error'):assert len(row['evidence'])==2 and len(row['calls'])==1
            for i,frame in enumerate(row['evidence']):
                assert frame['source_id']==source['source_id'] and not frame['resize_applied']
                assert frame['unannotated_source_sha256']==source['sha256']
                expected=render(pixels,case['target_xy'],frame['source_box_pixels'],'SAME FRAME CROP' if i else 'FULL ANCHOR')
                np.testing.assert_array_equal(cv2.imread(frame['path']),expected)
            if row['calls']:
                call=row['calls'][0];options=ordered_options(case['case_id'])
                assert call['options']==options and list(call['options'])==list(options)
                assert call['prompt']==prompt(case,options)
        package=Path(spec['reference_package_for_later_scoring'])
        _,_,units,segments,associations,provenance,receipts=references(package)
        assert {r['event_id'] for r in raw}==set(associations)
        details=[]
        for row in raw:
            a=associations[row['event_id']]
            reference='vehicle' if a['unit_reference_id'] else 'nonvehicle' if a['association_status']=='no_physical_vehicle' else 'unresolved'
            prediction='unresolved' if row.get('error') or row['prediction']=='unresolved' else 'nonvehicle' if row['prediction']=='nonvehicle' else 'vehicle'
            details.append({'dataset':name,'case_id':row['case_id'],'event_id':row['event_id'],
                'reference_presence':reference,'unit_reference_id':a['unit_reference_id'],
                'target_feature':a.get('target_feature'),'raw_prediction':row['prediction'],
                'predicted_presence':prediction,'error':row.get('error')})
        all_details+=details
        parent_ledger=Path(spec['parent_ledger']);pair_run=Path(spec['parent_pair_run']);type_run=Path(spec['type_run'])
        for path,key in ((pair_run/'results.jsonl','pair_results_sha256'),(parent_ledger/'identity_graph.json','pair_graph_sha256'),
                         (type_run/'results.jsonl','type_results_sha256')):assert digest(path)==spec[key]
        parent=RUNS/f'point_presence_parent_{name}_v1'
        if not (parent/'dashboard_review.json').exists():fuse(type_run,pair_run,parent_ledger,parent,data_dir=Path(spec['source_data']))
        output=RUNS/f'point_presence_candidate_{name}_v1'
        assemble(inputs,run,parent_ledger,type_run,output)
        dashboard=output/'combined/dashboard_review.json'
        before=evaluate(package,parent/'dashboard_review.json',RUNS/f'point_presence_parent_identity_{name}_v1.json')
        after=evaluate(package,dashboard,RUNS/f'point_presence_candidate_identity_{name}_v1.json')
        payload=audit_ledger(dashboard,Path(spec['source_data']))
        original_groups=group_reference(read(parent_ledger/'identity_graph.json'),associations)
        groups=group_reference(read(output/'accounting/identity_graph.json'),associations)
        true_before={tuple(g['members']) for g in original_groups if g['reference_kind']=='same_vehicle'}
        kept={tuple(g['members']) for g in groups}
        excluded=[r for r in details if r['predicted_presence']=='nonvehicle']
        real=[r['event_id'] for r in excluded if r['reference_presence']=='vehicle']
        unresolved=[r['event_id'] for r in excluded if r['reference_presence']=='unresolved']
        false=[r for r in details if r['reference_presence']=='nonvehicle']
        correct=[r['event_id'] for r in excluded if r['reference_presence']=='nonvehicle']
        b=before['conditions']['scenario'];a=after['conditions']['scenario']
        by_id={e['event_id']:e for e in payload['events']}
        for r in excluded:
            assert not by_id[r['event_id']]['scenario']['counted']
            assert by_id[r['event_id']]['scenario']['provisional_mph'] is None
        for g in groups:
            for key in g['members']:assert by_id[key]['scenario']['provisional_mph'] is None
        checks={'no_known_real_vehicle_excluded':not real,'no_unresolved_reference_excluded':not unresolved,
            'all_true_groups_retained':true_before<=kept,
            'misses_not_increased':a['missed_unit_lower_bound']<=b['missed_unit_lower_bound'],
            'count_errors_not_increased':a['matched_event_error_lower_bound']<=b['matched_event_error_lower_bound'],
            'no_invalid_retained_groups':not any(g['reference_kind'] in ('contains_nonvehicle','different_real_vehicles') for g in groups)}
        ca={r['reference_id']:r for r in b['matches'] if r['association_unambiguous']}
        cb={r['reference_id']:r for r in a['matches'] if r['association_unambiguous']};common=set(ca)&set(cb)
        datasets[name]={'source_events':len(raw),'reference_units':len(units),'reference_provenance':provenance,
            'association_provenance':receipts,'unresolved_reference_segments':segments,
            'presence_groups':{label:{'n':sum(r['reference_presence']==label for r in details),
                'predictions':dict(Counter(r['predicted_presence'] for r in details if r['reference_presence']==label))}
                for label in ('vehicle','nonvehicle','unresolved')},
            'known_real_vehicle_exclusions':real,'unresolved_reference_exclusions':unresolved,
            'correct_false_trigger_proposals':correct,'false_trigger_recall':len(correct)/len(false) if false else None,
            'identity_conditions':{'automatic':before['conditions']['baseline'],'parent':b,'point_candidate':a},
            'parent_groups':original_groups,'candidate_groups':groups,'regression_checks':checks,
            'same_unambiguous_class_units':{'n':len(common),'before_correct':sum(ca[k]['class_agrees'] for k in common),
                'after_correct':sum(cb[k]['class_agrees'] for k in common)},
            'point_type_predictions_applied':False,'dashboard':str(dashboard),'dashboard_sha256':digest(dashboard),
            'selected_policy_resources':payload['selected_policy_resource_usage'],
            'retained_provisional_speeds':sum(e['scenario']['provisional_mph'] is not None for e in payload['events'] if e['scenario']['counted'])}
    checks={key:all(d['regression_checks'][key] for d in datasets.values()) for key in next(iter(datasets.values()))['regression_checks']}
    checks['no_case_errors']=not any(r['case_errors'] for r in resources.values())
    checks['passes_all_regression_checks']=all(checks.values())
    diagnostic_path=RUNS/'point_presence_diagnostic_v3_minus9_astra.json'
    diagnostic=read(diagnostic_path)
    assert diagnostic['event_id']=='B:live_v3:-9'
    for source in diagnostic['sources']:assert digest(Path(source['path']))==source['sha256']
    latencies=[r['latency_s'] for spec in manifest['datasets'].values() for r in rows(Path(spec['point_run'])/'results.jsonl')]
    selected=read(RUNS/'anchor_point_report_v1.json')['details']['jev_anchor_crop']
    combined=all_details+[{'reference_presence':r['reference_presence'],'predicted_presence':r['predicted_presence']} for r in selected]
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_regression_on_complete_prior_cohorts',
        'reference_kind':'astra_model_reference_not_human_gold','independent_validation':False,
        'selected_before_regression':True,'no_prompt_or_rule_changes_during_regression':True,
        'manifest_sha256':digest(DATA/'inputs.json'),'wrapper_compatibility':compatibility,
        'datasets':datasets,'details':all_details,'regression_checks':checks,'resources':resources,
        'regression_presence_groups':{label:{'n':sum(r['reference_presence']==label for r in all_details),
            'predictions':dict(Counter(r['predicted_presence'] for r in all_details if r['reference_presence']==label))} for label in ('vehicle','nonvehicle','unresolved')},
        'combined_development_presence_groups':{label:{'n':sum(r['reference_presence']==label for r in combined),
            'predictions':dict(Counter(r['predicted_presence'] for r in combined if r['reference_presence']==label))} for label in ('vehicle','nonvehicle','unresolved')},
        'combined_scope_note':'Includes the v6 sample on which the backend was selected; not independent test accuracy.',
        'actual_new_http_requests':sum(r['http_requests'] for r in resources.values()),
        'actual_crop_tool_calls':sum(r['tool_calls'] for r in resources.values()),'new_astra_tasks':1,
        'median_case_latency_s':statistics.median(latencies),
        'diagnostic':{'path':str(diagnostic_path),'sha256':digest(diagnostic_path),
            'selection':'Outcome-selected disagreement: the only known physical record proposed for exclusion.',
            'reference_answers_or_scores_replaced':False,'new_independent_validation_sample':False,
            'scope':'Separate source-only Astra diagnostic; does not alter original labels or denominators.'},
        'source_frames_redecoded':sum(read(Path(s['inputs']))['source_frames_redecoded_and_match_prior'] for s in manifest['datasets'].values()),
        'evidence_files_verified':len(evidence),'original_32_evaluated':False,'absolute_speed_validated':False,
        'validated_for_automatic_updates':False,'uploaded':False,'pushed':False,'deployed':False,
        'report_code_sha256':digest(Path(__file__))}
    (RUNS/'point_presence_regression_report_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'groups':report['regression_presence_groups'],'checks':checks,'http':report['actual_new_http_requests']},indent=2))


if __name__=='__main__':main()
