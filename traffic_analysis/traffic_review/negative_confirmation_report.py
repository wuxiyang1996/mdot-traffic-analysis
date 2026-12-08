"""Audit matched confirmation views and replay every conditional policy unchanged."""
import copy
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_holdout_report import audit_http, group_reference
from .astra_identity_evaluate import evaluate, references
from .evidence import SourceStore
from .fuse_validated_candidates import fuse
from .live_report import audit_ledger
from .negative_confirmation import (BACKENDS, CONDITIONS, DATA, RUNS, ordered_options,
                                    point, prompt, read, rows, temporal_panel)
from .point_presence_assemble import assemble
from .point_presence import verify_selected
from .prepare import digest


def derive(spec,confirmation_run,output):
    """Combine saved operations, never claim the replay sent a new HTTP request."""
    parent=Path(spec['point_run']);raw=copy.deepcopy(rows(parent/'results.jsonl'))
    checks={r['event_id']:r for r in rows(confirmation_run/'results.jsonl')}
    for row in raw:
        check=checks.get(row['event_id'])
        if check is None:continue
        assert not row.get('error') and row['prediction']=='nonvehicle'
        row['negative_confirmation']=copy.deepcopy(check)
        row['initial_prediction']=row['prediction']
        row['prediction']=('unresolved' if check.get('error') or check['prediction']=='unresolved'
            else 'nonvehicle' if check['prediction']=='nonvehicle' else 'vehicle_unknown')
        row['decision_origin']='initial_nonvehicle_and_separate_confirmation'
        row['decision_is_derived']=True
        row['evidence'] += [dict(f,id='confirmation_'+f['id']) for f in check['evidence']]
        for call in check['calls']:
            row['calls'].append(dict(call,stage='negative_confirmation',
                visible_ids=['confirmation_'+key for key in call['visible_ids']]))
        row['tool_trace']+=check['tool_trace'];row['http_attempts']+=check['http_attempts']
        for field in ('model_calls','tool_calls','http_requests','latency_s'):row[field]+=check[field]
        row['latency_note']='Sum of saved stages, not a newly timed full pipeline.'
    confirmation_config=read(confirmation_run/'config.json')
    cfg=dict(read(parent/'config.json'),backend='jev_then_'+confirmation_config['backend'],
        condition='anchor_crop_then_'+confirmation_config['condition'],
        benchmark_kind='development_conditional_confirmation_replay',
        confirmation_run=str(confirmation_run),confirmation_results_sha256=digest(confirmation_run/'results.jsonl'),
        parent_run=str(parent),parent_results_sha256=digest(parent/'results.jsonl'),
        derivation_code_sha256=digest(Path(__file__)),new_http_requests_for_derivation=0)
    output.mkdir(parents=True,exist_ok=True);text=''.join(json.dumps(r)+'\n' for r in raw)
    if (output/'config.json').exists():
        assert read(output/'config.json')==cfg and (output/'results.jsonl').read_text()==text
    else:
        (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        (output/'results.jsonl').write_text(text)
        (output/'derivation_source.py').write_bytes(Path(__file__).read_bytes())
    return raw


def main():
    verify_selected()
    prior_receipt=read(RUNS/'point_presence_regression_integrity_v1.json')
    assert digest(RUNS/'point_presence_regression_report_v1.json')==prior_receipt['report_sha256']
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    for relative,sha in manifest['code_sha256'].items():assert digest(code.parent/relative)==digest(DATA/'source'/relative)==sha
    cases={r['case_id']:r for r in manifest['cases']}
    cohorts=copy.deepcopy(manifest['cohorts']);resolutions={}
    for name,spec in cohorts.items():
        declared=Path(spec['type_run']);cfg=read(declared/'config.json')
        if cfg['backend'] not in BACKENDS:
            # The v6 manifest names a combined dashboard, not its raw type run.
            # Resolve its recorded source, without changing frozen model inputs.
            candidates=[]
            for source,sha in cfg['source_runs'].items():
                path=Path(source);assert digest(path/'results.jsonl')==sha
                local=read(path/'config.json');raw=rows(path/'results.jsonl')
                if local['backend']=='gemma' and raw and all(r.get('task')=='vehicle_class' for r in raw):candidates.append(path)
            assert len(candidates)==1
            spec['type_run']=str(candidates[0]);resolutions[name]={'manifest_declared_path':str(declared),
                'resolved_raw_type_run':str(candidates[0]),'results_sha256':digest(candidates[0]/'results.jsonl'),
                'reason':'Reporting-only resolution from the existing combined ledger source_runs; frozen inference inputs and raw answers unchanged.'}
    stores={k:SourceStore(v['source_data']) for k,v in cohorts.items()}
    for spec in cohorts.values():
        assert digest(Path(spec['inputs']))==spec['inputs_sha256']
        assert digest(Path(spec['point_run'])/'results.jsonl')==spec['point_results_sha256']
    refs={k:references(Path(v['reference_package_for_later_scoring'])) for k,v in cohorts.items()}
    evidence={};resources={};details={};images={};source_frames={};outputs={};rendered=0
    for backend in BACKENDS:
        for condition in CONDITIONS:
            key=backend+'_'+condition;run=RUNS/f'negative_confirm_{key}_v1';cfg=read(run/'config.json')
            assert cfg['manifest_sha256']==digest(DATA/'inputs.json') and cfg['backend']==backend and cfg['condition']==condition
            resources[key]=audit_http(run,manifest,evidence);raw=rows(run/'results.jsonl');detail=[]
            for row in raw:
                case=cases[row['case_id']];association=refs[case['dataset']][4][row['event_id']]
                reference='vehicle' if association['unit_reference_id'] else 'nonvehicle' if association['association_status']=='no_physical_vehicle' else 'unresolved'
                detail.append({'case_id':row['case_id'],'event_id':row['event_id'],'dataset':case['dataset'],
                    'reference':reference,'prediction':row['prediction'],'error':row.get('error'),
                    'exclusion_proposed':not row.get('error') and row['prediction']=='nonvehicle'})
                if row.get('error'):continue
                expected_count=3 if condition=='temporal' else 2
                assert len(row['evidence'])==expected_count and len(row['calls'])==1
                call=row['calls'][0];assert call['prompt']==prompt(case,ordered_options(case['case_id']))
                assert list(call['options'].items())==list(ordered_options(case['case_id']).items())
                src=case['source_frame'];pixels=cv2.imread(src['path'])
                source_frames[src['source_id']]=(case,src)
                for i,frame in enumerate(row['evidence'][:2]):
                    expected=point.render(pixels,case['target_xy'],frame['source_box_pixels'],
                        'SAME FRAME CROP' if i else 'FULL ANCHOR')
                    np.testing.assert_array_equal(cv2.imread(frame['path']),expected);rendered+=1
                    k=(case['case_id'],i)
                    if k in images:assert images[k]==frame['sha256']
                    else:images[k]=frame['sha256']
                if condition=='temporal':
                    frame=row['evidence'][2];panels=[]
                    assert len(frame['source_frames'])==3 and frame['resize_applied'] is False
                    for source in frame['source_frames']:
                        source_frames[source['source_id']]=(case,source)
                        pixels=cv2.imread(source['path'])
                        panels.append(temporal_panel(pixels,source['source_box_pixels'],source['session_time_s']))
                    expected=np.concatenate(panels,axis=1)
                    np.testing.assert_array_equal(cv2.imread(frame['path']),expected);rendered+=1
                    k=(case['case_id'],2)
                    if k in images:assert images[k]==frame['sha256']
                    else:images[k]=frame['sha256']
            details[key]=detail
    for case,source in source_frames.values():
        pixels,meta=stores[case['dataset']].frame(case['session'],source['session_time_s'])
        assert meta['source_id']==source['source_id']
        np.testing.assert_array_equal(pixels,cv2.imread(source['path']))
    for backend in BACKENDS:
        for condition in CONDITIONS:
            key=backend+'_'+condition;run=RUNS/f'negative_confirm_{key}_v1';datasets={}
            for name,spec in cohorts.items():
                parent=RUNS/f'negative_confirm_parent_{name}_v1'
                if not (parent/'dashboard_review.json').exists():
                    fuse(Path(spec['type_run']),Path(spec['parent_pair_run']),Path(spec['parent_ledger']),parent,
                        data_dir=Path(spec['source_data']))
                derived=RUNS/f'negative_confirm_point_{key}_{name}_v2'
                combined=derive(spec,run,derived)
                output=RUNS/f'negative_confirm_candidate_{key}_{name}_v2'
                payload=assemble(Path(spec['inputs']),derived,Path(spec['parent_ledger']),Path(spec['type_run']),output)
                dashboard=output/'combined/dashboard_review.json'
                audit_ledger(dashboard,Path(spec['source_data']))
                before=evaluate(Path(spec['reference_package_for_later_scoring']),parent/'dashboard_review.json',
                    RUNS/f'negative_confirm_parent_identity_{name}_v1.json')
                after=evaluate(Path(spec['reference_package_for_later_scoring']),dashboard,
                    RUNS/f'negative_confirm_identity_{key}_{name}_v2.json')
                association=refs[name][4];negative={r['event_id'] for r in combined if not r.get('error') and r['prediction']=='nonvehicle'}
                groups=group_reference(read(output/'accounting/identity_graph.json'),association)
                by_id={e['event_id']:e for e in payload['events']}
                for event_id in negative:
                    assert not by_id[event_id]['scenario']['counted']
                    assert by_id[event_id]['scenario']['provisional_mph'] is None
                for group in groups:
                    for event_id in group['members']:assert by_id[event_id]['scenario']['provisional_mph'] is None
                parent_groups=group_reference(read(Path(spec['parent_ledger'])/'identity_graph.json'),association)
                genuine={tuple(g['members']) for g in parent_groups if g['reference_kind']=='same_vehicle'}
                real=[e for e in negative if association[e]['unit_reference_id']]
                unresolved=[e for e in negative if not association[e]['unit_reference_id'] and association[e]['association_status']!='no_physical_vehicle']
                all_false=[e for e,a in association.items() if a['association_status']=='no_physical_vehicle']
                before_score=before['conditions']['scenario'];after_score=after['conditions']['scenario']
                ca={r['reference_id']:r for r in before_score['matches'] if r['association_unambiguous']}
                cb={r['reference_id']:r for r in after_score['matches'] if r['association_unambiguous']};common=set(ca)&set(cb)
                datasets[name]={'source_events':len(combined),'all_nonvehicle_reference_records':len(all_false),
                    'reference_provenance':refs[name][5],'association_provenance':refs[name][6],
                    'correct_false_trigger_proposals':sorted(negative&set(all_false)),
                    'known_real_vehicle_exclusions':sorted(real),'unresolved_reference_exclusions':sorted(unresolved),
                    'parent':before_score,'candidate':after_score,'retained_groups':groups,
                    'all_true_groups_retained':genuine<={tuple(g['members']) for g in groups},
                    'misses_not_increased':after_score['missed_unit_lower_bound']<=before_score['missed_unit_lower_bound'],
                    'invalid_groups_remaining':sum(g['reference_kind'] in ('contains_nonvehicle','different_real_vehicles') for g in groups),
                    'same_unambiguous_class_units':{'n':len(common),'before_correct':sum(ca[k]['class_agrees'] for k in common),
                        'after_correct':sum(cb[k]['class_agrees'] for k in common)},
                    'dashboard':str(dashboard),'dashboard_sha256':digest(dashboard),
                    'selected_policy_resources':payload['selected_policy_resource_usage'],
                    'retained_provisional_speeds':sum(e['scenario']['provisional_mph'] is not None for e in payload['events'] if e['scenario']['counted'])}
            detail=details[key]
            outputs[key]={'routed_presence_groups':{label:{'n':sum(r['reference']==label for r in detail),
                'predictions':dict(Counter(r['prediction'] if not r['error'] else 'error' for r in detail if r['reference']==label))}
                for label in ('vehicle','nonvehicle','unresolved')},'datasets':datasets,
                'no_physical_or_unresolved_exclusions':not any(d['known_real_vehicle_exclusions'] or d['unresolved_reference_exclusions'] for d in datasets.values()),
                'all_eight_prior_correct_nonvehicle_proposals_retained':sum(len(d['correct_false_trigger_proposals']) for d in datasets.values())==8,
                'whole_cohort_false_triggers_identified':sum(len(d['correct_false_trigger_proposals']) for d in datasets.values()),
                'whole_cohort_nonvehicle_reference_records':sum(d['all_nonvehicle_reference_records'] for d in datasets.values()),
                'all_true_groups_retained':all(d['all_true_groups_retained'] for d in datasets.values()),
                'misses_not_increased':all(d['misses_not_increased'] for d in datasets.values()),
                'invalid_groups_remaining':sum(d['invalid_groups_remaining'] for d in datasets.values())}
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_conditional_negative_confirmation',
        'manifest_sha256':digest(DATA/'inputs.json'),'report_code_sha256':digest(Path(__file__)),
        'previous_regression_report_sha256':prior_receipt['report_sha256'],
        'previous_regression_results_unchanged':True,
        'type_source_resolutions':resolutions,
        'parent_source_events':manifest['parent_source_events'],'routed_events':len(cases),'details':details,'conditions':outputs,
        'resources':resources,'actual_new_http_requests':sum(v['http_requests'] for v in resources.values()),
        'actual_temporal_tool_calls':sum(v['tool_calls'] for v in resources.values()),
        'source_frames_redecoded':len(source_frames),'rendered_model_inputs_reconstructed':rendered,
        'all_artifact_paths_verified':len(evidence),'new_astra_tasks':0,
        'reference_kind':'reused_astra_model_reference_not_human_gold','point_types_applied':False,
        'independent_validation':False,'validated_for_automatic_updates':False,
        'original_32_evaluated':False,'absolute_speed_validated':False,'uploaded':False,'pushed':False,'deployed':False}
    (RUNS/'negative_confirmation_report_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    snapshot=RUNS/'negative_confirmation_report_source_v1.py'
    if snapshot.exists():assert snapshot.read_bytes()==Path(__file__).read_bytes()
    else:snapshot.write_bytes(Path(__file__).read_bytes())
    print(json.dumps({key:{k:v for k,v in value.items() if k not in ('datasets','routed_presence_groups')}
        for key,value in outputs.items()},indent=2))


if __name__=='__main__':main()
