"""Audit paired point views without promoting development classifications."""
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .anchor_holdout_report import audit_http
from .anchor_point_review import BACKENDS, CONDITIONS, DATA, ordered_options, prompt, read, render, rows
from .astra_identity_evaluate import references
from .prepare import digest
from .type_taxonomy import reference_label, TYPE_TO_LEDGER

RUNS=Path('traffic_analysis/traffic_review_runs')
PACKAGE=Path('traffic_analysis/traffic_review_data/anchor_holdout_v6')


def type_label(row):
    if row.get('error'):return None
    value=row.get('prediction')
    if value in ('vehicle_unknown','unresolved'):return 'unknown'
    return value if value in TYPE_TO_LEDGER else None


def summarize(records):
    physical=[r for r in records if r['reference_presence']=='vehicle']
    nonvehicle=[r for r in records if r['reference_presence']=='nonvehicle']
    exclusions=[r for r in records if r['prediction']=='nonvehicle' and not r['error']]
    return {'records':len(records),'joint_correct':sum(r['joint_correct'] for r in records),
        'physical_vehicle_records':len(physical),
        'physical_presence_correct':sum(r['predicted_presence']=='vehicle' and not r['error'] for r in physical),
        'nonvehicle_reference_records':len(nonvehicle),
        'correct_nonvehicle_predictions':sum(r['reference_presence']=='nonvehicle' for r in exclusions),
        'physical_vehicle_exclusions':[r['event_id'] for r in exclusions if r['reference_presence']=='vehicle'],
        'unresolved_reference_exclusions':[r['event_id'] for r in exclusions if r['reference_presence']=='unresolved'],
        'nonvehicle_prediction_precision':sum(r['reference_presence']=='nonvehicle' for r in exclusions)/len(exclusions) if exclusions else None,
        'nonvehicle_recall':sum(r['prediction']=='nonvehicle' and not r['error'] for r in nonvehicle)/len(nonvehicle) if nonvehicle else None,
        'presence_abstentions':sum(r['predicted_presence']=='unresolved' for r in records),
        'type_correct':sum(r['type_correct'] for r in physical),
        'type_groups':{label:{'n':sum(r['reference_type']==label for r in physical),
            'correct':sum(r['reference_type']==label and r['type_correct'] for r in physical)} for label in sorted({r['reference_type'] for r in physical})}}


def main():
    manifest=read(DATA/'inputs.json');code=Path(__file__).parent
    for name,sha in manifest['code_sha256'].items():assert digest(DATA/'source'/name)==digest(code.parent/name)==sha
    assert digest(Path(manifest['parent_manifest']))==manifest['parent_manifest_sha256']
    decoded=read(DATA/'source_decode_receipt.json')
    assert decoded['manifest_sha256']==digest(DATA/'inputs.json') and decoded['exact_pixels_and_source_ids_match']
    assert {r['case_id'] for r in decoded['items']}=={r['case_id'] for r in manifest['cases']}
    _,_,units,_,associations,provenance,receipts=references(PACKAGE)
    old=read(RUNS/'anchor_holdout_type_scores_v6.json')
    prior_types={r['event_id']:r for r in old['details'] if r['task']=='vehicle_class' and r['eligible']}
    cases={c['case_id']:c for c in manifest['cases']}
    evidence={};details={};resources={};summary={};shared_views={};shared_calls={}
    for backend in BACKENDS:
        for condition in CONDITIONS:
            name=backend+'_'+condition;run=RUNS/f'anchor_point_{name}_v1';cfg=read(run/'config.json')
            assert cfg['manifest_sha256']==digest(DATA/'inputs.json') and set(cfg['requested_case_ids'])==set(cases)
            resources[name]=audit_http(run,manifest,evidence);records=[]
            for row in rows(run/'results.jsonl'):
                case=cases[row['case_id']];options=ordered_options(case['case_id'])
                if row['calls']:
                    call=row['calls'][0];assert call['prompt']==prompt(case,options) and call['options']==options
                    assert call['prompt_sha256']==__import__('hashlib').sha256(call['prompt'].encode()).hexdigest()
                    same_key=case['case_id'];signature=(call['prompt_sha256'],list(call['options']))
                    if same_key in shared_calls:assert shared_calls[same_key]==signature
                    else:shared_calls[same_key]=signature
                if not row.get('error'):assert len(row['evidence'])==(2 if condition=='anchor_crop' else 1)
                source=case['source_frame'];assert digest(Path(source['path']))==source['sha256']
                raw=cv2.imread(source['path'])
                for i,frame in enumerate(row['evidence']):
                    assert frame['source_id']==source['source_id'] and not frame['resize_applied']
                    assert frame['unannotated_source_sha256']==source['sha256']
                    expected=render(raw,case['target_xy'],frame['source_box_pixels'],'SAME FRAME CROP' if i else 'FULL ANCHOR')
                    np.testing.assert_array_equal(cv2.imread(frame['path']),expected)
                    key=(case['case_id'],i)
                    if key in shared_views:assert shared_views[key]==frame['sha256']
                    else:shared_views[key]=frame['sha256']
                a=associations[row['event_id']];unit=a['unit_reference_id']
                presence='vehicle' if unit else 'nonvehicle' if a['association_status']=='no_physical_vehicle' else 'unresolved'
                target=reference_label(units[unit]['vehicle_class'],tuple(TYPE_TO_LEDGER)) if unit else None
                joint=('vehicle_unknown' if target=='unknown' else target) if unit else presence
                prediction=row.get('prediction');predicted_presence='unresolved' if row.get('error') or prediction=='unresolved' else 'nonvehicle' if prediction=='nonvehicle' else 'vehicle'
                record={'case_id':case['case_id'],'event_id':row['event_id'],'reference_unit_id':unit,
                    'reference_presence':presence,'reference_type':target,'reference_joint':joint,
                    'prediction':prediction,'predicted_presence':predicted_presence,'predicted_type':type_label(row),
                    'error':row.get('error'),'joint_correct':not row.get('error') and prediction==joint,
                    'type_correct':bool(unit and not row.get('error') and type_label(row)==target)}
                records.append(record)
            details[name]=records;summary[name]=summarize(records)
            paired=[r for r in records if r['event_id'] in prior_types]
            definite=[r for r in paired if prior_types[r['event_id']]['baseline_class_was_definite']]
            summary[name]['same_original_type_records']={'n':len(paired),
                'retained_gemma_correct':sum(prior_types[r['event_id']]['correct'] for r in paired),
                'point_review_correct':sum(r['type_correct'] for r in paired),
                'improved':[r['event_id'] for r in paired if r['type_correct'] and not prior_types[r['event_id']]['correct']],
                'regressed':[r['event_id'] for r in paired if not r['type_correct'] and prior_types[r['event_id']]['correct']],
                'already_definite_n':len(definite),'already_definite_correct':sum(r['type_correct'] for r in definite),
                'already_definite_source_correct':sum(prior_types[r['event_id']]['baseline_correct'] for r in definite)}
            # Keep exclusions explicit without applying an unvalidated policy.
            summary[name]['proposed_exclusion_ids']=[r['event_id'] for r in records if r['prediction']=='nonvehicle' and not r['error']]
    paired={}
    for backend in BACKENDS:
        a={r['event_id']:r for r in details[backend+'_full_anchor']};b=details[backend+'_anchor_crop']
        paired[backend]={'n':len(b),'joint_improved':[r['event_id'] for r in b if r['joint_correct'] and not a[r['event_id']]['joint_correct']],
            'joint_regressed':[r['event_id'] for r in b if not r['joint_correct'] and a[r['event_id']]['joint_correct']],
            'type_improved':[r['event_id'] for r in b if r['reference_presence']=='vehicle' and r['type_correct'] and not a[r['event_id']]['type_correct']],
            'type_regressed':[r['event_id'] for r in b if r['reference_presence']=='vehicle' and not r['type_correct'] and a[r['event_id']]['type_correct']]}
    previous=RUNS/'anchor_holdout_report_v6.json';integrity=read(RUNS/'anchor_holdout_integrity_v6.json')
    assert digest(previous)==integrity['report_sha256']
    assert digest(Path(read(previous)['dashboard']))==integrity['dashboard_sha256']
    result={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_reuse_of_completed_v6',
        'reference_kind':'astra_model_reference_not_human_gold','independent_validation':False,
        'primary_condition':'anchor_crop','manifest_sha256':digest(DATA/'inputs.json'),
        'reference_provenance':provenance,'association_provenance':receipts,'conditions':summary,
        'paired_view_changes':paired,'details':details,'resources':resources,
        'actual_new_http_requests':sum(r['http_requests'] for r in resources.values()),
        'actual_crop_tool_calls':sum(r['tool_calls'] for r in resources.values()),
        'evidence_files_verified':len(evidence),'same_image_bytes_across_models_verified':True,
        'source_pixel_crops_reconstructed':True,'same_prompt_and_choice_orders_verified':True,
        'original_frames_redecoded':decoded['source_frames_redecoded'],
        'source_decode_receipt_sha256':digest(DATA/'source_decode_receipt.json'),
        'type_mapping':'vehicle_unknown and unresolved map to unknown; nonvehicle and errors get no vehicle-type credit. Joint and presence scores remain separate.',
        'record_scope':'Source-anchor records can repeat the same physical vehicle; type scores are not independent vehicle accuracy.',
        'new_astra_tasks':0,'human_review_required':False,'original_32_evaluated':False,
        'previous_prospective_report_sha256':digest(previous),'previous_dashboard_unchanged':True,
        'runtime_policy_changed':False,'validated_for_automatic_updates':False,
        'uploaded':False,'pushed':False,'deployed':False,'report_code_sha256':digest(Path(__file__))}
    (RUNS/'anchor_point_report_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    for key,value in summary.items():
        print(json.dumps({'condition':key,'joint':value['joint_correct'],'types':value['type_correct'],
            'false_found':value['correct_nonvehicle_predictions'],'real_exclusions':len(value['physical_vehicle_exclusions']),
            'same_40_types':value['same_original_type_records']['point_review_correct']}))


if __name__=='__main__':main()
