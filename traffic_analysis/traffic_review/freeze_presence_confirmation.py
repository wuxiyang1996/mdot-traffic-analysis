"""Freeze the selected conditional JEV rule before a new six-minute acquisition."""
import ast
import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

from . import anchor_point_review as point
from . import negative_confirmation as confirmation
from . import point_presence_assemble as accounting
from .identity_guard import verify_policy as verify_identity
from .point_presence import verify_selected
from .prepare import digest

ROOT=Path('traffic_analysis/traffic_review_data')
POLICY=ROOT/'presence_confirmation_policy_v1'
PACKAGE=ROOT/'presence_holdout_v7'


def save(path,value):
    if path.exists():raise ValueError('Preserve frozen artifact: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    selected=verify_selected();upstream=verify_identity();code=Path(__file__).parent
    report_path=Path('traffic_analysis/traffic_review_runs/negative_confirmation_report_v1.json')
    report=json.loads(report_path.read_text());candidate=report['conditions']['jev_anchor_only']
    assert candidate['no_physical_or_unresolved_exclusions'] and candidate['all_eight_prior_correct_nonvehicle_proposals_retained']
    assert candidate['all_true_groups_retained'] and candidate['misses_not_increased'] and candidate['invalid_groups_remaining']==0
    assert report['actual_new_http_requests']==54 and not any(r['case_errors'] for r in report['resources'].values())
    functions={}
    for module,names in ((point,('ordered_options','crop_region','render','retrieve','prompt')),
                         (confirmation,('ordered_options','prompt','retrieve')),
                         (accounting,('withhold_nonvehicle_groups','assemble'))):
        for name in names:
            tree=ast.parse(inspect.getsource(getattr(module,name)))
            functions[module.__name__+'.'+name]=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()
    names=set(upstream['guard_code_sha256'])|{
        'anchor_point_review.py','point_presence.py','point_presence_assemble.py','negative_confirmation.py',
        'negative_confirmation_report.py','freeze_presence_confirmation.py','identity_guard.py',
        'verify_pairs.py','prepare_workload.py','routing.py','geometry.py','protocol.py','prepare_live_source.py'}
    names.update(Path(n).name for n in selected['code_sha256'] if n.startswith('traffic_review/'))
    now=datetime.now(timezone.utc).isoformat()
    policy={'policy_id':'jev_conditional_physical_presence_confirmation_v1','frozen_utc':now,
        'status':'development_selected_requires_prospective_validation',
        'selection_report':str(report_path),'selection_report_sha256':digest(report_path),
        'selection_manifest_sha256':digest(confirmation.DATA/'inputs.json'),
        'base_type_backend':'gemma','base_type_policy':upstream['base_type_policy'],
        'base_pair_policy':upstream['base_pair_policy'],
        'upstream_identity_policy':'traffic_analysis/traffic_review_data/identity_guard_policy_v1/frozen_policy.json',
        'upstream_identity_policy_sha256':digest(Path('traffic_analysis/traffic_review_data/identity_guard_policy_v1/frozen_policy.json')),
        'guard_backend':'qwen','guard_condition':'bridge_roi',
        'presence_backend':'jev','presence_condition':'anchor_crop',
        'presence_selection':'Every source event, including already-definite types; initial frozen seven-choice source-point decision.',
        'confirmation_backend':'jev','confirmation_condition':'anchor_only',
        'confirmation_selection':'Every error-free initial nonvehicle proposal, without reference or class-based filtering.',
        'confirmation_options':confirmation.OPTIONS,
        'confirmation_rule':'Propose exclusion only if both initial and confirmation decisions are error-free nonvehicle. Every other confirmation, unresolved or error preserves the source event.',
        'confirmation_maximum_logical_calls_per_routed_event':1,
        'temporal_extension_selected':False,
        'reason_temporal_extension_rejected':'Matched temporal JEV loses one of eight correct nonvehicle proposals; anchor-only JEV preserves all eight and corrects the one physical-part mistake.',
        'source_evidence':'Exact nearest original frame plus a native 160x160 crop with uncovered center pixels; same evidence reused for confirmation.',
        'group_rule':'Withhold an entire original accepted component containing any confirmed nonvehicle proposal; exclude only that record. Never activate a previously rejected group.',
        'point_type_decisions_applied':False,'unknown_class_changes_count':False,
        'speed_rule':'No VLM speed values. Invalidate removed/rebound/merged records and retain only existing eligible provisional speeds.',
        'development_parent_events':175,'development_routed_events':9,'development_reference_nonvehicles':9,
        'development_nonvehicles_identified':8,'development_physical_records_excluded':0,
        'development_unresolved_reference_records_excluded':0,
        'development_known_invalid_groups_remaining':0,
        'selection_scope':'Post-hoc choice among matched old-data experiments; not independent evidence or production acceptance.',
        'core_function_ast_sha256':functions,'runtime_code_sha256':{n:digest(code/n) for n in sorted(names)},
        'client_code_sha256':digest(code.parent/'qwen_client.py'),
        'wrapper_requirement':'New-source adapters may bind paths/cases only; frozen decision functions, options, choices, crop/timing and accounting rules must be unchanged and replay compatibility verified.',
        'validated_for_automatic_updates':False,'original_32_evaluated':False,'absolute_speed_validated':False,
        'uploaded':False,'pushed':False,'deployed':False}
    save(POLICY/'frozen_policy.json',policy)
    for name in names:
        dest=POLICY/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((code/name).read_bytes())
    (POLICY/'source/qwen_client.py').write_bytes((code.parent/'qwen_client.py').read_bytes())
    plan={'created_utc':now,'status':'prespecified_before_capture','selection_policy':str(POLICY/'frozen_policy.json'),
        'selection_policy_sha256':digest(POLICY/'frozen_policy.json'),
        'capture_output':str(ROOT/'live_holdout_v7'),'seconds':360,
        'selection':'Next contiguous 360 seconds from camera 403028; no vehicle-based selection, replacement or extension.',
        'conditions':['automatic_source','gemma_types_and_verified_pairs','plus_qwen_bridge_identity_guard',
            'plus_initial_jev_point_presence','plus_conditional_jev_anchor_only_confirmation'],
        'reference':'Three reused Astra reviewers enumerate disjoint 120-second windows blind to source events/candidate outputs, then associate every source event without candidate answers; disclose prior context.',
        'acceptance':{
            'count':'Fewer matched missed-plus-extra errors than automatic source; no increased misses versus unchanged Gemma+Qwen parent.',
            'source_identity':'No known invalid retained mixed-real or nonvehicle/vehicle groups; report true group retention separately.',
            'false_triggers':'No known physical or unresolved-reference record excluded; report false-trigger recall over every source event. No nonvehicle examples means inconclusive coverage, not a pass.',
            'confirmation_ablation':'Compare initial JEV alone and selected conditional confirmation, including errors and new requests. No tuning after new references.',
            'type_lane_speed':'Score independently; this presence rule cannot establish class, front-time/lane or absolute-speed correctness.',
            'independence':'Verify source-segment hashes do not overlap prior acquisitions; all model/tool decisions frozen before capture.'},
        'capture_code_sha256':digest(code/'capture_long_holdout.py'),'human_review_required':False,
        'original_32_evaluated':False,'uploaded':False,'pushed':False,'deployed':False}
    save(PACKAGE/'pre_acquisition_plan.json',plan)
    print(json.dumps({'policy':str(POLICY/'frozen_policy.json'),'sha256':digest(POLICY/'frozen_policy.json'),
        'capture_output':plan['capture_output'],'seconds':plan['seconds']},indent=2))


if __name__=='__main__':main()
