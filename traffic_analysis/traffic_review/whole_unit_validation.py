"""Prepare the prospective whole-unit policy test without changing frozen inference."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .prepare import digest, read_csv


BASE = Path('traffic_analysis/traffic_review_data')
PACKAGE = BASE/'whole_unit_holdout_v4'
CAPTURE = BASE/'live_holdout_v4'
CLIP = 'live_v4'


def read(path):return json.loads(path.read_text())
def save(path, value):
    if path.exists():raise ValueError('Preserve frozen artifact: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def index():
    from .. import measure
    sys.path.insert(0, str(Path('traffic_analysis').resolve()))
    from check_pose import background, check_backgrounds
    receipt=read(CAPTURE/'capture.json');plan=read(PACKAGE/'pre_acquisition_plan.json')
    assert receipt['status']=='captured_unviewed'
    assert receipt['started_utc']>plan['created_utc']
    assert digest(CAPTURE/'window.mp4')==receipt['video_metadata']['sha256']
    for previous in BASE.glob('live_holdout_v*/capture.json'):
        if previous.parent==CAPTURE:continue
        prior=read(previous)
        assert prior.get('video_metadata',{}).get('sha256')!=receipt['video_metadata']['sha256']
        assert not ({s['sha256'] for s in prior['segments']} & {s['sha256'] for s in receipt['segments']})
    ref=next(c for c in read_csv(Path('MDOT_CHART/video_index.csv')) if c['clip_id']=='001')
    video=Path('MDOT_CHART')/ref['relative_file']
    pose=check_backgrounds(background(video),background(CAPTURE/'window.mp4'))
    save(CAPTURE/'pose_receipt.json',{'source_video_sha256':digest(CAPTURE/'window.mp4'),
         'reference_video_sha256':digest(video),'pose':pose,
         'pose_code_sha256':digest(Path('traffic_analysis/check_pose.py')),
         'manual_vehicle_inspection':False,'reference_labels_created':False,
         'candidate_policy_frozen':True,'prior_segment_overlap':False})
    if pose['pose_status']!='ok':raise ValueError('Source pose does not support the frozen geometry')
    row=dict(clip_id=CLIP,role='pilot',camera_id=measure.CAMERA,relative_file='window.mp4',
             received_et=receipt['started_utc'],**receipt['video_metadata'])
    measure.write_rows(CAPTURE/'video_index.csv',[row],list(row))
    (CAPTURE/'baseline').mkdir(exist_ok=True)
    pose_row=dict(clip_id=CLIP,**pose)
    measure.write_rows(CAPTURE/'baseline/pose_checks.csv',[pose_row],list(pose_row))
    print(json.dumps({'pose':pose,'source_seconds':receipt['video_metadata']['duration_s']}))


def freeze():
    from .astra_reference import prepare as prepare_reference
    from .evidence import SourceStore
    from .prepare_workload import prepare
    data=CAPTURE/'review';store=SourceStore(data);old=BASE/'whole_unit_policy_v1/frozen_policy.json'
    selected=read(old);plan=read(PACKAGE/'pre_acquisition_plan.json');receipt=read(CAPTURE/'capture.json')
    assert digest(old)==plan['policy_sha256']
    code=Path(__file__).parent
    for name,sha in selected['runtime_code_sha256'].items():assert digest(code/name)==sha,name
    assert digest(code.parent/'qwen_client.py')==selected['client_code_sha256']
    prepare(data,data/'workload')
    inputs=read(data/'workload/inputs.json');pairs=read(data/'workload/pairs/inputs.json')
    inputs.update(dataset_id='prospective_whole_unit_v4',benchmark_kind='heldout_astra_model_reference',
                  cases=[c for c in inputs['cases'] if c['task']=='vehicle_class'])
    pairs.update(dataset_id=inputs['dataset_id'],benchmark_kind=inputs['benchmark_kind'])
    save(PACKAGE/'candidate_inputs.json',inputs);save(PACKAGE/'pairs/inputs.json',pairs)
    selection={'asset_root':str(store.root),'source_data':str(data),
        'source_manifest_sha256':digest(data/'source_events.json'),'clips':list(store.clips.values()),
        'capture_receipt_sha256':digest(CAPTURE/'capture.json'),'same_camera_as_development':True,
        'separate_acquisition_session':True,'camera_capture_wall_clock_verified':False,'human_labels_required':False}
    save(PACKAGE/'selection.json',selection)
    windows=[{'id':f'part_{i+1}','start_s':60.*i,'end_s':min(60.*(i+1),store.clips[CLIP]['duration_s'])} for i in range(3)]
    queue=read(data/'review_queue.json')
    policy=dict(selected,frozen_utc=datetime.now(timezone.utc).isoformat(),selected_type_backend='gemma',
        selection_policy_sha256=digest(old),pre_acquisition_plan_sha256=digest(PACKAGE/'pre_acquisition_plan.json'),
        candidate_input_sha256=digest(PACKAGE/'candidate_inputs.json'),pair_input_sha256=digest(PACKAGE/'pairs/inputs.json'),
        source_manifest_sha256=digest(data/'source_events.json'),capture_receipt_sha256=digest(CAPTURE/'capture.json'),
        source_video_sha256=receipt['video_metadata']['sha256'],reference_windows=windows,
        type_cases=len(inputs['cases']),already_definite_queued=queue['definite_events_queued'],
        pair_candidates=len(pairs['pairs']),test_scope='prospective_new_acquisition_same_camera',
        ordinary_type_baseline='Use the same recorded Gemma type and pair calls; no re-inference.',
        runner_metadata_note='Frozen component runner and assembler retain development labels. Prospective scope is bound by this pre-inference manifest, not those hard-coded labels.',
        preparation_code_sha256={n:digest(code/n) for n in ('whole_unit_validation.py','prepare_workload.py','astra_reference.py')})
    save(PACKAGE/'frozen_policy.json',policy)
    for name in set(policy['runtime_code_sha256'])|set(policy['preparation_code_sha256']):
        target=PACKAGE/'source'/name;target.parent.mkdir(exist_ok=True);target.write_bytes((code/name).read_bytes())
    (PACKAGE/'source/qwen_client.py').write_bytes((code.parent/'qwen_client.py').read_bytes())
    manifest=prepare_reference(PACKAGE/'selection.json',PACKAGE)
    manifest.update(dataset_id='astra_prospective_whole_unit_v4',session_independent=True,
                    acquisition_independent=True,camera_capture_wall_clock_verified=False)
    (PACKAGE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    packet=read(PACKAGE/CLIP/'packet.json')
    for window in windows:
        sheets=[s for s in packet['contact_sheets'] if any(window['start_s']-1<=f['clip_time_s']<=window['end_s']+1 for f in s['frames'])]
        save(PACKAGE/CLIP/window['id']/'packet.json',dict(packet,window=window,contact_sheets=sheets,
             window_rule='Count fronts whose crossing is in [start_s,end_s); adjacent panels are context only.',
             primary_packet_sha256=digest(PACKAGE/CLIP/'packet.json')))
    print(json.dumps({'events':len(store.events),'type_cases':len(inputs['cases']),
                      'already_definite':policy['already_definite_queued'],'pairs':len(pairs['pairs'])}))


def associations():
    from .astra_associations import prepare
    prepare(PACKAGE)
    packet=read(PACKAGE/CLIP/'associations/inputs.json')
    for window in read(PACKAGE/'frozen_policy.json')['reference_windows']:
        items=[i for i in packet['items'] if window['start_s']<=i['target_clip_time_s']<window['end_s']]
        save(PACKAGE/CLIP/window['id']/'association_inputs.json',dict(packet,items=items,window=window))
    print(json.dumps({'anchors':len(packet['items'])}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['index','freeze','associations']);a=p.parse_args()
    {'index':index,'freeze':freeze,'associations':associations}[a.stage]()
