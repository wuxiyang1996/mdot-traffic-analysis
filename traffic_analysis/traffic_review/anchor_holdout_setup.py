"""Source-only preparation for the prespecified six-minute acquisition."""
import argparse
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

from .anchor_tool import POLICY,verify_policy
from .prepare import digest,read_csv

BASE=Path('traffic_analysis/traffic_review_data')
PACKAGE=BASE/'anchor_holdout_v6'
CAPTURE=BASE/'live_holdout_v6'
CLIP='live_v6'


def read(p):return json.loads(p.read_text())
def save(p,value):
    if p.exists():raise ValueError('Preserve existing artifact: '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2)+'\n')


def index():
    from .. import measure
    sys.path.insert(0,str(Path('traffic_analysis').resolve()))
    from check_pose import background,check_backgrounds
    verify_policy();capture=read(CAPTURE/'capture.json');plan=read(PACKAGE/'pre_acquisition_plan.json')
    assert capture['status']=='captured_unviewed' and capture['started_utc']>plan['created_utc']
    assert digest(POLICY)==plan['selection_policy_sha256']
    assert capture['code_sha256']==plan['capture_code_sha256']
    assert digest(CAPTURE/'window.mp4')==capture['video_metadata']['sha256']
    for prior in BASE.glob('live_holdout_v*/capture.json'):
        if prior.parent==CAPTURE:continue
        old=read(prior)
        assert old.get('video_metadata',{}).get('sha256')!=capture['video_metadata']['sha256']
        assert not ({s['sha256'] for s in old['segments']}&{s['sha256'] for s in capture['segments']})
    ref=next(c for c in read_csv(Path('MDOT_CHART/video_index.csv')) if c['clip_id']=='001')
    ref=Path('MDOT_CHART')/ref['relative_file'];pose=check_backgrounds(background(ref),background(CAPTURE/'window.mp4'))
    save(CAPTURE/'pose_receipt.json',{'source_video_sha256':digest(CAPTURE/'window.mp4'),
        'reference_video_sha256':digest(ref),'pose':pose,'pose_code_sha256':digest(Path('traffic_analysis/check_pose.py')),
        'manual_vehicle_inspection':False,'candidate_policy_frozen':True,'prior_segment_overlap':False})
    if pose['pose_status']!='ok':raise ValueError('Camera pose does not fit frozen geometry')
    row=dict(clip_id=CLIP,role='pilot',camera_id=measure.CAMERA,relative_file='window.mp4',received_et=capture['started_utc'],**capture['video_metadata'])
    measure.write_rows(CAPTURE/'video_index.csv',[row],list(row))
    (CAPTURE/'baseline').mkdir(exist_ok=True);r=dict(clip_id=CLIP,**pose)
    measure.write_rows(CAPTURE/'baseline/pose_checks.csv',[r],list(r))
    print(json.dumps({'pose':pose,'source_seconds':capture['video_metadata']['duration_s']}))


def freeze():
    from .astra_reference import prepare as reference_prepare
    from .evidence import SourceStore
    from .prepare_workload import prepare
    from .identity_guard import verify_policy as identity_policy
    selected=verify_policy();upstream=identity_policy();plan=read(PACKAGE/'pre_acquisition_plan.json');capture=read(CAPTURE/'capture.json')
    assert digest(POLICY)==plan['selection_policy_sha256']
    data=CAPTURE/'review';store=SourceStore(data);prepare(data,data/'workload')
    inputs=read(data/'workload/inputs.json');pairs=read(data/'workload/pairs/inputs.json')
    inputs.update(dataset_id='prospective_anchor_contradiction_v6',benchmark_kind='heldout_astra_model_reference',
                  cases=[c for c in inputs['cases'] if c['task']=='vehicle_class'])
    pairs.update(dataset_id=inputs['dataset_id'],benchmark_kind=inputs['benchmark_kind'])
    save(PACKAGE/'candidate_inputs.json',inputs);save(PACKAGE/'pairs/inputs.json',pairs)
    save(PACKAGE/'selection.json',{'asset_root':str(store.root),'source_data':str(data),'clips':list(store.clips.values()),
        'source_manifest_sha256':digest(data/'source_events.json'),'capture_receipt_sha256':digest(CAPTURE/'capture.json'),
        'same_camera_as_development':True,'separate_acquisition_session':True,'camera_capture_wall_clock_verified':False,'human_labels_required':False})
    code=Path(__file__).parent
    names=set(upstream['guard_code_sha256'])|set(selected['runtime_code_sha256'])|{
        'anchor_tool.py','anchor_holdout_setup.py','identity_guard.py','verify_pairs.py','prepare_workload.py',
        'astra_reference.py','routing.py','geometry.py','protocol.py','prepare_live_source.py'}
    queue=read(data/'review_queue.json');duration=store.clips[CLIP]['duration_s']
    windows=[{'id':f'part_{i+1}','start_s':i*120.,'end_s':(i+1)*120. if i<2 else duration} for i in range(3)]
    policy=dict(selected,frozen_utc=datetime.now(timezone.utc).isoformat(),test_scope='prospective_new_acquisition_same_camera',
        selection_policy_sha256=digest(POLICY),pre_acquisition_plan_sha256=digest(PACKAGE/'pre_acquisition_plan.json'),
        selected_type_backend='gemma',candidate_input_sha256=digest(PACKAGE/'candidate_inputs.json'),
        pair_input_sha256=digest(PACKAGE/'pairs/inputs.json'),source_manifest_sha256=digest(data/'source_events.json'),
        source_video_sha256=capture['video_metadata']['sha256'],capture_receipt_sha256=digest(CAPTURE/'capture.json'),
        runtime_code_sha256={n:digest(code/n) for n in names},client_code_sha256=upstream['client_code_sha256'],reference_windows=windows,
        type_cases=len(inputs['cases']),already_definite_queued=queue['definite_events_queued'],pair_candidates=len(pairs['pairs']),
        conditions=plan['conditions'],reference_protocol=plan['reference'],no_tuning_on_this_acquisition=True,
        wrapper_note='Source-only wrappers with frozen decision functions, unchanged dependencies and matched prior replay compatibility checks.')
    save(PACKAGE/'frozen_policy.json',policy)
    for name in names:
        dest=PACKAGE/'source'/name;dest.parent.mkdir(exist_ok=True);dest.write_bytes((code/name).read_bytes())
    (PACKAGE/'source/qwen_client.py').write_bytes((code.parent/'qwen_client.py').read_bytes())
    manifest=reference_prepare(PACKAGE/'selection.json',PACKAGE)
    manifest.update(dataset_id='astra_prospective_anchor_contradiction_v6',session_independent=True,acquisition_independent=True,camera_capture_wall_clock_verified=False)
    (PACKAGE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');packet=read(PACKAGE/CLIP/'packet.json')
    for window in windows:
        sheets=[s for s in packet['contact_sheets'] if any(window['start_s']-1<=f['clip_time_s']<=window['end_s']+1 for f in s['frames'])]
        save(PACKAGE/CLIP/window['id']/'packet.json',dict(packet,window=window,contact_sheets=sheets,
            window_rule='Count fronts in [start_s,end_s); neighboring panels are context only.',primary_packet_sha256=digest(PACKAGE/CLIP/'packet.json')))
    print(json.dumps({'events':len(store.events),'type_cases':len(inputs['cases']),'pairs':len(pairs['pairs']),'already_definite':policy['already_definite_queued']}))


def associations():
    from .astra_associations import prepare
    prepare(PACKAGE);packet=read(PACKAGE/CLIP/'associations/inputs.json')
    for window in read(PACKAGE/'frozen_policy.json')['reference_windows']:
        items=[i for i in packet['items'] if window['start_s']<=i['target_clip_time_s']<window['end_s']]
        save(PACKAGE/CLIP/window['id']/'association_inputs.json',dict(packet,items=items,window=window))
    print(json.dumps({'anchors':len(packet['items'])}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['index','freeze','associations']);a=p.parse_args()
    {'index':index,'freeze':freeze,'associations':associations}[a.stage]()
