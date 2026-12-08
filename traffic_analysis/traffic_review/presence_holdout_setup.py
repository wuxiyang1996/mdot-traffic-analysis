"""Prepare source-only candidate inputs and blind references for presence v7."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .anchor_holdout_setup import read, save
from .presence_holdout_index import POLICY, PACKAGE, CAPTURE, verify_policy
from .prepare import digest

CLIP='live_v7'


def freeze():
    from .astra_reference import prepare as reference_prepare
    from .evidence import SourceStore
    from .prepare_workload import prepare
    selected=verify_policy();plan=read(PACKAGE/'pre_acquisition_plan.json');capture=read(CAPTURE/'capture.json')
    assert digest(POLICY)==plan['selection_policy_sha256']
    assert capture['started_utc']>plan['created_utc'] and capture['status']=='captured_unviewed'
    data=CAPTURE/'review';store=SourceStore(data);prepare(data,data/'workload')
    inputs=read(data/'workload/inputs.json');pairs=read(data/'workload/pairs/inputs.json')
    inputs.update(dataset_id='prospective_presence_confirmation_v7',benchmark_kind='heldout_astra_model_reference',
        cases=[c for c in inputs['cases'] if c['task']=='vehicle_class'])
    pairs.update(dataset_id=inputs['dataset_id'],benchmark_kind=inputs['benchmark_kind'])
    save(PACKAGE/'candidate_inputs.json',inputs);save(PACKAGE/'pairs/inputs.json',pairs)
    save(PACKAGE/'selection.json',{'asset_root':str(store.root),'source_data':str(data),'clips':list(store.clips.values()),
        'source_manifest_sha256':digest(data/'source_events.json'),'capture_receipt_sha256':digest(CAPTURE/'capture.json'),
        'same_camera_as_development':True,'separate_acquisition_session':True,
        'camera_capture_wall_clock_verified':False,'human_labels_required':False})
    code=Path(__file__).parent
    names=set(selected['runtime_code_sha256'])|{'presence_holdout_setup.py','presence_holdout_index.py',
        'presence_holdout_review.py','astra_reference.py','anchor_holdout_setup.py','anchor_conflict.py'}
    queue=read(data/'review_queue.json');duration=store.clips[CLIP]['duration_s']
    windows=[{'id':f'part_{i+1}','start_s':i*120.,'end_s':(i+1)*120. if i<2 else duration} for i in range(3)]
    policy=dict(selected,frozen_utc=datetime.now(timezone.utc).isoformat(),test_scope='prospective_new_acquisition_same_camera',
        selection_policy_sha256=digest(POLICY),pre_acquisition_plan_sha256=digest(PACKAGE/'pre_acquisition_plan.json'),
        selected_type_backend='gemma',candidate_input_sha256=digest(PACKAGE/'candidate_inputs.json'),
        pair_input_sha256=digest(PACKAGE/'pairs/inputs.json'),source_manifest_sha256=digest(data/'source_events.json'),
        source_video_sha256=capture['video_metadata']['sha256'],capture_receipt_sha256=digest(CAPTURE/'capture.json'),
        runtime_code_sha256={n:digest(code/n) for n in names},reference_windows=windows,
        type_cases=len(inputs['cases']),already_definite_queued=queue['definite_events_queued'],pair_candidates=len(pairs['pairs']),
        conditions=plan['conditions'],reference_protocol=plan['reference'],no_tuning_on_this_acquisition=True,
        wrapper_note='Source path/case bindings only; selected decision functions and thresholds unchanged.')
    save(PACKAGE/'frozen_policy.json',policy)
    for name in names:
        dest=PACKAGE/'source'/name;dest.parent.mkdir(exist_ok=True);dest.write_bytes((code/name).read_bytes())
    (PACKAGE/'source/qwen_client.py').write_bytes((code.parent/'qwen_client.py').read_bytes())
    manifest=reference_prepare(PACKAGE/'selection.json',PACKAGE)
    manifest.update(dataset_id='astra_prospective_presence_confirmation_v7',session_independent=True,
        acquisition_independent=True,camera_capture_wall_clock_verified=False)
    (PACKAGE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');packet=read(PACKAGE/CLIP/'packet.json')
    for window in windows:
        sheets=[s for s in packet['contact_sheets'] if any(window['start_s']-1<=f['clip_time_s']<=window['end_s']+1 for f in s['frames'])]
        save(PACKAGE/CLIP/window['id']/'packet.json',dict(packet,window=window,contact_sheets=sheets,
            window_rule='Count fronts in [start_s,end_s); neighboring panels are context only.',
            primary_packet_sha256=digest(PACKAGE/CLIP/'packet.json')))
    print(json.dumps({'events':len(store.events),'type_cases':len(inputs['cases']),
        'pairs':len(pairs['pairs']),'already_definite':policy['already_definite_queued']}))


def associations():
    from .astra_associations import prepare
    prepare(PACKAGE);packet=read(PACKAGE/CLIP/'associations/inputs.json')
    for window in read(PACKAGE/'frozen_policy.json')['reference_windows']:
        items=[i for i in packet['items'] if window['start_s']<=i['target_clip_time_s']<window['end_s']]
        save(PACKAGE/CLIP/window['id']/'association_inputs.json',dict(packet,items=items,window=window))
    print(json.dumps({'anchors':len(packet['items'])}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','associations'));args=p.parse_args()
    {'freeze':freeze,'associations':associations}[args.stage]()
