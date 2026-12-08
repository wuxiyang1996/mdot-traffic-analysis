"""Prespecify and prepare a new acquisition for the frozen local policy."""
import argparse
import json
from pathlib import Path

from . import anchor_holdout_setup as shared
from .evidence import SourceStore
from .local_review_pipeline import verify, utc
from .prepare import digest
from .prepare_workload import prepare
from .trajectory_pair_route import read,save


def preplan(policy,package,capture,clip):
    verify(policy)
    assert not package.exists() and not capture.exists()
    assert clip and '/' not in clip and '\\' not in clip
    save(package/'pre_acquisition_plan.json',dict(created_utc=utc(),status='prespecified_before_capture',
        selection_policy=str(policy),selection_policy_sha256=digest(policy),capture_output=str(capture),clip_id=clip,
        seconds=360,selection='Next contiguous 360 seconds from camera 403028; no vehicle-based replacement or extension.',
        conditions=['automatic_source','JEV_types_Qwen_verified_pairs','plus_JEV_synchronized_guard','plus_Qwen_unit_front_crossings'],
        reference='Astra source-only enumeration of disjoint 120-second windows, frozen before association of ALL source events using whole-event trajectories. Record ambiguous identities, exact-point occupancy and endpoint cases separately. Candidate answers withheld from reviewers. Disclose any reused reviewer context.',
        acceptance=dict(count='Strictly fewer missed-plus-extra errors than automatic source without increasing misses. No false accepted merge groups. Also report all intermediate stages.',
            type='Compare routed type suggestions and baseline on the same reference-matched source events. Separate known and unknown classes and already-definite high-risk events. Report errors and abstention, not just overall agreement. Original 32-case acceptance remains separate.',
            lane_time='Compare matched-unit lanes and time brackets before and after overrides; require no lane regression and reduced median time error among resolved reviewed units. Abstentions remain in the coverage denominator. Do not use source timestamps to score scenario overrides.',
            false_triggers='Whole-event identity only; no point-only false deletion. If no true false events are present, false-event coverage is inconclusive.',
            speed='Provisional only; independent absolute speed truth is absent.',
            independence='Frozen runtime before capture, no overlapping transport segments, no changes after new references. Same camera and separate acquisition, not cross-camera validation.'),
        capture_code_sha256=digest(Path(__file__).with_name('capture_long_holdout.py')),
        human_review_required=False,original_32_evaluated=False,uploaded=False,pushed=False,deployed=False))


def index(package):
    plan=read(package/'pre_acquisition_plan.json');policy=Path(plan['selection_policy'])
    shared.POLICY=policy;shared.PACKAGE=package;shared.CAPTURE=Path(plan['capture_output']);shared.CLIP=plan['clip_id']
    shared.verify_policy=lambda:verify(policy)
    shared.index()
    save(package/'source_index_adapter_receipt.json',dict(adapter_code_sha256=digest(Path(__file__)),
        shared_source_index_code_sha256=digest(Path(shared.__file__)),selection_policy_sha256=digest(policy),
        method='Path bindings only; unchanged source non-overlap and camera-pose checks.',reference_labels_loaded=False))


def freeze_inputs(package):
    from .astra_reference import prepare as reference_prepare
    plan=read(package/'pre_acquisition_plan.json');policy=Path(plan['selection_policy']);selected=verify(policy)
    capture=Path(plan['capture_output']);receipt=read(capture/'capture.json')
    assert selected['frozen_utc']<=plan['created_utc']<receipt['started_utc']
    assert digest(policy)==plan['selection_policy_sha256'] and receipt['status']=='captured_unviewed'
    source=capture/'review';store=SourceStore(source);clip=plan['clip_id']
    assert list(store.clips)==[clip]
    prepare(source,source/'workload')
    inputs=read(source/'workload/inputs.json');pairs=read(source/'workload/pairs/inputs.json')
    inputs.update(dataset_id='prospective_local_policy_'+clip,benchmark_kind='heldout_astra_model_reference',
        cases=[c for c in inputs['cases'] if c['task']=='vehicle_class'])
    pairs.update(dataset_id=inputs['dataset_id'],benchmark_kind=inputs['benchmark_kind'])
    save(package/'candidate_inputs.json',inputs);save(package/'pairs/inputs.json',pairs)
    save(package/'selection.json',dict(asset_root=str(store.root),source_data=str(source),clips=list(store.clips.values()),
        source_manifest_sha256=digest(source/'source_events.json'),capture_receipt_sha256=digest(capture/'capture.json'),
        same_camera_as_development=True,separate_acquisition_session=True,camera_capture_wall_clock_verified=False,human_labels_required=False))
    duration=store.clips[clip]['duration_s']
    windows=[dict(id=f'part_{i+1}',start_s=i*120.,end_s=(i+1)*120. if i<2 else duration) for i in range(3)]
    save(package/'frozen_inputs.json',dict(frozen_utc=utc(),selection_policy_sha256=digest(policy),
        pre_acquisition_plan_sha256=digest(package/'pre_acquisition_plan.json'),
        candidate_input_sha256=digest(package/'candidate_inputs.json'),pair_input_sha256=digest(package/'pairs/inputs.json'),
        source_manifest_sha256=digest(source/'source_events.json'),source_video_sha256=receipt['video_metadata']['sha256'],
        track_bank_sha256=store.track_bank_sha256,source_events=len(store.events),type_cases=len(inputs['cases']),
        pair_candidates=len(pairs['pairs']),reference_windows=windows,reference_labels_loaded=False,
        already_definite_queued=read(source/'review_queue.json')['definite_events_queued'],
        no_tuning_on_this_acquisition=True,original_32_evaluated=False))
    manifest=reference_prepare(package/'selection.json',package)
    manifest.update(dataset_id='astra_prospective_local_policy_'+clip,session_independent=True,acquisition_independent=True)
    (package/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    packet=read(package/clip/'packet.json')
    for window in windows:
        sheets=[s for s in packet['contact_sheets'] if any(window['start_s']-1<=f['clip_time_s']<=window['end_s']+1 for f in s['frames'])]
        save(package/clip/window['id']/'packet.json',dict(packet,window=window,contact_sheets=sheets,
            window_rule='Count physical fronts in [start_s,end_s); neighboring panels are context only.',
            primary_packet_sha256=digest(package/clip/'packet.json')))
    print(json.dumps(read(package/'frozen_inputs.json'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    c=s.add_parser('preplan');c.add_argument('--policy',type=Path,required=True);c.add_argument('--package',type=Path,required=True);c.add_argument('--capture',type=Path,required=True);c.add_argument('--clip',required=True)
    for action in ('index','freeze-inputs'):
        c=s.add_parser(action);c.add_argument('--package',type=Path,required=True)
    a=p.parse_args()
    if a.action=='preplan':preplan(a.policy,a.package,a.capture,a.clip)
    elif a.action=='index':index(a.package)
    else:freeze_inputs(a.package)
