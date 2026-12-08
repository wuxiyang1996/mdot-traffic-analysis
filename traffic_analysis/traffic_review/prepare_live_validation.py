"""Freeze source-only inputs and the development-selected policy for a new session."""
import json
from datetime import datetime, timezone
from pathlib import Path

from .astra_reference import prepare as prepare_reference
from .evidence import SourceStore
from .prepare import digest
from .prepare_workload import prepare as prepare_workload


def main():
    base=Path('traffic_analysis/traffic_review_data');capture=base/'live_holdout_v3';data=capture/'review'
    output=base/'astra_live_v3'
    if output.exists():raise ValueError('Preserve the frozen live validation')
    receipt=json.loads((capture/'capture.json').read_text());pose=json.loads((capture/'pose_receipt.json').read_text())
    assert receipt['status']=='captured_unviewed' and pose['pose']['pose_status']=='ok'
    store=SourceStore(data);workload=data/'workload'
    prepare_workload(data,workload)
    initial=json.loads((workload/'inputs.json').read_text());pair_manifest=json.loads((workload/'pairs/inputs.json').read_text())
    cases=[c for c in initial['cases'] if c['task']=='vehicle_class']
    initial.update(dataset_id='new_session_type_context_validation_v3',benchmark_kind='heldout_astra_model_reference',cases=cases)
    pair_manifest.update(dataset_id=initial['dataset_id'],benchmark_kind=initial['benchmark_kind'])
    output.mkdir();(output/'pairs').mkdir()
    (output/'candidate_inputs.json').write_text(json.dumps(initial,indent=2)+'\n')
    (output/'pairs/inputs.json').write_text(json.dumps(pair_manifest,indent=2)+'\n')
    selection={'asset_root':str(store.root),'source_data':str(data),'source_manifest_sha256':digest(data/'source_events.json'),
               'clips':list(store.clips.values()),'capture_receipt_sha256':digest(capture/'capture.json'),
               'same_camera_as_development':True,'separate_acquisition_session':True,
               'camera_capture_wall_clock_verified':False,'human_labels_required':False}
    (output/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    directory=Path(__file__).parent
    names=('disagreement_review.py','candidate_run.py','shape_review.py','track_shape_review.py','short_review.py',
           'protocol.py','timeline.py','evidence.py','prepare.py','transport.py','verify_pairs.py','pair_review.py',
           'pair_accounting.py','fuse_validated_candidates.py','geometry.py','routing.py','export.py')
    queue=json.loads((data/'review_queue.json').read_text());runtime={n:digest(directory/n) for n in names}
    policy={'frozen_utc':datetime.now(timezone.utc).isoformat(),'type_policy_id':'type_shape_disagreement_context_v1',
            'selected_type_backend':'gemma','candidate_input_sha256':digest(output/'candidate_inputs.json'),
            'pair_input_sha256':digest(output/'pairs/inputs.json'),'source_manifest_sha256':digest(data/'source_events.json'),
            'capture_receipt_sha256':digest(capture/'capture.json'),'source_video_sha256':receipt['video_metadata']['sha256'],
            'type_cases':len(cases),'already_definite_queued':queue['definite_events_queued'],
            'pair_candidates':len(pair_manifest['pairs']),'runtime_code_sha256':runtime,
            'client_code_sha256':digest(directory.parent/'qwen_client.py'),
            'type_policy':'One short type call and one body-shape call on identical initial frames. If mapped types disagree, retrieve target-bound track context (or nearby frames when unavailable) and use its identity-checked shape decision. Otherwise retain the short type.',
            'same_frame_baseline':'Retain each initial short type answer for paired evaluation. Do not rerun it after seeing references.',
            'pair_policy':'Existing Gemma conditional same-unit verification and contradiction rejection; no changes.',
            'recovery_policy':'No additional motion peaks or false-trigger deletion from rejected experiments.',
            'reference_protocol':'Astra full-video enumeration blind to source anchors and candidate answers, then separate source-anchor association.',
            'reference_windows':[{'id':'part_1','start_s':0.,'end_s':60.},{'id':'part_2','start_s':60.,'end_s':120.},
                                 {'id':'part_3','start_s':120.,'end_s':store.clips['live_v3']['duration_s']}],
            'model_reference_only':True,'original_32_evaluated':False,'absolute_speed_validated':False,
            'development_selection':'13/16 on historical development and 55/63 on reused first Astra data; selected before any visual inspection or reference on this acquisition.',
            'limits':['New acquisition from the same camera, not a new camera.','Host receipt time does not independently prove camera capture wall time.']}
    (output/'frozen_policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    (output/'source').mkdir()
    for name in names+('prepare_live_validation.py','astra_reference.py'):(output/'source'/name).write_bytes((directory/name).read_bytes())
    (output/'source/qwen_client.py').write_bytes((directory.parent/'qwen_client.py').read_bytes())
    manifest=prepare_reference(output/'selection.json',output)
    # The generic packet generator defaults to a same-session archive. Record
    # the separate acquisition explicitly without claiming an unverified wall clock.
    manifest.update(dataset_id='astra_new_session_v3',session_independent=True,
                    acquisition_independent=True,camera_capture_wall_clock_verified=False)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    packet=json.loads((output/'live_v3/packet.json').read_text())
    for window in policy['reference_windows']:
        sheets=[s for s in packet['contact_sheets'] if any(window['start_s']-1<=f['clip_time_s']<=window['end_s']+1 for f in s['frames'])]
        sub=dict(packet,window=window,contact_sheets=sheets,
                 window_rule='Count only fronts whose crossing time is in [start_s,end_s); adjacent panels are context only.',
                 primary_packet_sha256=digest(output/'live_v3/packet.json'))
        folder=output/'live_v3'/window['id'];folder.mkdir()
        (folder/'packet.json').write_text(json.dumps(sub,indent=2)+'\n')
    print(json.dumps({'source_events':len(store.events),'type_cases':len(cases),'pairs':len(pair_manifest['pairs']),
                      'policy_sha256':digest(output/'frozen_policy.json'),'reference_windows':policy['reference_windows']},indent=2))


if __name__=='__main__':main()
