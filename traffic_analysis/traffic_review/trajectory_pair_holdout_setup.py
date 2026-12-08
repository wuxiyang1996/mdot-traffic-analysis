"""Bind frozen source preparation to the prospective whole-event pair test."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from . import anchor_holdout_setup as shared
from .prepare import digest

BASE = Path('traffic_analysis/traffic_review_data')
POLICY = BASE / 'trajectory_pair_policy_v1/frozen_policy.json'
PACKAGE = BASE / 'trajectory_pair_holdout_v8'
CAPTURE = BASE / 'live_holdout_v8'
CLIP = 'live_v8'
read = shared.read
save = shared.save


def verify_policy():
    policy = read(POLICY)
    code = Path(__file__).parent
    for name, sha in policy['runtime_code_sha256'].items():
        assert digest(code / name) == digest(POLICY.parent / 'source' / name) == sha, name
    assert digest(code.parent / 'qwen_client.py') == policy['client_code_sha256']
    assert digest(Path(policy['selection_report'])) == policy['selection_report_sha256']
    assert digest(Path(policy['upstream_identity_policy'])) == policy['upstream_identity_policy_sha256']
    return policy


def index():
    verify_policy()
    shared.POLICY = POLICY
    shared.PACKAGE = PACKAGE
    shared.CAPTURE = CAPTURE
    shared.CLIP = CLIP
    shared.verify_policy = verify_policy
    shared.index()
    save(PACKAGE / 'source_index_adapter_receipt.json', {
        'adapter_code_sha256': digest(Path(__file__)),
        'shared_source_index_code_sha256': digest(Path(shared.__file__)),
        'selection_policy_sha256': digest(POLICY),
        'method': 'Path/clip/policy bindings only; unchanged capture, non-overlap and camera-pose checks.',
        'candidate_inference_performed': False, 'reference_labels_loaded': False})


def freeze():
    from .astra_reference import prepare as reference_prepare
    from .evidence import SourceStore
    from .prepare_workload import prepare
    selected = verify_policy()
    plan = read(PACKAGE / 'pre_acquisition_plan.json')
    capture = read(CAPTURE / 'capture.json')
    assert digest(POLICY) == plan['selection_policy_sha256']
    assert capture['started_utc'] > plan['created_utc'] and capture['status'] == 'captured_unviewed'
    data = CAPTURE / 'review'
    store = SourceStore(data)
    prepare(data, data / 'workload')
    inputs = read(data / 'workload/inputs.json')
    pairs = read(data / 'workload/pairs/inputs.json')
    inputs.update(dataset_id='prospective_whole_event_pair_v8', benchmark_kind='heldout_astra_model_reference',
                  cases=[c for c in inputs['cases'] if c['task'] == 'vehicle_class'])
    pairs.update(dataset_id=inputs['dataset_id'], benchmark_kind=inputs['benchmark_kind'])
    save(PACKAGE / 'candidate_inputs.json', inputs)
    save(PACKAGE / 'pairs/inputs.json', pairs)
    save(PACKAGE / 'selection.json', {'asset_root': str(store.root), 'source_data': str(data),
         'clips': list(store.clips.values()), 'source_manifest_sha256': digest(data / 'source_events.json'),
         'capture_receipt_sha256': digest(CAPTURE / 'capture.json'), 'same_camera_as_development': True,
         'separate_acquisition_session': True, 'camera_capture_wall_clock_verified': False,
         'human_labels_required': False})
    code = Path(__file__).parent
    names = set(selected['runtime_code_sha256']) | {'trajectory_pair_holdout_setup.py', 'astra_reference.py'}
    queue = read(data / 'review_queue.json')
    duration = store.clips[CLIP]['duration_s']
    windows = [{'id': f'part_{i+1}', 'start_s': i * 120.,
                'end_s': (i + 1) * 120. if i < 2 else duration} for i in range(3)]
    policy = dict(selected, inputs_frozen_utc=datetime.now(timezone.utc).isoformat(),
        test_scope='prospective_new_acquisition_same_camera', selection_policy_sha256=digest(POLICY),
        pre_acquisition_plan_sha256=digest(PACKAGE / 'pre_acquisition_plan.json'), selected_type_backend='gemma',
        candidate_input_sha256=digest(PACKAGE / 'candidate_inputs.json'), pair_input_sha256=digest(PACKAGE / 'pairs/inputs.json'),
        source_manifest_sha256=digest(data / 'source_events.json'), source_video_sha256=capture['video_metadata']['sha256'],
        capture_receipt_sha256=digest(CAPTURE / 'capture.json'), runtime_code_sha256={n: digest(code / n) for n in names},
        reference_windows=windows, type_cases=len(inputs['cases']), already_definite_queued=queue['definite_events_queued'],
        pair_candidates=len(pairs['pairs']), conditions=plan['conditions'], reference_protocol=plan['reference'],
        no_tuning_on_this_acquisition=True,
        wrapper_note='New source paths/cases only; unchanged source sampling, type and pair decisions and graph thresholds.')
    save(PACKAGE / 'frozen_policy.json', policy)
    for name in names:
        target = PACKAGE / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((code / name).read_bytes())
    (PACKAGE / 'source/qwen_client.py').write_bytes((code.parent / 'qwen_client.py').read_bytes())
    manifest = reference_prepare(PACKAGE / 'selection.json', PACKAGE)
    manifest.update(dataset_id='astra_prospective_whole_event_pair_v8', session_independent=True,
                    acquisition_independent=True, camera_capture_wall_clock_verified=False)
    (PACKAGE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    packet = read(PACKAGE / CLIP / 'packet.json')
    for window in windows:
        sheets = [s for s in packet['contact_sheets'] if any(
            window['start_s'] - 1 <= f['clip_time_s'] <= window['end_s'] + 1 for f in s['frames'])]
        save(PACKAGE / CLIP / window['id'] / 'packet.json', dict(packet, window=window, contact_sheets=sheets,
            window_rule='Count fronts in [start_s,end_s); neighboring panels are context only.',
            primary_packet_sha256=digest(PACKAGE / CLIP / 'packet.json')))
    print(json.dumps({'events': len(store.events), 'type_cases': len(inputs['cases']),
                      'pairs': len(pairs['pairs']), 'already_definite': policy['already_definite_queued']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('index', 'freeze'))
    args = parser.parse_args()
    {'index': index, 'freeze': freeze}[args.stage]()
