"""Source-selected regression controls for categories omitted by the old benchmark."""
import json
from pathlib import Path

from .evidence import EventEvidence, SourceStore
from .prepare import digest
from .prepare_short import new_prompt
from .prepare_workload import initial_frames
from .type_taxonomy import EXTENDED_OPTIONS


def main():
    root = Path('traffic_analysis'); data = root / 'traffic_review_data'
    output = data / 'extended_types_v1/special_controls'
    if (output / 'inputs.json').exists(): raise ValueError('Preserve frozen controls')
    store = SourceStore(data); baseline = json.loads((data / 'baseline_events.json').read_text())
    selected = [identity for identity, value in baseline.items() if value['vehicle_class'] in ('bus', 'motorcycle')]
    cases = []
    for identity in selected:
        evidence = EventEvidence(store, identity, output / 'images' / identity.replace(':', '_'),
                                 {'images': [], 'image_sha256': [], 'frame_times_s': []})
        frames = initial_frames(evidence)
        case = {'case_id': 'vehicle_class_' + identity.replace(':', '_'), 'event_id': identity,
            'task': 'vehicle_class', 'images': [str(Path(f['path']).resolve().relative_to(store.root)) for f in frames],
            'image_sha256': [f['sha256'] for f in frames], 'frame_times_s': [f['clip_time_s'] for f in frames],
            'frame_sources': [{k: f[k] for k in ('clip_id', 'session_time_s', 'source_id', 'pts', 'time_base', 'video_sha256')} for f in frames]}
        prefix = new_prompt(store.events[identity], case).split('\nDetermine whether this target trigger', 1)[0]
        case.update(options=EXTENDED_OPTIONS, short_prompt=prefix + '\nClassify the target vehicle body.\n' +
                    '\n'.join(f'{k}: {v}' for k, v in EXTENDED_OPTIONS.items()))
        cases.append(case)
    manifest = {'dataset_id': 'source_selected_special_type_controls_v1', 'benchmark_kind': 'source_selected_regression',
        'source_data': str(data), 'source_manifest_sha256': digest(data / 'source_events.json'),
        'reference_labels_used': False, 'cases': cases,
        'selection_rule': 'All original automatic bus/motorcycle records; selected without reference labels. Automatic types are not reference truth.',
        'preparation_code_sha256': digest(Path(__file__))}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'inputs.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'review_packet.json').write_text(json.dumps({'reference_kind': 'astra_type_control_not_human_gold',
        'source_input_sha256': digest(output / 'inputs.json'),
        'instructions': 'Inspect each target independently. Do not inspect candidate outputs or historical labels. Use car, truck, bus, motorcycle or uncertain; preserve uncertainty and cite source frames. Do not infer reference type from the file name or selection.',
        'cases': cases}, indent=2) + '\n')
    print(json.dumps({'control_records': len(cases), 'output': str(output)}))


if __name__ == '__main__': main()
