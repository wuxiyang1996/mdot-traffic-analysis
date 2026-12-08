"""Export the prior public pilot's 16 class cases for DEVELOPMENT, not Astra testing."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    source = ROOT / 'traffic_analysis/qwen_pilot/cases.json'
    target = ROOT / 'traffic_analysis/agentic_data'
    target.mkdir(exist_ok=True)
    with (ROOT / 'traffic_analysis/vehicle_review/review_all_155.csv').open(encoding='utf-8-sig') as f:
        event_metadata = {(r['clip_id'], r['original_event_id']): r for r in csv.DictReader(f)}
    cases, labels = [], {}
    for r in json.loads(source.read_text()):
        if r['task'] != 'vehicle_class':
            continue
        # The inference manifest gets only source evidence and target coordinates.
        c = {k: r[k] for k in ('case_id', 'clip_id', 'event_id', 'video', 'video_sha256',
                               'target_time_s', 'images', 'image_sha256', 'frame_times_s')}
        m = event_metadata[r['clip_id'], r['event_id']]
        c.update(target_xy=[float(m['original_gate_x_px']), 300], lane=m['original_lane'],
                 image_coordinate_size=[640, 480])
        cases.append(c)
        labels[c['case_id']] = {'reference_label': r['reference_label']}
    manifest = {'dataset_id': 'public_development_16', 'benchmark_kind': 'development',
                'asset_root': str(ROOT), 'source_manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'scope': 'Known public pilot cases used for engineering validation; not the original Astra 32.',
                'cases': cases}
    (target / 'development_inputs.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (target / 'development_labels.json').write_text(json.dumps(labels, indent=2)+'\n')
    print('Prepared', len(cases), 'development cases with labels in a separate file')


if __name__ == '__main__':
    main()
