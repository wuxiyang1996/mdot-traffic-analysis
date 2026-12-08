"""Split a paired CSV into hashed, label-free inputs and offline scoring labels.

Column names and image locations are explicit: this importer does not guess which
spreadsheet column is the reference, nor split an unknown montage layout.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .agent import LABELS
from .tools import safe_path


def build(rows, root, case_column, images_column, image_pattern, reference_column,
          astra_column, metadata, label_map, benchmark_kind, csv_sha256):
    inputs, labels = [], {}
    for row in rows:
        case_id = row[case_column].strip()
        if not case_id or case_id in labels or '/' in case_id or '\\' in case_id or case_id in ('.', '..'):
            raise ValueError('Case IDs must be unique safe filenames')
        reference = label_map.get(row[reference_column].strip(), row[reference_column].strip())
        astra = label_map.get(row[astra_column].strip(), row[astra_column].strip())
        if reference not in LABELS or astra not in LABELS:
            raise ValueError('Map every reference and Astra value explicitly to passenger_car/truck/unknown')
        raw = row[images_column].strip() if images_column else image_pattern.format(case_id=case_id)
        images = json.loads(raw) if raw.startswith('[') else [raw]
        if not isinstance(images, list) or not 1 <= len(images) <= 4 or not all(isinstance(x, str) for x in images):
            raise ValueError('Each row needs one original montage or up to four original frames')
        paths = [safe_path(root, x) for x in images]
        case = {'case_id': case_id,
                'images': [str(p.relative_to(root)) for p in paths],
                'image_sha256': [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]}
        facts = metadata.get(case_id, {})
        for key in ('frame_times_s', 'target_time_s', 'target_xy', 'lane', 'image_coordinate_size'):
            if key in facts:
                case[key] = facts[key]
        if 'frame_times_s' in case and len(case['frame_times_s']) != len(images):
            raise ValueError('Frame timestamps must align with the supplied image list')
        if 'video' in facts:
            video = safe_path(root, facts['video'])
            case['video'] = str(video.relative_to(root))
            case['video_sha256'] = hashlib.sha256(video.read_bytes()).hexdigest()
        labels[case_id] = {'reference_label': reference, 'astra_prediction': astra}
        inputs.append(case)
    if benchmark_kind == 'original_astra_32':
        counts = Counter(x['reference_label'] for x in labels.values())
        if counts != Counter(passenger_car=12, truck=12, unknown=8):
            raise ValueError('Original benchmark must contain all 32 cases: 12 passenger, 12 truck, 8 unknown')
    return ({'dataset_id': benchmark_kind, 'benchmark_kind': benchmark_kind,
             'asset_root': str(root), 'source_csv_sha256': csv_sha256,
             'scope': 'Historical review labels; Astra participated in creating the reference. '
                      'Importer cannot attest that images are free of label annotations.',
             'cases': inputs}, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-column', default='case_id')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--images-column', help='Column containing a relative image path or JSON list of paths')
    group.add_argument('--image-pattern', help='Relative path template such as inputs/{case_id}.jpg')
    parser.add_argument('--reference-column', required=True)
    parser.add_argument('--astra-column', required=True)
    parser.add_argument('--metadata', type=Path, help='Optional JSON object keyed by case ID with source facts only')
    parser.add_argument('--label-map', type=Path, help='Optional JSON mapping source values to the three canonical labels')
    parser.add_argument('--benchmark-kind', choices=['development','original_astra_32'], default='original_astra_32')
    args = parser.parse_args()
    rows = list(csv.DictReader(args.csv.open(encoding='utf-8-sig', newline='')))
    manifest, labels = build(rows, args.asset_root.resolve(), args.case_column,
                             args.images_column, args.image_pattern, args.reference_column,
                             args.astra_column, json.loads(args.metadata.read_text()) if args.metadata else {},
                             json.loads(args.label_map.read_text()) if args.label_map else {},
                             args.benchmark_kind, hashlib.sha256(args.csv.read_bytes()).hexdigest())
    if (args.output/'inputs.json').exists() or (args.output/'labels.json').exists():
        parser.error('Output already exists; choose a new directory to preserve the benchmark')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'inputs.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (args.output/'labels.json').write_text(json.dumps(labels, indent=2)+'\n')
    print(f"Prepared {len(labels)} cases; labels are used only by the offline evaluator.")


if __name__ == '__main__':
    main()
