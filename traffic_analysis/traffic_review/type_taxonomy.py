"""Keep the original three-label benchmark distinct from operational classes."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .prepare import digest
from .protocol import CLASS_OPTIONS


LEGACY_LABELS = ('passenger_car', 'truck', 'unknown')
TYPE_TO_LEDGER = {'passenger_car': 'car', 'truck': 'truck', 'bus': 'bus',
                  'motorcycle': 'motorcycle', 'unknown': 'uncertain'}
EXTENDED_OPTIONS = dict(CLASS_OPTIONS[:2])
EXTENDED_OPTIONS.update(
    bus='Bus or coach with a body designed to carry many passengers, including school bus or minibus.',
    motorcycle='Motorcycle or motor scooter with a rider, not a carried vehicle.',
    unknown='Insufficient body detail to identify the vehicle type, or van use is ambiguous.')


def reference_label(ledger_class, labels=LEGACY_LABELS):
    if not set(labels) <= set(TYPE_TO_LEDGER):
        raise ValueError('Unsupported type taxonomy')
    reverse = {value: key for key, value in TYPE_TO_LEDGER.items()}
    label = reverse.get(ledger_class)
    return label if label in labels else None


def prepare(source, output):
    if output.exists():
        raise ValueError('Preserve the existing input manifest')
    original = json.loads(source.read_text())
    cases = []
    allowed = ('case_id', 'event_id', 'task', 'images', 'image_sha256', 'frame_times_s', 'frame_sources')
    for row in original['cases']:
        if row['task'] != 'vehicle_class': continue
        marker = '\nClassify the target vehicle body.\n'
        if marker not in row['short_prompt']:
            raise ValueError('Unknown prompt format; do not silently remove target context')
        prefix = row['short_prompt'].split(marker, 1)[0]
        case = {k: row[k] for k in allowed if k in row}
        case.update(options=EXTENDED_OPTIONS,
                    short_prompt=prefix + marker + '\n'.join(f'{k}: {v}' for k, v in EXTENDED_OPTIONS.items()),
                    prompt_origin='same_frames_extended_type_taxonomy')
        cases.append(case)
    if not cases: raise ValueError('No vehicle-class cases')
    result = {k: original[k] for k in ('source_data', 'source_manifest_sha256')}
    result.update(dataset_id=original['dataset_id'] + '_extended_types', benchmark_kind='development_reuse',
                  cases=cases, reference_labels_used=False, parent_manifest=str(source),
                  parent_manifest_sha256=digest(source), prepared_utc=datetime.now(timezone.utc).isoformat(),
                  preparation_code_sha256=digest(Path(__file__)),
                  scope='Same initial evidence on already evaluated samples; no new held-out claim.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); print('Prepared', len(prepare(a.source, a.output)['cases']), 'same-frame type cases')
