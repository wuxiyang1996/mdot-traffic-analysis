"""Post-hoc abstention analysis; fit on old development data, then score once."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .prepare import digest


LABELS = ('passenger_car', 'truck', 'unknown')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def predict(row, threshold):
    label = row['prediction']
    return 'unknown' if label != 'unknown' and row['score'] < threshold else label


def score(rows, threshold):
    groups = {label: {'n': 0, 'correct': 0} for label in LABELS}
    for row in rows:
        group = groups[row['reference']]
        group['n'] += 1
        group['correct'] += predict(row, threshold) == row['reference']
    return {'n': len(rows), 'correct': sum(g['correct'] for g in groups.values()),
            'known_correct': sum(groups[k]['correct'] for k in LABELS[:2]),
            'predicted_unknown': sum(predict(r, threshold) == 'unknown' for r in rows),
            'groups': groups}


def fit(root, output):
    pilot = root / 'qwen_pilot'
    raw = pilot / 'jev_results.jsonl'
    manifest = pilot / 'cases.json'
    cases = {c['case_id']: c for c in json.loads(manifest.read_text())}
    rows = [{'case_id': r['case_id'], 'reference': r['reference_label'],
             'prediction': r['prediction'], 'score': r['probabilities'][r['prediction']],
             'clip_id': cases[r['case_id']]['clip_id']}
            for r in read_rows(raw) if r['task'] == 'vehicle_class']
    assert len(rows) == 16 and len({r['case_id'] for r in rows}) == 16
    assert sum(r['reference'] != 'unknown' for r in rows) == 12
    thresholds = [0.] + sorted({math.nextafter(r['score'], math.inf) for r in rows})
    candidates = [{'threshold': t, **score(rows, t)} for t in thresholds]
    # Fixed objective: maximize total agreement subject to retaining at least
    # 11/12 known labels. Ties prefer known agreement, then less abstention.
    selected = max((c for c in candidates if c['known_correct'] >= 11),
                   key=lambda c: (c['correct'], c['known_correct'], -c['threshold']))
    result = {'analysis_kind': 'posthoc_method_selection_development_only_fit',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'method': 'Replace a definite label by unknown if its native winning-option score is below the threshold. Preserve native unknown.',
              'selection_rule': 'Maximize development agreement with at least 11/12 correct known labels; ties prefer known-label agreement, then the lower threshold.',
              'heldout_aggregate_results_already_seen': True,
              'heldout_per_case_confidences_used_for_fit': False,
              'calibration_clips': sorted({r['clip_id'] for r in rows}),
              'calibration_rows': rows, 'candidates': candidates, 'selected': selected,
              'source_sha256': {str(raw): digest(raw), str(manifest): digest(manifest)},
              'code_sha256': digest(Path(__file__)),
              'limits': ['Development labels are historical model-assisted references.',
                         'Native decision scores are not calibrated traffic-domain probabilities.',
                         'The analysis was proposed after seeing the main comparison; it is not part of the original frozen policy.']}
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'fit.json').open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    (output / 'source.py').write_bytes(Path(__file__).read_bytes())
    return selected


def evaluate(root, output):
    fit_path = output / 'fit.json'
    frozen = json.loads(fit_path.read_text())
    assert digest(Path(__file__)) == frozen['code_sha256']
    for path, expected in frozen['source_sha256'].items():
        assert digest(Path(path)) == expected
    run = root / 'traffic_review_runs/astra_holdout_jev_v1'
    raw = run / 'results.jsonl'
    reference_path = run / 'astra_task_evaluation.json'
    references = {r['case_id']: r for r in json.loads(reference_path.read_text())['details']
                  if r['task'] == 'vehicle_class'}
    native = [r for r in read_rows(raw) if r['task'] == 'vehicle_class']
    assert len(native) == 64 and {r['case_id'] for r in native} == set(references)
    assert not set(frozen['calibration_clips']) & {r['event_id'].split(':')[1] for r in native}
    rows, unscored = [], []
    for r in native:
        ref = references[r['case_id']]
        if not ref['eligible']:
            unscored.append(r['case_id']); continue
        response = r['calls'][0]['response']
        value = response['probabilities'][response['choice_index']]
        assert math.isfinite(value) and 0 <= value <= 1
        rows.append({'case_id': r['case_id'], 'prediction': r['prediction'],
                     'reference': ref['reference'], 'score': value})
    threshold = frozen['selected']['threshold']
    result = {'analysis_kind': frozen['analysis_kind'], 'threshold': threshold,
              'fit_sha256': digest(fit_path), 'results_sha256': digest(raw),
              'reference_sha256': digest(reference_path),
              'baseline': score(rows, 0.), 'abstention': score(rows, threshold),
              'unscored_case_ids': unscored, 'additional_http_requests': 0,
              'changed_cases': [dict(r, abstention_prediction=predict(r, threshold))
                                for r in rows if predict(r, threshold) != r['prediction']],
              'limits': frozen['limits']}
    with (output / 'evaluation.json').open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    return {k: result[k] for k in ('threshold', 'baseline', 'abstention')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'evaluate'))
    parser.add_argument('--root', type=Path, default=Path('traffic_analysis'))
    parser.add_argument('--output', type=Path, default=Path('traffic_analysis/traffic_review_runs/jev_abstention_v1'))
    args = parser.parse_args()
    print(json.dumps((fit if args.phase == 'fit' else evaluate)(args.root, args.output), indent=2))
