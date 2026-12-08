"""Evaluate identical four-frame inputs with Qwen chat, JEV decisions, or Gemma."""
import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from qwen_client import VLMClient

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'traffic_analysis/qwen_pilot'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['qwen', 'jev', 'gemma'], required=True)
    parser.add_argument('--access-file')
    parser.add_argument('--base-url')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.backend == 'gemma' and not args.access_file:
        parser.error('--access-file is required for Gemma')
    client = VLMClient(base_url=args.base_url, access_file=args.access_file, qwen=args.backend != 'gemma')
    manifest = PILOT / 'cases.json'
    cases = json.loads(manifest.read_text())[:args.limit]
    output = args.output or PILOT / f'{args.backend}_results.jsonl'
    if output.exists():
        parser.error(f'{output} exists; choose a new --output to preserve prior evidence')
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with output.open('x') as stream:
        for case in cases:
            started = time.perf_counter()
            record = {k: case[k] for k in ['case_id', 'task', 'reference_label']}
            record.update(backend=args.backend, model='jev-decision' if args.backend == 'jev' else client.model,
                          timestamp_utc=datetime.now(timezone.utc).isoformat())
            try:
                images = [ROOT / p for p in case['images']]
                for path, expected in zip(images, case['image_sha256']):
                    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                        raise ValueError(f'Changed input image: {path}')
                labels = list(case['options'])
                if args.backend == 'jev':
                    response = client.decide(case['prompt'], images,
                                             [f'{k}: {v}' for k, v in case['options'].items()])
                    probs = response['probabilities']
                    if len(probs) != len(labels) or abs(sum(probs) - 1) > 1e-3 or any(not 0 <= p <= 1 for p in probs):
                        raise ValueError('Invalid decision probabilities')
                    prediction = labels[response['choice_index']]
                    record['probabilities'] = dict(zip(labels, probs))
                else:
                    schema = {'type': 'object', 'properties': {'label': {'type': 'string', 'enum': labels}},
                              'required': ['label'], 'additionalProperties': False}
                    response = client.chat(case['prompt'] + '\nReturn only JSON: {"label": "one option key"}.',
                                           images, max_tokens=96, schema=schema)
                    choice = response['choices'][0]
                    if choice['finish_reason'] != 'stop':
                        raise ValueError(f'Incomplete completion: {choice["finish_reason"]}')
                    prediction = json.loads(choice['message']['content'])['label']
                    if prediction not in labels:
                        raise ValueError(f'Unexpected label {prediction}')
                record.update(prediction=prediction, correct=prediction == case['reference_label'], response=response)
            except Exception as error:
                record.update(error=f'{type(error).__name__}: {error}', correct=False)
            record['latency_s'] = round(time.perf_counter() - started, 4)
            results.append(record)
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            print(f'{args.backend} {case["case_id"]}: {record.get("prediction", record.get("error"))}', flush=True)
    summary = {'backend': args.backend, 'model': 'jev-decision' if args.backend == 'jev' else client.model,
               'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
               'scope': 'New balanced public-review development pilot; not the original private 32 cases; no held-out accuracy claim.',
               'tasks': {}}
    for task in sorted({r['task'] for r in results}):
        group = [r for r in results if r['task'] == task]
        errors = sum('error' in r for r in group)
        summary['tasks'][task] = {'total': len(group), 'errors': errors,
            'reference_agreement': sum(r['correct'] for r in group) / len(group),
            'correct': sum(r['correct'] for r in group),
            'median_latency_s': statistics.median(r['latency_s'] for r in group),
            'confusion': dict(Counter(f'{r["reference_label"]} -> {r.get("prediction", "ERROR")}' for r in group))}
    output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if any('error' in r for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
