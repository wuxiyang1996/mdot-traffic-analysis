"""Run one frozen policy with labels inaccessible to the inference code."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..qwen_client import VLMClient
from .agent import ACTION, FINAL, POLICY, ReviewAgent, policy_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['baseline', 'fixed_frames', 'video_tools'], required=True)
    parser.add_argument('--backend', choices=['qwen', 'gemma'], default='qwen')
    parser.add_argument('--access-file')
    parser.add_argument('--asset-root', type=Path)
    parser.add_argument('--max-tools', type=int, default=3)
    parser.add_argument('--no-audit', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.max_tools <= 6:
        parser.error('max-tools must be between 0 and 6')
    if args.backend == 'gemma' and not args.access_file:
        parser.error('Gemma needs --access-file')
    manifest = json.loads(args.manifest.read_text())
    # Only a whitelist is copied into the solver, even if an input file has extra fields.
    allowed = ('case_id', 'images', 'image_sha256', 'frame_times_s', 'video', 'video_sha256',
               'target_time_s', 'target_xy', 'lane', 'image_coordinate_size')
    cases = [{k: c[k] for k in allowed if k in c} for c in manifest['cases'][:args.limit]]
    ids = [c['case_id'] for c in cases]
    if len(set(ids)) != len(ids) or any(not x or '/' in x or '\\' in x or x in ('.', '..') for x in ids):
        parser.error('Case IDs must be unique safe filenames')
    client = VLMClient(access_file=args.access_file, qwen=args.backend == 'qwen', timeout=300)
    config = {'dataset_id': manifest['dataset_id'], 'benchmark_kind': manifest['benchmark_kind'],
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'policy_sha256': policy_hash(), 'mode': args.mode, 'model': client.model,
              'max_tools': args.max_tools, 'audit': not args.no_audit,
              'requested_case_ids': ids,
              'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in Path(__file__).parent.glob('*.py')}}
    args.output.mkdir(parents=True, exist_ok=True)
    config_file, results_file = args.output/'config.json', args.output/'results.jsonl'
    if config_file.exists():
        if not args.resume or json.loads(config_file.read_text()) != config:
            parser.error('Existing run differs or --resume was not specified; choose a new output directory')
    else:
        config_file.write_text(json.dumps(config, indent=2)+'\n')
    (args.output/'protocol.json').write_text(json.dumps(
        {'policy_sha256':policy_hash(), 'policy':POLICY, 'action_schema':ACTION, 'finish_schema':FINAL},
        indent=2)+'\n')
    done = set()
    if results_file.exists():
        done = {json.loads(line)['case_id'] for line in results_file.read_text().splitlines()}
    agent = ReviewAgent(client, args.max_tools, verify=not args.no_audit)
    with results_file.open('a') as stream:
        for case in cases:
            if case['case_id'] in done:
                continue
            try:
                result = agent.run(case, args.asset_root or manifest['asset_root'],
                                   args.output/'evidence'/case['case_id'],
                                   mode='fixed_frames' if args.mode == 'baseline' else args.mode,
                                   baseline=args.mode == 'baseline')
            except Exception as error:
                result = {'case_id': case['case_id'], 'prediction': 'unknown',
                          'error': f'{type(error).__name__}: {error}', 'calls': agent.calls}
            result['completed_utc'] = datetime.now(timezone.utc).isoformat()
            stream.write(json.dumps(result)+'\n')
            stream.flush()
            print(json.dumps({k: result.get(k) for k in ('case_id', 'prediction', 'raw_prediction',
                                                        'gate_reason', 'tool_calls', 'model_calls', 'error')}), flush=True)
            if 'error' in result:
                raise SystemExit(1)


if __name__ == '__main__':
    main()
