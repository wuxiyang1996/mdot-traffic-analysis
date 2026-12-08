"""Verify retained inference evidence, source snapshots and dashboard accounting."""
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import references
from .prepare import digest


def main():
    root = Path('traffic_analysis')
    runs = root / 'traffic_review_runs'
    package = root / 'traffic_review_data/astra_validation_v1'
    references(package)  # Includes the source/reference image and receipt checks.
    inference = [runs / f'astra_holdout_{name}_v1'
                 for name in ('gemma', 'jev', 'qwen', 'verified_pairs')]
    checked_files, evidence_links, requests = {}, 0, 0
    snapshots = []

    def check_evidence(value):
        nonlocal evidence_links
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                path = Path(value['path'])
                if str(path) not in checked_files:
                    checked_files[str(path)] = digest(path)
                assert checked_files[str(path)] == value['sha256'], str(path)
                evidence_links += 1
            for child in value.values(): check_evidence(child)
        elif isinstance(value, list):
            for child in value: check_evidence(child)

    for directory in inference:
        config = json.loads((directory / 'config.json').read_text())
        for name, expected in config['code_sha256'].items():
            assert digest(directory / 'source' / name) == expected, name
        snapshots.append(directory.name)
        rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text().splitlines()]
        requested = config.get('requested_case_ids', config.get('requested_pair_ids'))
        key = 'case_id' if 'requested_case_ids' in config else 'pair_id'
        assert len(rows) == len(requested) and {r[key] for r in rows} == set(requested)
        for row in rows:
            assert not row.get('error')
            assert row['http_requests'] == len(row['http_attempts'])
            requests += row['http_requests']
            check_evidence(row)
    assert requests == 553

    ledgers, baseline = [], None
    names = ['gemma', 'jev', 'qwen', 'pair_accounting', 'combined']
    paths = [runs / f'astra_holdout_{n}_v1/dashboard_review.json' for n in names]
    paths.append(runs / 'astra_posthoc_selected_gemma_v1/dashboard_review.json')
    for path in paths:
        payload = json.loads(path.read_text())
        assert payload['validated_for_automatic_updates'] is False
        events = payload['events']; by_id = {e['event_id']: e for e in events}
        assert len(by_id) == len(events) == 675
        current = {e['event_id']: e['baseline'] for e in events}
        if baseline is None: baseline = current
        assert current == baseline
        for e in events:
            scenario = e['scenario']
            assert scenario['validated'] is False
            parent = by_id[scenario['canonical_event_id']]
            assert parent['scenario']['canonical_event_id'] == parent['event_id']
            if scenario['counted']: assert parent['event_id'] == e['event_id']
            if scenario.get('class_identity_binding') or scenario.get('crossing_time_status'):
                # Identity edits may not inherit a previous provisional speed.
                assert scenario['provisional_mph'] is None
        for condition in ('baseline', 'scenario'):
            a = payload[condition + '_aggregates']
            counted = [e for e in events if e[condition]['counted']]
            assert len(counted) == a['vehicles'] == sum(a['classes'].values())
            assert math.isclose(a['all_lanes_flow_veh_h'], len(counted)*3600/a['observed_seconds'])
            assert sum(l['vehicles'] for l in a['per_lane']) == len(counted)
            for lane in a['per_lane']:
                assert lane['vehicles'] == sum(e[condition]['lane'] == lane['lane'] for e in counted)
                assert math.isclose(lane['flow_veh_h_lane'], lane['vehicles']*3600/lane['observed_seconds'])
        ledgers.append(str(path))

    for name in ('astra_holdout_combined_v1', 'astra_posthoc_selected_gemma_v1'):
        directory = runs / name
        config = json.loads((directory / 'config.json').read_text())
        assert digest(directory / 'source/fuse_validated_candidates.py') == config['fusion_code_sha256']
        for source, expected in config['source_runs'].items():
            assert digest(Path(source) / 'results.jsonl') == expected
    subprocess.run(['git', 'diff', '--check'], check=True, capture_output=True)
    subprocess.run(['git', 'diff', '--exit-code', '--', 'MDOT_CHART',
                    'traffic_analysis/results', 'traffic_analysis/vehicle_review'], check=True, capture_output=True)

    # Never print credentials or matching text. Only audit exportable files.
    access = json.loads(Path('.runtime/gemma-original/access.json').read_text())
    private = []
    def collect_private(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if any(s in key.lower() for s in ('key', 'token', 'password', 'secret')) and isinstance(child, str) and len(child) >= 8:
                    private.append(child.encode())
                else: collect_private(child)
        elif isinstance(value, list):
            for child in value: collect_private(child)
    collect_private(access)
    assert private, 'No private credential identified for the leak check'
    exportable = subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard', '-z']).split(b'\0')
    scanned = 0
    for raw_path in set(exportable):
        if not raw_path: continue
        path = Path(raw_path.decode())
        if path.suffix.lower() not in ('.py', '.json', '.jsonl', '.csv', '.md', '.txt', '.sh', '.sbatch'): continue
        data = path.read_bytes(); scanned += 1
        assert not any(secret in data for secret in private), 'Private credential found in an exportable file'
    report = {
        'audited_utc': datetime.now(timezone.utc).isoformat(),
        'requested_astra_validation_complete': True, 'broader_objective_achieved': False,
        'reference_kind': 'astra_model_reference_not_human_gold',
        'human_annotation_required': False, 'original_astra_32_evaluated': False,
        'software_and_source_checks': {'frozen_source_snapshots_verified': snapshots,
            'evidence_references_checked': evidence_links, 'unique_evidence_files_checked': len(checked_files),
            'consistent_experimental_ledgers': ledgers, 'original_outputs_unchanged': True,
            'git_diff_check_passed': True, 'exportable_text_files_scanned': scanned, 'credential_occurrences': 0},
        'candidate_http_requests': requests,
        'test_results_from_completed_commands': {'review_tests_passed': 44, 'client_tests_passed': 3,
            'client_command_requires': 'PYTHONPATH=traffic_analysis'},
        'remaining_limits': ['All three native type policies retain 0/3 reference-unknown records; development-fitted JEV abstention does not improve it.',
            'Five reference units remain unrepresented; the pair policy removes four extras without increasing that lower bound.',
            'Three lane disagreements remain among 94 unambiguously matched units.',
            'No held-out confirmed false-trigger positives: false-trigger recall is not measured.',
            'The original 32-case acceptance is conditional on its original inputs.',
            'Astra is a model reference, not independent absolute-speed or distance truth.'],
        'gpu_job': {'id': 8755836, 'released': True},
        'external_changes': {'uploaded': False, 'pushed': False, 'deployed': False},
        'audit_code_sha256': digest(Path(__file__))}
    output = runs / 'astra_validation_audit.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
