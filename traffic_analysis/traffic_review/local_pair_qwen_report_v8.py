"""Bind reporting checks to local pair provenance instead of an older route experiment."""
import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

from . import local_pair_qwen_v8 as shared
from .prepare import digest
from .trajectory_pair_holdout_setup import read, save


def audit_local_export(path, source_data):
    payload, config = read(path), read(path.parent / 'config.json')
    assert config['source_manifest_sha256'] == digest(source_data / 'source_events.json')
    if 'source_pair_run' in config:
        assert config['pair_results_sha256'] == digest(Path(config['source_pair_run']) / 'results.jsonl')
    else:
        for run, sha in config['source_runs'].items():
            assert digest(Path(run) / 'results.jsonl') == sha
        assert config['local_plan_sha256'] == digest(shared.DATA / 'plan.json')
        assert config['assembly_code_sha256'] == digest(Path(shared.__file__))
    assert payload['validated_for_automatic_updates'] is False
    original = read(source_data / 'baseline_events.json')
    by_id = {e['event_id']: e for e in payload['events']}
    assert len(by_id) == len(payload['events']) == len(original) and set(by_id) == set(original)
    for event in payload['events']:
        base, state, prior = event['baseline'], event['scenario'], original[event['event_id']]
        assert base['counted'] and base['vehicle_class'] == prior['vehicle_class'] and base['lane'] == prior['lane']
        parent = by_id[state['canonical_event_id']]
        assert not state['validated'] and parent['scenario']['canonical_event_id'] == parent['event_id']
        if state['counted']:
            assert parent['event_id'] == event['event_id']
        if state.get('class_identity_binding') or state.get('crossing_time_status'):
            assert state['provisional_mph'] is None
    for condition in ('baseline', 'scenario'):
        aggregate = payload[condition + '_aggregates']
        counted = [e for e in payload['events'] if e[condition]['counted']]
        assert len(counted) == aggregate['vehicles'] == sum(aggregate['classes'].values())
        assert len(counted) == sum(lane['vehicles'] for lane in aggregate['per_lane'])
        assert math.isclose(aggregate['all_lanes_flow_veh_h'], len(counted) * 3600 / aggregate['observed_seconds'])
        for lane in aggregate['per_lane']:
            assert lane['vehicles'] == sum(e[condition]['lane'] == lane['lane'] for e in counted)
            assert math.isclose(lane['flow_veh_h_lane'], lane['vehicles'] * 3600 / lane['observed_seconds'])
    return payload


def prepare():
    shared.verify()
    assert not shared.PAIR_RUN.exists(), 'Bind the reporting correction before pair inference'
    save(shared.DATA / 'reporting_compatibility.json', dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=digest(shared.DATA / 'plan.json'), wrapper_sha256=digest(Path(__file__)),
        original_module_sha256=digest(Path(shared.__file__)),
        reason='The reused route-specific audit requires route_rule_sha256, which a local base-pair graph does not have. Check actual local pair/assembly provenance and the same ledger/flow/speed invariants.',
        inference_code_changed=False, selection_changed=False, raw_answers_available=False,
        original_frozen_plan_preserved=True))
    (shared.DATA / 'reporting_source.py').write_bytes(Path(__file__).read_bytes())


def main():
    receipt = read(shared.DATA / 'reporting_compatibility.json')
    assert digest(Path(__file__)) == digest(shared.DATA / 'reporting_source.py') == receipt['wrapper_sha256']
    assert digest(Path(shared.__file__)) == receipt['original_module_sha256']
    assert digest(shared.DATA / 'plan.json') == receipt['plan_sha256']
    shared.audit_pair_export = audit_local_export
    shared.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'report'))
    args = parser.parse_args()
    {'prepare': prepare, 'report': main}[args.action]()
