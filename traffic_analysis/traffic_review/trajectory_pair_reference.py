"""Separate Astra enumeration and whole-event association for the new source."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .trajectory_pair_holdout_setup import PACKAGE, CAPTURE, CLIP, read, save, verify_policy
from .prepare import digest


def primary():
    from . import presence_reference_merge as shared
    verify_policy()
    shared.PACKAGE = PACKAGE
    shared.CLIP = CLIP
    shared.primary()


def prepare_associations():
    from .astra_associations import prepare
    from . import event_trajectory_audit as shared
    verify_policy()
    prepare(PACKAGE)
    shared.DATA = PACKAGE / 'event_associations'
    shared.SOURCE = CAPTURE / 'review'
    shared.PRIMARY = PACKAGE / CLIP
    shared.prepare()
    # Rebind retrospective template metadata before any reviewer receives these
    # new inputs. The source-only evidence and association schema are unchanged.
    originals = {}
    for path in [shared.DATA / 'inputs.json'] + [shared.DATA / f'part_{i}/inputs.json' for i in (1, 2, 3)]:
        originals[str(path)] = digest(path)
        value = read(path)
        value.update(scope='prospective_all_source_event_association',
            selection='Every source event in the prespecified new acquisition; no filtering by candidate decisions.',
            reason='Predeclared separation of whole-event identity and exact-point occupancy.',
            independent_new_acquisition=True, selection_policy_sha256=digest(PACKAGE / 'frozen_policy.json'),
            source_binding_code_sha256=digest(Path(__file__)))
        path.write_text(json.dumps(value, indent=2) + '\n')
    save(shared.DATA / 'prospective_binding.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'wrapper_sha256': digest(Path(__file__)),
        'shared_evidence_code_sha256': digest(Path(shared.__file__)),
        'template_manifest_hashes_before_scope_binding': originals,
        'final_manifest_sha256': digest(shared.DATA / 'inputs.json'),
        'note': 'Only acquisition-scope metadata was rebound before annotation; no images or judgments changed.',
        'reference_judgments_existed_before_binding': False, 'candidate_answers_supplied': False})


def merge_associations():
    from .astra_identity_evaluate import references
    verify_policy()
    folder = PACKAGE / 'event_associations'
    manifest = read(folder / 'inputs.json')
    primary = {v['reference_id']: v for v in read(PACKAGE / CLIP / 'astra_reference.json')['vehicles']}
    annotations, provenance = [], []
    for i in (1, 2, 3):
        inputs = folder / f'part_{i}/inputs.json'
        path = inputs.with_name('astra_event_associations.json')
        annotation = read(path)
        assert annotation['inputs_sha256'] == digest(inputs)
        assert all(annotation[k] is False for k in (
            'candidate_model_outputs_seen', 'old_association_answers_seen_for_this_window', 'historical_labels_seen'))
        expected = {r['event_id']: r for r in read(inputs)['items']}
        assert len(annotation['items']) == len(expected) and {r['event_id'] for r in annotation['items']} == set(expected)
        for row in annotation['items']:
            unit = row['unit_reference_id']
            assert (row['association_status'] == 'matched_reference') == (unit is not None)
            assert unit is None or unit in primary
            for key in ('association_status', 'event_evidence_kind', 'point_occupancy', 'track_continuity'):
                assert row[key] in manifest['schema'][key]
            source = expected[row['event_id']]
            cited = {str(Path((p.get('path') or p.get('sheet') or p.get('video')) if isinstance(p, dict) else p).resolve()) for p in row['evidence']}
            assert {str(Path(source[k]).resolve()) for k in ('initial_contact_sheet', 'trajectory_sheet')} <= cited
            assert all(Path(p).is_file() for p in cited)
            for item in row['evidence']:
                if isinstance(item, dict) and 'sha256' in item:
                    assert digest(Path(item.get('path') or item.get('sheet') or item.get('video'))) == item['sha256']
            annotations.append(dict(row, target_feature=row['event_evidence_kind'],
                                    vehicle_class=primary[unit]['vehicle_class'] if unit else 'uncertain'))
        provenance.append({'path': str(path), 'sha256': digest(path), 'inputs_sha256': digest(inputs),
                           'reviewer_context': annotation['reviewer_context'], 'items': len(annotation['items'])})
    assert len(annotations) == len(manifest['items'])
    save(PACKAGE / CLIP / 'astra_associations.json', {
        'clip_id': CLIP, 'reviewer_model': 'gpt-6.2-astra', 'reference_kind': 'astra_event_trajectory_association',
        'candidate_model_outputs_seen': False, 'historical_labels_seen': False, 'detector_proposals_seen': True,
        'association_scope': 'whole_source_event_trajectory_with_separate_exact_point_occupancy',
        'items': annotations, 'provenance': provenance})
    references(PACKAGE)
    print(json.dumps({'source_events_associated': len(annotations)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('primary', 'prepare_associations', 'merge_associations'))
    args = parser.parse_args()
    globals()[args.stage]()
