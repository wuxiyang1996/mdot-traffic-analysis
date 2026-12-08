"""Astra enumeration and whole-event association for the frozen local holdout."""
import argparse
import json
import statistics
from pathlib import Path

from . import astra_identity_evaluate as identity
from .astra_reference_intervals import load_reference
from .local_review_pipeline import verify,utc
from .prepare import digest
from .trajectory_pair_route import read,save


def settings(package):
    plan=read(package/'pre_acquisition_plan.json')
    policy=Path(plan['selection_policy']);verify(policy)
    identity.load_reference=load_reference
    return plan,policy,package/plan['clip_id']


def primary(package):
    plan,policy,folder=settings(package)
    packet=read(folder/'packet.json');vehicles=[];segments=[];sheets=set();provenance=[]
    for window in read(package/'frozen_inputs.json')['reference_windows']:
        path=folder/window['id']/'astra_reference.json';part=read(path);subpacket=read(path.parent/'packet.json')
        assert part['clip_id']==plan['clip_id'] and part['reference_kind']=='model_reference_not_human_gold'
        assert all(part[k] is False for k in ('detector_proposals_seen','candidate_model_outputs_seen','historical_labels_seen'))
        assert set(part['all_clip_sheets_inspected'])=={s['path'] for s in subpacket['contact_sheets']}
        assert digest(path.parent/'astra_reference_initial.json')==part['initial_reference_sha256']
        for row in part['vehicles']:
            assert window['start_s']<=row['crossing_clip_time_s']<window['end_s']
            expected='L'+str(next(i+1 for i,(left,right) in enumerate(packet['lanes']) if left<=row['gate_x_px']<right or i==4 and row['gate_x_px']==right))
            assert row['lane']==expected
        vehicles+=part['vehicles'];segments+=part['unresolved_segments'];sheets.update(part['all_clip_sheets_inspected'])
        provenance.append(dict(window=window,annotation_file=str(path),annotation_sha256=digest(path),
            initial_annotation_sha256=part['initial_reference_sha256'],reviewer_context=part['reviewer_context'],
            refinement_scope=part['refinement_scope'],units=len(part['vehicles'])))
    assert sheets=={s['path'] for s in packet['contact_sheets']}
    assert len({v['reference_id'] for v in vehicles})==len(vehicles)
    save(folder/'astra_reference.json',dict(clip_id=plan['clip_id'],reviewer_model='gpt-6.2-astra',
        reference_kind='model_reference_not_human_gold',detector_proposals_seen=False,
        candidate_model_outputs_seen=False,historical_labels_seen=False,
        reviewer_context='Three reused Astra reviewers; source-only independent windows and timing refinement before any source-event association.',
        all_clip_sheets_inspected=[s['path'] for s in packet['contact_sheets']],
        vehicles=sorted(vehicles,key=lambda v:v['crossing_clip_time_s']),unresolved_segments=segments,window_provenance=provenance))
    _,_,loaded,_,_=load_reference(package)
    widths=[r['bracket_width_s'] for r in loaded]
    save(folder/'reference_merge_receipt.json',dict(merged_utc=utc(),reference_sha256=digest(folder/'astra_reference.json'),
        window_provenance=provenance,unique_units=len(loaded),source_contact_sheets=len(sheets),
        window_intervals_disjoint=True,all_bracket_frames_present_in_cited_images=True,
        median_bracket_width_s=statistics.median(widths) if widths else None,max_bracket_width_s=max(widths,default=None),
        merge_code_sha256=digest(Path(__file__))))
    print(dict(reference_units=len(loaded),unresolved_segments=len(segments)))


def prepare_associations(package):
    from .astra_associations import prepare
    from . import event_trajectory_audit as shared
    plan,policy,folder=settings(package)
    prepare(package)
    shared.DATA=package/'event_associations';shared.SOURCE=Path(plan['capture_output'])/'review';shared.PRIMARY=folder
    shared.prepare()
    originals={}
    for path in [shared.DATA/'inputs.json']+[shared.DATA/f'part_{i}/inputs.json' for i in (1,2,3)]:
        originals[str(path)]=digest(path);value=read(path)
        value.update(scope='prospective_all_source_event_association',
            selection='Every source event in the prespecified new acquisition; no filtering by candidate answers.',
            reason='Predeclared whole-event identity and separate exact-point occupancy.',
            independent_new_acquisition=True,selection_policy_sha256=digest(policy),source_binding_code_sha256=digest(Path(__file__)))
        path.write_text(json.dumps(value,indent=2)+'\n')
    save(shared.DATA/'prospective_binding.json',dict(created_utc=utc(),wrapper_sha256=digest(Path(__file__)),
        shared_evidence_code_sha256=digest(Path(shared.__file__)),template_manifest_hashes_before_scope_binding=originals,
        final_manifest_sha256=digest(shared.DATA/'inputs.json'),candidate_answers_supplied=False,
        reference_judgments_existed_before_binding=False))


def merge_associations(package):
    plan,policy,primary_folder=settings(package)
    folder=package/'event_associations';manifest=read(folder/'inputs.json')
    primary={v['reference_id']:v for v in read(primary_folder/'astra_reference.json')['vehicles']}
    annotations=[];provenance=[]
    for i in (1,2,3):
        inputs=folder/f'part_{i}/inputs.json';path=inputs.with_name('astra_event_associations.json');annotation=read(path)
        assert annotation['inputs_sha256']==digest(inputs)
        assert all(annotation[k] is False for k in ('candidate_model_outputs_seen','old_association_answers_seen_for_this_window','historical_labels_seen'))
        expected={r['event_id']:r for r in read(inputs)['items']}
        assert len(annotation['items'])==len(expected) and {r['event_id'] for r in annotation['items']}==set(expected)
        for row in annotation['items']:
            ref=row['unit_reference_id']
            assert (row['association_status']=='matched_reference')==(ref is not None)
            assert ref is None or ref in primary
            for key in ('association_status','event_evidence_kind','point_occupancy','track_continuity'):
                assert row[key] in manifest['schema'][key]
            source=expected[row['event_id']]
            cited={str(Path((p.get('path') or p.get('sheet') or p.get('video')) if isinstance(p,dict) else p).resolve()) for p in row['evidence']}
            assert {str(Path(source[k]).resolve()) for k in ('initial_contact_sheet','trajectory_sheet')}<=cited
            assert all(Path(p).is_file() for p in cited)
            for item in row['evidence']:
                if isinstance(item,dict) and 'sha256' in item:
                    assert digest(Path(item.get('path') or item.get('sheet') or item.get('video')))==item['sha256']
            annotations.append(dict(row,target_feature=row['event_evidence_kind'],vehicle_class=primary[ref]['vehicle_class'] if ref else 'uncertain'))
        provenance.append(dict(path=str(path),sha256=digest(path),inputs_sha256=digest(inputs),reviewer_context=annotation['reviewer_context'],items=len(annotation['items'])))
    assert len(annotations)==len(manifest['items'])
    save(primary_folder/'astra_associations.json',dict(clip_id=plan['clip_id'],reviewer_model='gpt-6.2-astra',
        reference_kind='astra_event_trajectory_association',candidate_model_outputs_seen=False,historical_labels_seen=False,
        detector_proposals_seen=True,association_scope='whole_source_event_trajectory_with_separate_exact_point_occupancy',
        items=annotations,provenance=provenance))
    identity.references(package)
    print(dict(source_events_associated=len(annotations)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('primary','prepare_associations','merge_associations'));p.add_argument('--package',type=Path,required=True);a=p.parse_args()
    globals()[a.stage](a.package)
