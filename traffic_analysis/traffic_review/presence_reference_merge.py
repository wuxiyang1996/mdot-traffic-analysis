"""Join independently reviewed v7 windows without rewriting their decisions."""
import argparse
import statistics
from datetime import datetime, timezone
from pathlib import Path

from .anchor_holdout_setup import read, save
from .astra_evaluate import load_reference
from .astra_identity_evaluate import references
from .presence_holdout_setup import PACKAGE, CLIP
from .prepare import digest


def primary():
    folder=PACKAGE/CLIP;packet=read(folder/'packet.json');vehicles=[];segments=[];sheets=set();provenance=[]
    windows=read(PACKAGE/'frozen_policy.json')['reference_windows']
    for window in windows:
        path=folder/window['id']/'astra_reference.json';part=read(path);subpacket=read(path.parent/'packet.json')
        assert part['clip_id']==CLIP and part['reference_kind']=='model_reference_not_human_gold'
        assert all(part[key] is False for key in ('detector_proposals_seen','candidate_model_outputs_seen','historical_labels_seen'))
        assert set(part['all_clip_sheets_inspected'])=={s['path'] for s in subpacket['contact_sheets']}
        assert digest(path.parent/'astra_reference_initial.json')==part['initial_reference_sha256']
        for v in part['vehicles']:
            assert window['start_s']<=v['crossing_clip_time_s']<window['end_s']
            expected='L'+str(next(i+1 for i,(left,right) in enumerate(packet['lanes']) if left<=v['gate_x_px']<right or i==4 and v['gate_x_px']==right))
            assert v['lane']==expected,(v['reference_id'],v['lane'],expected)
        vehicles+=part['vehicles'];segments+=part['unresolved_segments'];sheets.update(part['all_clip_sheets_inspected'])
        provenance.append({'window':window,'annotation_file':str(path),'annotation_sha256':digest(path),
            'initial_annotation_sha256':part['initial_reference_sha256'],
            'reviewer_context':part['reviewer_context'],'refinement_scope':part['refinement_scope'],
            'units':len(part['vehicles'])})
    assert sheets=={s['path'] for s in packet['contact_sheets']}
    assert len({v['reference_id'] for v in vehicles})==len(vehicles)
    merged={'clip_id':CLIP,'reviewer_model':'gpt-6.2-astra','reference_kind':'model_reference_not_human_gold',
        'detector_proposals_seen':False,'candidate_model_outputs_seen':False,'historical_labels_seen':False,
        'reviewer_context':'Three reused Astra reviewers, each independently enumerating one disjoint window; source-only timing refinement before association.',
        'all_clip_sheets_inspected':[s['path'] for s in packet['contact_sheets']],
        'vehicles':sorted(vehicles,key=lambda v:v['crossing_clip_time_s']),
        'unresolved_segments':segments,'window_provenance':provenance}
    save(folder/'astra_reference.json',merged)
    _,_,loaded,_,_=load_reference(PACKAGE)
    widths=[r['bracket_width_s'] for r in loaded]
    save(folder/'reference_merge_receipt.json',{'merged_utc':datetime.now(timezone.utc).isoformat(),
        'reference_sha256':digest(folder/'astra_reference.json'),'window_provenance':provenance,
        'unique_units':len(loaded),'source_contact_sheets':len(sheets),'window_intervals_disjoint':True,
        'all_bracket_frames_present_in_cited_images':True,'median_bracket_width_s':statistics.median(widths),
        'max_bracket_width_s':max(widths),'merge_code_sha256':digest(Path(__file__))})
    print({'units':len(loaded),'max_bracket_width_s':max(widths)})


def associations():
    folder=PACKAGE/CLIP;packet=read(folder/'associations/inputs.json');items=[];provenance=[]
    for i in (1,2,3):
        path=folder/f'part_{i}/astra_associations.json';part=read(path)
        expected=read(path.parent/'association_inputs.json')['items']
        assert part['candidate_model_outputs_seen'] is False and part['historical_labels_seen'] is False
        assert len(part['items'])==len(expected) and {v['event_id'] for v in part['items']}=={v['event_id'] for v in expected}
        items+=part['items'];provenance.append({'window':f'part_{i}','annotation_file':str(path),
            'annotation_sha256':digest(path),'reviewer_context':part.get('reviewer_context'),
            'items':len(part['items'])})
    assert len(items)==len(packet['items']) and {v['event_id'] for v in items}=={v['event_id'] for v in packet['items']}
    save(folder/'astra_associations.json',{'clip_id':CLIP,'reviewer_model':'gpt-6.2-astra',
        'reference_kind':'astra_source_event_association','candidate_model_outputs_seen':False,
        'historical_labels_seen':False,'detector_proposals_seen':True,'items':items,'window_provenance':provenance})
    references(PACKAGE)
    print({'associated_source_records':len(items)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('primary','associations'));args=p.parse_args()
    {'primary':primary,'associations':associations}[args.stage]()
