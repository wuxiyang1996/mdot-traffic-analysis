"""Evaluate frozen candidates against explicitly model-generated blind references."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .prepare import digest
from .validation import CLASSES, match


def load_reference(package):
    manifest=json.loads((package/'manifest.json').read_text())
    source=json.loads(Path(manifest['source_selection_manifest']).read_text())
    if digest(Path(manifest['source_selection_manifest']))!=manifest['source_selection_sha256']:
        raise ValueError('Source selection changed after the blind review')
    clips={c['clip_id']:c for c in source['clips']}
    rows,uncertain,provenance=[],[],[]
    for entry in manifest['clips']:
        identity=entry['clip_id'];clip=clips[identity]
        packet_file=Path(entry['packet']);packet=json.loads(packet_file.read_text())
        if digest(packet_file)!=entry['packet_sha256']:
            raise ValueError('Blind visual packet changed')
        path=package/identity/'astra_reference.json';annotation=json.loads(path.read_text())
        if annotation['clip_id']!=identity or annotation['reference_kind']!='model_reference_not_human_gold':
            raise ValueError('Wrong reference type or clip')
        if any(annotation.get(key) is not False for key in
               ('detector_proposals_seen','candidate_model_outputs_seen','historical_labels_seen')):
            raise ValueError('Reference was exposed to detector proposals or candidate answers')
        expected={str(Path(p['path']).resolve()) for p in packet['contact_sheets']}
        observed={str(Path(p).resolve()) for p in annotation['all_clip_sheets_inspected']}
        if observed!=expected:
            raise ValueError('Every full-clip contact sheet must be inspected')
        source_times={}
        for sheet in packet['contact_sheets']:
            if digest(Path(sheet['path']))!=sheet['sha256']:
                raise ValueError('Full-clip evidence changed')
            source_times[str(Path(sheet['path']).resolve())]=[f['clip_time_s'] for f in sheet['frames']]
        for detail in (package/identity).glob('detail_*/frames.json'):
            sheets=json.loads(detail.read_text())
            # Source-only diagnostics can archive one montage as an object.
            if isinstance(sheets,dict):sheets=[sheets]
            for sheet in sheets:
                if digest(Path(sheet['path']))!=sheet['sha256']:
                    raise ValueError('Detailed evidence changed')
                source_times[str(Path(sheet['path']).resolve())]=[f['clip_time_s'] for f in sheet['frames']]
        for v in annotation['vehicles']:
            t,x=float(v['crossing_clip_time_s']),float(v['gate_x_px'])
            if not math.isfinite(t+x) or not 0<=t<clip['duration_s'] or not 125<=x<=420:
                raise ValueError('Reference crossing is outside the observed gate')
            if v['vehicle_class'] not in CLASSES or v['lane'] not in ('L1','L2','L3','L4','L5'):
                raise ValueError('Invalid reference class/lane')
            bracket=v['crossing_bracket_s']
            if len(bracket)!=2 or not bracket[0]-.001<=t<=bracket[1]+.001:
                raise ValueError('Reference crossing must be inside its source-time bracket')
            cited=[]
            for evidence in v['evidence']:
                key=str(Path(evidence['sheet']).resolve())
                if key not in source_times:
                    raise ValueError('Reference cites an unknown evidence sheet')
                for when in evidence['frame_times_s']:
                    if not any(abs(when-source)<.0011 for source in source_times[key]):
                        raise ValueError(f'Reference cites a time absent from its sheet: {v["reference_id"]}, {when}')
                    cited.append(when)
            if not all(any(abs(t-c)<.0011 for c in cited) for t in bracket):
                raise ValueError('Both crossing bracket frames must be cited')
            rows.append(dict(v,manual_vehicle_id=v['reference_id'],clip_id=identity,session=clip['session'],
                             session_time_s=clip['offset_s']+t,gate_x_px=x,
                             bracket_width_s=bracket[1]-bracket[0]))
        for segment in annotation['unresolved_segments']:
            start,end=float(segment['start_s']),float(segment['end_s'])
            lower,upper=segment['possible_additional_vehicles_min'],segment['possible_additional_vehicles_max']
            if not 0<=start<=end<clip['duration_s'] or not 0<=lower<=upper:
                raise ValueError('Invalid unresolved reference segment')
            uncertain.append(dict(segment,clip_id=identity,session=clip['session'],
                                  session_start_s=clip['offset_s']+start,session_end_s=clip['offset_s']+end))
        provenance.append({'clip_id':identity,'model':annotation['reviewer_model'],
            'annotation_file':str(path),'annotation_sha256':digest(path),'packet_sha256':entry['packet_sha256'],
            'confirmed_crossings':len(annotation['vehicles']),'unresolved_segments':len(annotation['unresolved_segments']),
            'full_clip_contact_sheets_inspected':len(observed)})
    if len({r['reference_id'] for r in rows})!=len(rows):
        raise ValueError('Duplicate reference identity')
    return manifest,clips,rows,uncertain,provenance


def resolved_region(row,segments,padding=.45):
    return not any(row['clip_id']==s['clip_id'] and
                   s['session_start_s']-padding<=row['session_time_s']<=s['session_end_s']+padding for s in segments)


def metrics(reference,predictions):
    pairs,missed,extra=match(reference,predictions)
    return {'reference_units':len(reference),'predicted_units':len(predictions),
        'matched':len(pairs),'missed_reference_units':missed,'extra_predicted_units':extra,
        'matched_event_error':missed+extra,'signed_count_error':len(predictions)-len(reference),
        'ambiguous_matches':sum(p['ambiguous_match'] for p in pairs),
        'lane_agreements':sum(p['lane_agrees'] for p in pairs),
        'class_agreements':sum(p['class_agrees'] for p in pairs),
        'class_groups':{label:{'reference_units':sum(r['vehicle_class']==label for r in reference),
            'matched':sum(p['reference_class']==label for p in pairs),
            'agrees':sum(p['reference_class']==label and p['class_agrees'] for p in pairs)} for label in sorted(CLASSES)},
        'median_absolute_crossing_time_error_s':float(np.median([abs(p['time_error_s']) for p in pairs])) if pairs else None,
        'matches':pairs}


def evaluate(package,overlay_file,output):
    manifest,clips,reference,uncertain,provenance=load_reference(package)
    overlay=json.loads(overlay_file.read_text())
    if overlay['sources']['source_manifest_sha256']!=manifest['source_manifest_sha256']:
        raise ValueError('Candidate and reference refer to different source ledgers')
    resolved=[r for r in reference if resolved_region(r,uncertain)]
    conditions={}
    lower=len(reference)+sum(s['possible_additional_vehicles_min'] for s in uncertain)
    upper=len(reference)+sum(s['possible_additional_vehicles_max'] for s in uncertain)
    for condition in ('baseline','scenario'):
        predictions=[dict(event_id=e['event_id'],clip_id=e['clip_id'],session=e['session'],
            session_time_s=e[condition].get('session_time_s',e['session_time_s']),gate_x_px=e['target_xy'][0],
            lane=e[condition]['lane'],vehicle_class=e[condition]['vehicle_class']) for e in overlay['events']
            if e['clip_id'] in clips and e[condition]['counted']]
        comparable=[p for p in predictions if resolved_region(p,uncertain)]
        conditions[condition]={
            'full_clip_predicted_units':len(predictions),'full_clip_reference_count_interval':[lower,upper],
            'full_clip_signed_count_error_interval':[len(predictions)-upper,len(predictions)-lower],
            'resolved_region':metrics(resolved,comparable),
            'excluded_reference_units_near_unresolved_segments':len(reference)-len(resolved),
            'excluded_predictions_near_unresolved_segments':len(predictions)-len(comparable),
            'per_clip':{clip:metrics([r for r in resolved if r['clip_id']==clip],
                                     [p for p in comparable if p['clip_id']==clip]) for clip in clips}}
    b,s=conditions['baseline']['resolved_region'],conditions['scenario']['resolved_region']
    result={'reference_kind':'astra_model_reference_not_human_gold','reviewer_models':sorted({p['model'] for p in provenance}),
        'reference_was_blind_to_detector_and_candidate_outputs':True,'session_independent':manifest.get('session_independent',False),
        'source_clips':sorted(clips),'source_seconds':sum(c['duration_s'] for c in clips.values()),
        'reference_provenance':provenance,'unresolved_segments':uncertain,
        'uncertainty_exclusion_padding_s':.45,'matching_limits':{'max_dt_s':.45,'max_dx_px':80},
        'overlay_sha256':digest(overlay_file),'conditions':conditions,
        'model_reference_acceptance_checks':{'fewer_matched_event_errors':s['matched_event_error']<b['matched_event_error'],
            'no_increase_in_missed_units':s['missed_reference_units']<=b['missed_reference_units'],
            'no_ambiguous_matches':not (b['ambiguous_matches'] or s['ambiguous_matches']),
            'full_reference_unambiguous':not uncertain},
        'absolute_speed_validated':False,'original_astra_32_evaluated':False,
        'interpretation':'Agreement with a blind Astra reference on held-out source clips. It is not independently measured human accuracy or the original Astra 26/32 benchmark. Count intervals and unresolved regions are retained.',
        'evaluator_sha256':digest(Path(__file__))}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=Path('traffic_analysis/traffic_review_data/astra_validation_v1'))
    p.add_argument('--overlay',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not a.overlay:
        _,_,rows,segments,provenance=load_reference(a.package)
        print(json.dumps({'confirmed_crossings':len(rows),'unresolved_segments':segments,'provenance':provenance},indent=2))
    else:
        if not a.output:p.error('Evaluation requires --output')
        r=evaluate(a.package,a.overlay,a.output)
        print(json.dumps({k:{'full_units':v['full_clip_predicted_units'],
                            'resolved_error':v['resolved_region']['matched_event_error'],
                            'resolved_missed':v['resolved_region']['missed_reference_units'],
                            'resolved_extra':v['resolved_region']['extra_predicted_units']} for k,v in r['conditions'].items()},indent=2))
