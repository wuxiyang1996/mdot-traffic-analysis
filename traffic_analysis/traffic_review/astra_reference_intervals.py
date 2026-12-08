"""Reference loader accepting an uncertainty interval that ends at the clip end.

Copied from the frozen legacy loader with one bound fix. Point timestamps still
must be strictly inside the clip; only an interval end may equal its duration.
The original evaluator and all reference judgments remain unchanged.
"""
import json
import math
from pathlib import Path

from .prepare import digest
from .validation import CLASSES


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
            if not 0<=start<=end<=clip['duration_s'] or not 0<=lower<=upper:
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
