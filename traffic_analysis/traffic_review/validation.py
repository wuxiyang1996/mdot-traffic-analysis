"""Prepare blinded full-clip annotation and score explicitly completed references."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .evidence import SourceStore
from .prepare import digest, read_csv

FIELDS = ['manual_vehicle_id','clip_id','crossing_clip_time_s','gate_x_px','lane','vehicle_class','notes']
CLASSES = {'car','truck','bus','motorcycle','uncertain'}


def prepare(store, output):
    if (output/'manifest.json').exists():
        raise ValueError('Validation selection is already frozen; use the existing package')
    development = json.loads((store.data_dir/'benchmark_v1/inputs.json').read_text())
    used = {c['event_id'].split(':')[1] for c in development['cases']}
    legacy = json.loads((store.root/'traffic_analysis/qwen_pilot/cases.json').read_text())
    used.update(c['clip_id'] for c in legacy)
    # 018 already served as historical detector validation. Do not relabel it
    # as a new held-out clip; no full session is unseen in the available data.
    eligible = sorted(set(store.clips)-used-{'018'})
    if len(eligible) < 4:
        raise ValueError('Need four unused clips to prepare this validation package')
    selected = [eligible[round(i*(len(eligible)-1)/3)] for i in range(4)]
    clips = [store.clips[key] for key in selected]
    output.mkdir(parents=True,exist_ok=True)
    manifest = {'schema_version':1,'dataset_id':'blind_full_clip_review_v1','status':'awaiting_independent_annotation',
        'selection_rule':'Four evenly spaced sorted clip IDs outside model-development clips and historical validation clip 018.',
        'split_unit':'clip','session_independent':False,
        'scope':'Previously unused development clips from the same camera/session; does not measure generalization to another session or camera.',
        'asset_root':str(store.root),'source_manifest_sha256':digest(store.data_dir/'source_events.json'),
        'excluded_development_clip_ids':sorted(used),'clips':clips}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (output/'annotations.csv').open('w',newline='') as stream:
        csv.DictWriter(stream,fieldnames=FIELDS).writeheader()
    attestation = {'manifest_sha256':digest(output/'manifest.json'),'annotator':'',
        'independent_of_model_development':False,'blind_to_model_outputs':False,
        'completed_clip_ids':[],'second_reviewer':'','adjudication_notes':''}
    (output/'annotation_attestation.json').write_text(json.dumps(attestation,indent=2)+'\n')
    (output/'README.md').write_text('''# Independent full-clip review package

Status: awaiting human annotation. No reference labels have been supplied.
The four clips were excluded from the model development examples, but share
the same camera and recording session. This is not a new-camera/session test.

Review each complete original video listed in `manifest.json`, without opening
automatic event ledgers, model outputs or historical labels. Enumerate every
independently moving traffic unit whose front crosses the near-carriageway gate
at image y=300, increasing y. A tractor and trailer, or a carrier and its cargo,
are one unit. Include vehicles missed by the automatic detector. Do not add
separate rows for reflections, trailer parts, carried cars or roof lights.

Fill `annotations.csv`: a unique manual vehicle ID, clip ID, crossing time in
seconds from the first source frame, the approximate x at the gate, lane and
class. Preserve `uncertain` when the body is not identifiable. Classes are
`car`, `truck`, `bus`, `motorcycle`, `uncertain`; truck includes pickups and
car carriers. Do not copy detector track IDs. Record occlusion and ambiguity
in notes, and have a second reviewer adjudicate disputed physical units.

Lane intervals at the gate are [125,190), [190,250), [250,308), [308,365),
[365,420] for L1 through L5. These apply only to the fixed original 640x480 view.
Use actual source timestamps; do not infer seconds from an assumed frame rate.
Full-clip completion must be confirmed even when a clip has no crossings.

Only after completing the review, fill `annotation_attestation.json` with the
annotator, blindness/independence declarations and all completed clip IDs.
The scorer refuses incomplete or non-independent declarations. It reports
one-to-one matches, missed/extra units, lane/class agreement and crossing-time
error separately. A maximum 0.45 s time and 80 px horizontal gate separation
allows matching across an incorrect adjacent-lane prediction. Ambiguous close
matches are flagged for adjudication, not presented as verified identities.
This package does not provide independent absolute-speed truth.
''')
    return manifest


def match(reference, predicted, max_dt=.45, max_dx=80):
    if not reference or not predicted:
        return [],len(reference),len(predicted)
    cost = np.full((len(reference),len(predicted)),1e6)
    for i,r in enumerate(reference):
        for j,p in enumerate(predicted):
            dt, dx = abs(r['session_time_s']-p['session_time_s']), abs(r['gate_x_px']-p['gate_x_px'])
            if r['session'] == p['session'] and dt <= max_dt and dx <= max_dx:
                cost[i,j] = dt/max_dt+dx/max_dx
    a,b = linear_sum_assignment(cost)
    pairs = []
    for i,j in zip(a,b):
        if cost[i,j] >= 1e6: continue
        alternatives = [cost[i,k] for k in range(len(predicted)) if k != j]+[cost[k,j] for k in range(len(reference)) if k != i]
        pairs.append({'reference_id':reference[i]['manual_vehicle_id'],'event_id':predicted[j]['event_id'],
            'time_error_s':predicted[j]['session_time_s']-reference[i]['session_time_s'],
            'lane_agrees':predicted[j]['lane']==reference[i]['lane'],
            'class_agrees':predicted[j]['vehicle_class']==reference[i]['vehicle_class'],
            'reference_class':reference[i]['vehicle_class'],
            'ambiguous_match':any(v <= cost[i,j]+.1 for v in alternatives)})
    return pairs,len(reference)-len(pairs),len(predicted)-len(pairs)


def evaluate(package, overlay_file, output):
    manifest = json.loads((package/'manifest.json').read_text())
    attestation = json.loads((package/'annotation_attestation.json').read_text())
    clips = {c['clip_id']:c for c in manifest['clips']}
    if (attestation['manifest_sha256'] != digest(package/'manifest.json') or not attestation['annotator'].strip()
            or attestation['independent_of_model_development'] is not True or attestation['blind_to_model_outputs'] is not True
            or set(attestation['completed_clip_ids']) != set(clips)):
        raise ValueError('Independent blinded annotation of every selected clip is required before scoring')
    refs, ids = [],set()
    for row in read_csv(package/'annotations.csv'):
        key = row['manual_vehicle_id']
        if not key or key in ids or row['clip_id'] not in clips: raise ValueError('Invalid manual reference identity')
        ids.add(key);clip=clips[row['clip_id']]
        t,x = float(row['crossing_clip_time_s']),float(row['gate_x_px'])
        if not math.isfinite(t) or not math.isfinite(x) or not 0<=t<clip['duration_s'] or not 125<=x<=420:
            raise ValueError('Manual crossing is outside the observed clip/gate')
        if row['lane'] not in ('L1','L2','L3','L4','L5') or row['vehicle_class'] not in CLASSES:
            raise ValueError('Unknown manual lane/class')
        refs.append(dict(row,session=clip['session'],session_time_s=clip['offset_s']+t,gate_x_px=x))
    overlay = json.loads(overlay_file.read_text())
    if overlay['sources']['source_manifest_sha256'] != manifest['source_manifest_sha256']:
        raise ValueError('Annotation and output refer to different source ledgers')
    conditions = {}
    for condition in ('baseline','scenario'):
        predictions = [dict(event_id=e['event_id'],session=e['session'],gate_x_px=e['target_xy'][0],
            session_time_s=e['session_time_s'],lane=e[condition]['lane'],vehicle_class=e[condition]['vehicle_class'])
            for e in overlay['events'] if e['clip_id'] in clips and e[condition]['counted']]
        pairs, missed, extra = match(refs,predictions)
        conditions[condition] = {'reference_vehicles':len(refs),'predicted_units':len(predictions),
            'matched':len(pairs),'missed':missed,'extra':extra,'signed_count_error':len(predictions)-len(refs),
            'matched_event_error':missed+extra,'ambiguous_matches':sum(p['ambiguous_match'] for p in pairs),
            'matched_lane_agreement':sum(p['lane_agrees'] for p in pairs),
            'matched_class_agreement':sum(p['class_agrees'] for p in pairs),
            'class_groups':{label:{'matched':sum(p['reference_class']==label for p in pairs),
                'agrees':sum(p['reference_class']==label and p['class_agrees'] for p in pairs)} for label in sorted(CLASSES)},
            'median_absolute_crossing_time_error_s':float(np.median([abs(p['time_error_s']) for p in pairs])) if pairs else None,
            'matches':pairs}
    result = {'dataset_id':manifest['dataset_id'],'session_independent':False,'absolute_speed_validated':False,
        'annotation_sha256':digest(package/'annotations.csv'),'attestation_sha256':digest(package/'annotation_attestation.json'),
        'overlay_sha256':digest(overlay_file),'conditions':conditions,
        'acceptance':{'fewer_matched_event_errors':conditions['scenario']['matched_event_error']<conditions['baseline']['matched_event_error'],
            'no_increase_in_missed_vehicles':conditions['scenario']['missed']<=conditions['baseline']['missed'],
            'no_ambiguous_matches':not any(c['ambiguous_matches'] for c in conditions.values())}}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','evaluate'])
    p.add_argument('--package',type=Path,default=Path('traffic_analysis/traffic_review_data/blind_validation_v1'))
    p.add_argument('--overlay',type=Path)
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        r = prepare(SourceStore('traffic_analysis/traffic_review_data'),a.package)
        print(json.dumps({'status':r['status'],'clips':[c['clip_id'] for c in r['clips']]},indent=2))
    else:
        if not a.overlay or not a.output: p.error('Scoring requires --overlay and --output')
        r = evaluate(a.package,a.overlay,a.output)
        print(json.dumps(r['acceptance'],indent=2))
