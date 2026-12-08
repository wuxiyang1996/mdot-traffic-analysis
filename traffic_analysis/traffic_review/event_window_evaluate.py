"""Identity scoring with explicit known front-crossing window exclusions.

A physical event with a demonstrated front crossing outside the reference
window cannot consume an optimistic in-window match. The frozen scorer is
otherwise unchanged; old references and candidate outputs remain intact.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from .astra_evaluate import resolved_region


def score_units(events,unit_references,associations,clips,segments,condition):
    reference={key:r for key,r in unit_references.items() if resolved_region(r,segments)}
    by_id={e['event_id']:e for e in events}
    roots=[e for e in events if e['clip_id'] in clips and e[condition]['counted'] and resolved_region(e,segments)]
    members=defaultdict(list)
    for event in events:
        root=event['event_id'] if condition=='baseline' else event['scenario']['canonical_event_id']
        members[root].append(event['event_id'])
    possibilities={};unresolved=[];mixed={}
    for event in roots:
        key=event['event_id']
        known={associations.get(member,{}).get('unit_reference_id') for member in members[key]}-{None}
        known &= set(reference)
        if len(known)>1:mixed[key]=sorted(known)
        possibilities[key]=known
        if not known:
            # Unresolved anchors can hide a reference unit. Permit any unit in
            # that clip only for optimistic count bounds; never award class,
            # lane, timing or identity correctness for that hypothetical match.
            status=associations.get(key,{}).get('association_status','unresolved')
            if status not in ('no_physical_vehicle','outside_primary_clip','outside_reference_window'):
                unresolved.append(key)
                possibilities[key]={rkey for rkey,r in reference.items() if r['clip_id']==event['clip_id']}
    keys=sorted(reference)
    costs=np.full((len(keys),len(roots)),1e6)
    for i,key in enumerate(keys):
        for j,event in enumerate(roots):
            identity=event['event_id']
            if key in possibilities[identity]:
                costs[i,j]=min(abs(event['session_time_s']-reference[key]['session_time_s']),100)+(100 if identity in unresolved else 0)
    pairs=[]
    if len(keys) and roots:
        a,b=linear_sum_assignment(costs)
        for i,j in zip(a,b):
            if costs[i,j]>=1e6:continue
            key=keys[i];event=roots[j];identity=event['event_id'];r=reference[key]
            certain=(identity not in unresolved and identity not in mixed and
                     associations.get(identity,{}).get('unit_reference_id')==key)
            pairs.append({'reference_id':key,'event_id':identity,'association_unambiguous':certain,
                'lane_agrees':event[condition]['lane']==r['lane'] if certain else None,
                'class_agrees':event[condition]['vehicle_class']==r['vehicle_class'] if certain else None,
                'reference_class':r['vehicle_class'],
                'crossing_time_error_s':event['session_time_s']-r['session_time_s'] if certain else None})
    certain=[p for p in pairs if p['association_unambiguous']]
    return {'reference_units':len(keys),'counted_anchors':len(roots),'optimistic_unit_matches':len(pairs),
        'missed_unit_lower_bound':len(keys)-len(pairs),'extra_anchor_lower_bound':len(roots)-len(pairs),
        'matched_event_error_lower_bound':len(keys)+len(roots)-2*len(pairs),
        'known_false_merge_components':mixed,'unresolved_anchors':unresolved,
        'unambiguous_unit_matches':len(certain),'lane_agreements':sum(p['lane_agrees'] for p in certain),
        'class_agreements':sum(p['class_agrees'] for p in certain),
        'class_groups':{label:{'matched':sum(p['reference_class']==label for p in certain),
            'agrees':sum(p['reference_class']==label and p['class_agrees'] for p in certain)}
                        for label in sorted({r['vehicle_class'] for r in reference.values()})},
        'median_absolute_crossing_time_error_s':float(np.median([abs(p['crossing_time_error_s']) for p in certain])) if certain else None,
        'matches':pairs,
        'unrepresented_reference_units':[key for key in keys if not any(key in values for values in possibilities.values())]}
