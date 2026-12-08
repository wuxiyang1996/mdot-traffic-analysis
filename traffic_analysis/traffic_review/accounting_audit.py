"""Offline unit-level accounting on historical reference groups, not global truth."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .evaluate import canonical
from .prepare import digest


def reference_units(references):
    units = {}
    false = set()
    for identity,reference in references.items():
        status = reference['event_status']
        if status in ('independent_vehicle','duplicate'):
            unit = canonical(identity,references)
            units[identity] = unit
            # The manual duplicate link also establishes its physical-unit root,
            # even when that root had no separate type-review row.
            units[unit] = unit
        elif status == 'false_trigger': false.add(identity)
    if set(units)&false: raise ValueError('A false trigger cannot be a reference unit root')
    return units,false


def unit_accounting(events,units,false,condition):
    by_id = {e['event_id']:e for e in events}
    if set(units)-set(by_id) or false-set(by_id): raise ValueError('Missing source reference events')
    assignments = defaultdict(set)
    members = defaultdict(list)
    external = set()
    for identity in set(units)|false:
        row = by_id[identity]
        parent = identity if condition == 'baseline' else row['scenario']['canonical_event_id']
        if parent not in by_id: raise ValueError('Missing canonical source event')
        if not by_id[parent][condition]['counted']: continue
        members[parent].append(identity)
        assignments[parent]  # A remaining known false trigger is still an anchor.
        if identity in units: assignments[parent].add(units[identity])
        if parent not in units and parent not in false: external.add(parent)
    roots, identities = sorted(assignments),sorted(set(units.values()))
    pairs = []
    if roots and identities:
        costs = np.array([[0 if unit in assignments[root] else 1e6 for root in roots] for unit in identities])
        a,b = linear_sum_assignment(costs)
        pairs = [(identities[i],roots[j]) for i,j in zip(a,b) if costs[i,j]<1e6]
    represented = defaultdict(list)
    for root,group in assignments.items():
        for unit in group: represented[unit].append(root)
    return {'reference_units':len(identities),'anchors_representing_reviewed_events':len(roots),
        'optimistic_one_to_one_matches':len(pairs),
        'missed_reference_units_lower_bound':len(identities)-len(pairs),
        'extra_anchors_lower_bound':len(roots)-len(pairs),
        'false_merge_components':{root:sorted(group) for root,group in assignments.items() if len(group)>1},
        'fragmented_reference_units':{unit:sorted(group) for unit,group in represented.items() if len(group)>1},
        'false_only_counted_anchors':[root for root,group in assignments.items() if not group],
        'anchors_without_historical_reference':sorted(external),
        'unrepresented_reference_units':[unit for unit in identities if not represented[unit]]}


def audit(overlay_file,references_file,output):
    overlay = json.loads(overlay_file.read_text())
    references = json.loads(references_file.read_text())
    units,false = reference_units(references)
    links = []
    for event in overlay['events']:
        for suggestion in event['suggestions']:
            parent = suggestion.get('same_vehicle_event_id')
            if suggestion['task'] != 'event_validity' or suggestion['prediction'] != 'duplicate' or not parent: continue
            identity = event['event_id']
            if identity in units and parent in units:
                relation = 'same_reference_unit' if units[identity]==units[parent] else 'different_reference_units'
            elif identity in false or parent in false: relation = 'contains_reference_false_trigger'
            else: relation = 'insufficient_historical_reference'
            links.append({'event_id':identity,'parent_event_id':parent,'reference_relation':relation,
                          'source_was_independent_representative':references.get(identity,{}).get('event_status')=='independent_vehicle'})
    result = {'reference_scope':'Historical reviewed units and their linked parents only; not independent full-video validation.',
        'interpretation':'Errors are optimistic lower bounds in the reviewed subset. Unreviewed anchors can hide additional merges or errors. A changed representative ID alone does not prove a missed vehicle.',
        'overlay_sha256':digest(overlay_file),'references_sha256':digest(references_file),
        'reference_positive_events':len(units),'reference_false_events':len(false),
        'baseline':unit_accounting(overlay['events'],units,false,'baseline'),
        'scenario':unit_accounting(overlay['events'],units,false,'scenario'),'proposed_identity_links':links,
        'independent_full_video_validation':False}
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--overlay',type=Path,required=True)
    p.add_argument('--references',type=Path,default=Path('traffic_analysis/traffic_review_data/historical_references.json'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.overlay,a.references,a.output)
    print(json.dumps({condition:{k:r[condition][k] for k in ('reference_units','optimistic_one_to_one_matches','missed_reference_units_lower_bound','extra_anchors_lower_bound')}
                      for condition in ('baseline','scenario')},indent=2))
