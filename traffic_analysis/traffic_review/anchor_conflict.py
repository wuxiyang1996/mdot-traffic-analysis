"""Tri-state spatial evidence: absent detection is not a negative finding."""
import copy

from .anchor_support import supported


def classify(row):
    if row.get('error'):return 'unresolved'
    if supported(row,'full960','mask',3):return 'body_supported'
    if supported(row,'full960','box',3):return 'spatial_conflict'
    return 'unresolved'


def guard_groups(graph,original,states):
    needed={e for g in graph['components'] for e in g['members']}
    if not needed<=set(states):raise ValueError('Every member needs an anchor state')
    if any(states[k] not in ('body_supported','spatial_conflict','unresolved') for k in needed):raise ValueError('Unknown anchor state')
    rejected=[dict(g,conflicting_member_ids=[k for k in g['members'] if states[k]=='spatial_conflict'])
              for g in graph['components'] if any(states[k]=='spatial_conflict' for k in g['members'])]
    reject={p for g in rejected for p in g['supporting_pair_ids']}
    members={p:g['members'] for g in graph['components'] for p in g['supporting_pair_ids']}
    derived=copy.deepcopy(original)
    for row in derived:
        if row['pair_id'] in members:
            row['anchor_contradiction']={'member_states':{k:states[k] for k in members[row['pair_id']]},
                'identity_verified':False,'unresolved_is_not_negative':True}
        if row['pair_id'] in reject:
            row['prediction']='unknown';row['decision_origin']='whole_group_withheld_for_box_mask_spatial_conflict'
    return derived,rejected
