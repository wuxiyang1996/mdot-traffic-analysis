"""Withhold whole proposed groups when a member anchor lacks measured support."""
import copy


def apply_guard(graph,original,support):
    needed={e for g in graph['components'] for e in g['members']}
    if not needed<=set(support):raise ValueError('Every original member needs a support result')
    rejected=[dict(g,unsupported_member_ids=[e for e in g['members'] if support[e] is not True])
              for g in graph['components'] if any(support[e] is not True for e in g['members'])]
    rejected_edges={p for g in rejected for p in g['supporting_pair_ids']}
    members={p:g['members'] for g in graph['components'] for p in g['supporting_pair_ids']}
    derived=copy.deepcopy(original)
    for row in derived:
        if row['pair_id'] in members:
            row['anchor_grounding']={'member_support':{k:support[k] for k in members[row['pair_id']]},
                'identity_verified':False,'non_support_is_false_trigger':False}
        if row['pair_id'] in rejected_edges:
            row['prediction']='unknown'
            row['decision_origin']='whole_original_group_withheld_for_unsupported_member_anchor'
    return derived,rejected
