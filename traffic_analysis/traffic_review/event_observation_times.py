"""Normalize motion observations to session time before source-frame retrieval."""
from .event_trajectory_audit import observations as frozen_observations


def observations(event, clip_offset_s):
    """Retain detector samples; translate clip-relative motion context once.

    Motion support may extend into a continuous neighbouring clip. Negative
    local times are valid there; the SourceStore still enforces session bounds.
    The legacy selector remains untouched for frozen zero-offset experiments.
    """
    if abs(event['session_time_s'] - clip_offset_s - event['target_time_s']) > .002:
        raise ValueError('Event, clip and session clocks do not agree')
    if event['track_association']['points'] or not event['motion_observation']:
        return frozen_observations(event)
    motion = event['motion_observation']
    local = [motion['up_t_s'], event['target_time_s'], motion['down_t_s']]
    times = [clip_offset_s + local[0], event['session_time_s'], clip_offset_s + local[2]]
    return [{'session_time_s': when, 'kind': 'motion_time_context',
             'source_clip_relative_time_s': before, 'source_clip_id': event['clip_id'],
             'source_clip_session_offset_s': clip_offset_s,
             'motion_time_coordinate': 'clip_relative_including_continuous_neighbour_context'}
            for before, when in zip(local, times)]
