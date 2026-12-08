"""Geometric evidence check, independent of the detector inference runtime."""


def body_support(frames, target_time):
    # Boxes can veto a claim; they cannot establish a new physical traffic unit.
    supported = [f for f in frames if abs(f['session_time_s'] - target_time) <= .205
                 and any(b['distance_to_target_px'] <= 8 and not b['crop_boundary_touch']
                         for b in f['boxes'])]
    source_ids = sorted({f['source_id'] for f in supported})
    return {'supporting_frame_ids': [f['id'] for f in supported],
            'supporting_source_ids': source_ids,
            'body_supported': len(source_ids) >= 2,
            'identity_verified': False, 'new_vehicle_count_authorized': False}
