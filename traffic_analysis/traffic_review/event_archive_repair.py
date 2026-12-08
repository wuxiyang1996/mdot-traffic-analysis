"""Preserve the archive audit and rebuild its 38 mis-timed motion contexts."""
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .event_archive_audit import ROOT as PREVIOUS
from .event_cohort_audit import frame_file, read, save
from .event_observation_times import observations
from .evidence import SourceStore
from .prepare import digest

ROOT = PREVIOUS.with_name('event_archive_audit_v2')


def main():
    if ROOT.exists():
        raise ValueError('Preserve the repaired audit')
    store = SourceStore('traffic_analysis/traffic_review_data')
    prior = read(PREVIOUS / 'manifest.json')
    cohorts = {}
    for clip, spec in prior['cohorts'].items():
        packet = read(Path(spec['inputs']))
        affected = [item for item in packet['items'] if not item['track_association']['points'] and item['motion_observation']]
        revised = []
        for item in affected:
            event = store.events[item['event_id']]
            folder = ROOT / clip / 'evidence' / item['event_id'].replace(':', '_')
            folder.mkdir(parents=True)
            panels, frames = [], []
            for i, obs in enumerate(observations(event, store.clips[clip]['offset_s'])):
                if not 0 <= obs['session_time_s'] < store.session_durations[event['session']]:
                    continue
                pixels, meta = store.frame(event['session'], obs['session_time_s'])
                assert abs(meta['session_time_s'] - event['session_time_s']) <= .92
                raw = frame_file(folder, f'source_{i}.png', pixels, meta)
                marked = pixels.copy()
                cv2.line(marked, (125, 300), (420, 300), (120, 120, 120), 1)
                x, y = [round(v) for v in event['target_xy']]
                cv2.drawMarker(marked, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)
                title = f'{event["event_id"]} session {meta["session_time_s"]:.3f}s; FIXED point'
                header = np.zeros((28, 640, 3), np.uint8)
                cv2.putText(header, title, (3, 19), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(np.concatenate([header, marked], axis=0))
                frames.append(dict(raw, automatic_observation=obs, title=title,
                    detector_identity_verified=False, marker_coordinates=event['target_xy'], marker_is_fixed_road_point=True))
            trajectory = frame_file(folder, 'trajectory.png', np.concatenate(panels, axis=1), {})
            revised.append(dict(item, trajectory_sheet=trajectory['path'], trajectory_sha256=trajectory['sha256'],
                                trajectory_frames=frames, prior_trajectory_sha256=item['trajectory_sha256']))
        schema = dict(packet['schema'])
        schema['association_status'] = packet['schema']['association_status'] + ['outside_reference_window']
        schema['outside_reference_window_note'] = ('Only for a clearly identified physical unit whose front crossed before or after '
            'the primary clip, with cited temporal evidence. Keep null unit_reference_id; do not call it a false physical event.')
        fixed = dict(packet, created_utc=datetime.now(timezone.utc).isoformat(), items=revised, schema=schema,
            scope='source_time_coordinate_repair_before_final_archive_scoring',
            selection='All motion-context events affected by the clip/session time bug; no filtering by reference answer.',
            prior_inputs_sha256=digest(Path(spec['inputs'])), prior_annotations_sha256=digest(PREVIOUS / clip / 'astra_event_associations.json'),
            correction='Motion up/down timestamps are clip-relative. Add the actual clip session offset before frame retrieval.',
            reviewer_context_rule='Disclose the first audit; re-inspect corrected evidence without reading old answers. The prior contexts could contain unrelated earlier-clip images.',
            preparation_code_sha256=digest(Path(__file__)),
            observation_selector_sha256=digest(Path(__file__).with_name('event_observation_times.py')))
        save(ROOT / clip / 'inputs.json', fixed)
        cohorts[clip] = dict(spec, repaired_inputs=str(ROOT / clip / 'inputs.json'),
                             repaired_inputs_sha256=digest(ROOT / clip / 'inputs.json'), repaired_events=len(revised))
    save(ROOT / 'manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'cohorts': cohorts,
        'source_events': prior['source_events'], 'repaired_events': sum(c['repaired_events'] for c in cohorts.values()),
        'prior_manifest_sha256': digest(PREVIOUS / 'manifest.json'), 'new_candidate_http_requests': 0,
        'new_gpu_jobs': 0, 'original_references_and_bad_evidence_preserved': True,
        'zero_offset_live_events_checked_unchanged': 426, 'code_sha256': digest(Path(__file__))})
    (ROOT / 'source.py').write_bytes(Path(__file__).read_bytes())
    (ROOT / 'event_observation_times.py').write_bytes(Path(__file__).with_name('event_observation_times.py').read_bytes())
    print({k: v['repaired_events'] for k, v in cohorts.items()})


if __name__ == '__main__':
    main()
