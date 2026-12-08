"""Build a reproducible review queue from automatic observations, never reference labels."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .prepare import event_id, read_csv
from .evidence import SourceStore


def route(source, baseline, speeds, gate_edges):
    by_speed = {event_id(row):row for row in speeds}
    events = {e['event_id']:e for e in source['events']}
    if set(by_speed) != set(events) or set(baseline) != set(events):
        raise ValueError('Routing inputs must cover the identical event population')
    queue = []
    for identity, event in events.items():
        reasons = []
        uncertain = baseline[identity]['vehicle_class'] == 'uncertain'
        if uncertain:
            reasons.append('baseline_class_uncertain')
        if event['track_association']['kind'] != 'detector_event':
            reasons.append('motion_or_partial_track_event')
        close = [other for other in event['nearby_event_ids']
                 if abs(events[other]['session_time_s']-event['session_time_s']) <= 1
                 and abs(events[other]['target_xy'][0]-event['target_xy'][0]) <= 60]
        if close:
            reasons.append('nearby_crossing_candidate')
        if min(abs(event['target_xy'][0]-edge) for edge in gate_edges) <= 8:
            reasons.append('near_lane_boundary')
        problems = set(by_speed[identity]['eligibility_reason'].split('|'))
        if problems & {'possible_lane_change','possible_track_switch','temporal_gap','inconsistent_direction'}:
            reasons.append('trajectory_consistency_flag')
        # A fixed 10% sample of already-definite classifications is eligible even
        # when every automatic quality signal is quiet. This is not model confidence.
        sample = int.from_bytes(hashlib.sha256(('mdot-review-control-v1:'+identity).encode()).digest()[:8],'big')
        if not uncertain and sample % 100 < 10:
            reasons.append('sampled_definite_control')
        if not reasons:
            continue
        tasks = ['vehicle_class','event_validity']
        if any(x in reasons for x in ('near_lane_boundary','trajectory_consistency_flag','motion_or_partial_track_event')):
            tasks.append('identity_lane_time')
        if 'trajectory_consistency_flag' in reasons:
            tasks.append('speed_eligibility')
        queue.append({'event_id':identity,'tasks':tasks,'routing_reasons':reasons,
                      'nearby_candidate_ids':close,'baseline_class_was_definite':not uncertain})
    return {'policy_id':'source_quality_routing_v1',
            'status':'Unvalidated routing proposal; flags request review and never suppress a vehicle.',
            'parameters':{'candidate_time_s':1,'candidate_x_px':60,'lane_edge_px':8,
                          'definite_control_hash_percent':10,'seed':'mdot-review-control-v1'},
            'reference_labels_used':False, 'source_events':len(events),'queued_events':len(queue),
            'definite_events_queued':sum(r['baseline_class_was_definite'] for r in queue),
            'reason_counts':dict(Counter(x for r in queue for x in r['routing_reasons'])),
            'task_counts':dict(Counter(x for r in queue for x in r['tasks'])),
            'queue':queue}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    args = parser.parse_args()
    source = json.loads((args.data/'source_events.json').read_text())
    baseline = json.loads((args.data/'baseline_events.json').read_text())
    root = Path(source['asset_root'])
    geometry = json.loads((root/source['geometry_file']).read_text(encoding='utf-8-sig'))
    store = SourceStore(args.data)
    report = route(source,baseline,read_csv(store.artifact_path('speeds','traffic_analysis/results/speeds.csv')),geometry['gate_edges_x'])
    output = args.data/'review_queue.json'
    text = json.dumps(report,indent=2)+'\n'
    if output.exists() and output.read_text() != text:
        raise ValueError('Queue changed; use a new audited dataset directory')
    output.write_text(text)
    print(json.dumps({k:v for k,v in report.items() if k!='queue'},indent=2))


if __name__ == '__main__':
    main()
