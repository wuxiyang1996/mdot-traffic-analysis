"""Reconstruct label-free track geometry using the existing deterministic tracker."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .. import measure
from .prepare import digest, read_csv


def build(root, destination):
    analysis = root/'traffic_analysis'
    clips = [r for r in read_csv(root/'MDOT_CHART/video_index.csv') if r['camera_id'] == measure.CAMERA]
    clips.sort(key=lambda r:(measure.session(r),r['received_et']))
    tracks, next_id, sessions = {}, 1, {}
    for session in sorted({measure.session(c) for c in clips}):
        block = [c for c in clips if measure.session(c)==session]
        rebuilt, next_id = measure.track_session(block,analysis/'detections',analysis/'frames',next_id)
        for track in rebuilt:
            tracks[f'{session}:{track.ident}'] = [
                {'clip_id':h.clip,'frame_index':h.frame,'clip_time_s':round(h.local,6),
                 'session_time_s':round(h.t,6),'box_pixels':[round(float(x),2) for x in h.box],
                 'detector_score':round(h.score,5)} for h in track.hits]
        sessions[session] = len(rebuilt)
        print(f'Reconstructed session {session}: {len(rebuilt)} tracks',flush=True)
    existing = read_csv(analysis/'results/crossing_tracks.csv.gz')
    lookup = {key:{(p['clip_id'],p['frame_index']):p for p in points} for key,points in tracks.items()}
    for row in existing:
        point = lookup[f"{row['session']}:{row['track_id']}"][row['clip_id'],int(row['frame_index'])]
        expected = [float(row[k]) for k in ('x1','y1','x2','y2')]
        if point['box_pixels'] != expected or abs(point['session_time_s']-float(row['session_t_s'])) > .00011:
            raise ValueError('Reconstruction differs from an existing track; identities cannot be reused')
    data = {'schema_version':1,'scope':'Automatic track geometry, not verified physical vehicle identities.',
            'tracker_sha256':digest(analysis/'measure.py'),'tracks':tracks}
    encoded = json.dumps(data,sort_keys=True,separators=(',',':')).encode()
    destination.parent.mkdir(parents=True,exist_ok=True)
    compressed = gzip.compress(encoded,mtime=0)
    if destination.exists() and destination.read_bytes() != compressed:
        raise ValueError('Existing track bank differs; choose a new output path')
    destination.write_bytes(compressed)
    receipt = {'path':str(destination.relative_to(root)),'sha256':hashlib.sha256(compressed).hexdigest(),
               'payload_sha256':hashlib.sha256(encoded).hexdigest(),'sessions':sessions,
               'tracks':len(tracks),'points':sum(map(len,tracks.values())),
               'matched_existing_points':len(existing),'tracker_sha256':data['tracker_sha256']}
    (analysis/'traffic_review_data/track_bank_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path,default=Path('.runtime/traffic_review/track_bank.json.gz'))
    args = parser.parse_args()
    print(json.dumps(build(args.root.resolve(),args.output.resolve()),indent=2))
