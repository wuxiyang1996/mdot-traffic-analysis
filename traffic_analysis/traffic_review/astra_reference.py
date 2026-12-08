"""Source-only visual packets for an Astra full-clip reference, without detector proposals."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np


ROI = (100, 140, 460, 440)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames(video, times):
    """Nearest real presentation timestamps; decode once and never invent frames."""
    targets = sorted(times)
    output = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        first = None
        previous = None
        index = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Missing source presentation timestamp')
            t = float(frame.pts * stream.time_base)
            if first is None:
                first = t
            t -= first
            pixels = frame.to_ndarray(format='bgr24')
            current = (pixels, {'clip_time_s': t, 'pts': frame.pts, 'time_base': str(stream.time_base)})
            while index < len(targets) and t >= targets[index]:
                choice = min([x for x in (previous, current) if x is not None],
                             key=lambda x: abs(x[1]['clip_time_s'] - targets[index]))
                if abs(choice[1]['clip_time_s'] - targets[index]) > .12:
                    raise ValueError('Requested sample has no nearby actual source frame')
                output.append((choice[0], dict(choice[1], requested_time_s=targets[index])))
                index += 1
            if index == len(targets):
                break
            previous = current
    # A rounded requested endpoint can be slightly later than the final PTS.
    # Reuse that real frame only within the same bounded nearest-frame tolerance.
    while previous is not None and index < len(targets) and abs(previous[1]['clip_time_s']-targets[index]) <= .12:
        output.append((previous[0], dict(previous[1], requested_time_s=targets[index])))
        index += 1
    if len(output) != len(targets):
        raise ValueError('Source ended before requested evidence was available')
    return output


def sheet_views(video, times, output, clip_id, full=False, columns=3):
    decoded = frames(video, times)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for offset in range(0, len(decoded), 9):
        group = decoded[offset:offset+9]
        cards = []
        metadata = []
        for i, (pixels, item) in enumerate(group):
            if pixels.shape[:2] != (480, 640):
                raise ValueError('Expected the fixed original 640x480 view')
            box = (0, 0, 640, 480) if full else ROI
            x0, y0, x1, y1 = box
            view = pixels[y0:y1, x0:x1].copy()
            # Geometry only, no predictions or target markers.
            cv2.line(view, (125-x0, 300-y0), (420-x0, 300-y0), (0, 200, 0), 1)
            for x in (125, 190, 250, 308, 365, 420):
                cv2.line(view, (x-x0, 296-y0), (x-x0, 304-y0), (0, 200, 0), 1)
            header = np.zeros((26, view.shape[1], 3), np.uint8)
            caption = f"{clip_id}  {item['clip_time_s']:.3f}s  frame {offset+i:03d}"
            cv2.putText(header, caption, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
            cards.append(np.concatenate([header, view], axis=0))
            metadata.append(dict(item, sample_index=offset+i, original_box_xyxy=list(box),
                                 panel_row=i//columns, panel_column=i%columns))
        while len(cards) % columns:
            cards.append(np.zeros_like(cards[0]))
        image = np.concatenate([np.concatenate(cards[i:i+columns], axis=1)
                                for i in range(0, len(cards), columns)], axis=0)
        path = output/f'sheet_{offset//9:03d}.jpg'
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise IOError('Failed to save source evidence')
        records.append({'path': str(path.resolve()), 'sha256': sha(path), 'frames': metadata})
    return records


def prepare(source, output):
    if (output/'manifest.json').exists():
        raise ValueError('Reference selection is frozen; use its existing packet')
    original = json.loads(source.read_text())
    asset_root = Path(original['asset_root'])
    clips = []
    for clip in original['clips']:
        video = asset_root/clip['video']
        if sha(video) != clip['sha256']:
            raise ValueError('Source video checksum mismatch')
        times = np.arange(0., clip['duration_s']-.05, .25).tolist()
        # Cover the final partial sample interval too; packet v1 predates this
        # addition and receives an explicit endpoint audit without rewriting it.
        times.append(clip['duration_s']-.034)
        folder = output/clip['clip_id']
        views = sheet_views(video, times, folder/'images', clip['clip_id'])
        packet = dict(clip, video=str(video), contact_sheets=views,
                      reference_kind='astra_model_full_clip_blind_review', detector_proposals_supplied=False,
                      historical_labels_supplied=False, candidate_model_outputs_supplied=False,
                      gate_y_px=300, gate_x_extent=[125,420], lanes=[[125,190],[190,250],[250,308],[308,365],[365,420]],
                      crop_xyxy=list(ROI), source_sample_spacing_s=.25,
                      notes='Read panels left to right, top to bottom. Coordinates below are original pixels, not sheet coordinates.')
        (folder/'packet.json').write_text(json.dumps(packet,indent=2)+'\n')
        clips.append({'clip_id':clip['clip_id'],'packet':str((folder/'packet.json').resolve()),
                      'packet_sha256':sha(folder/'packet.json'),'source_video_sha256':clip['sha256']})
    manifest = {'dataset_id':'astra_blind_full_clip_v1','source_selection_manifest':str(source),
        'source_selection_sha256':sha(source),'source_manifest_sha256':original['source_manifest_sha256'],
        'reviewer_requested_model':'gpt-6.2-astra','review_surface':'Codex Astra reviewer',
        'authorization':'User requested direct verification with Astra quota, without human review.',
        'reference_kind':'model_reference_not_human_gold','session_independent':False,'clips':clips}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','frames'])
    p.add_argument('--source',type=Path,default=Path('traffic_analysis/traffic_review_data/blind_validation_v1/manifest.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--packet',type=Path)
    p.add_argument('--times',type=float,nargs='+')
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':
        result=prepare(a.source,a.output)
        print(json.dumps({'dataset':result['dataset_id'],'clips':[c['clip_id'] for c in result['clips']]}))
    else:
        if not a.packet or not a.times:p.error('frames requires --packet and --times')
        packet=json.loads(a.packet.read_text())
        result=sheet_views(Path(packet['video']),a.times,a.output,packet['clip_id'],full=a.full)
        (a.output/'frames.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps([{'path':x['path'],'times':[p['clip_time_s'] for p in x['frames']]} for x in result]))
