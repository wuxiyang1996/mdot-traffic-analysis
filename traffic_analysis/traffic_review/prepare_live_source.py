"""Build a separate source-only review ledger for a captured, pose-checked window."""
import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

from .. import measure
from .prepare import digest, read_csv, source_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,default=Path('traffic_analysis/traffic_review_data/live_holdout_v3'))
    a=p.parse_args();root=Path.cwd();folder=a.capture.resolve();base=folder/'baseline';data=folder/'review'
    if data.exists():raise ValueError('Preserve the frozen source dataset')
    receipt=json.loads((folder/'capture.json').read_text());pose=json.loads((folder/'pose_receipt.json').read_text())
    assert receipt['status']=='captured_unviewed' and pose['pose']['pose_status']=='ok'
    assert digest(folder/'window.mp4')==receipt['video_metadata']['sha256']==pose['source_video_sha256']
    inference=json.loads((base/'inference.json').read_text())
    assert len(inference['clips'])==1 and inference['clips'][0]['source_sha256']==receipt['video_metadata']['sha256']
    analysis=root/'traffic_analysis';manifest=folder/'video_index.csv';clips=read_csv(manifest)
    # Keep original scripts' CLI semantics, but route every generated artifact
    # into this acquisition. No archive result is overwritten.
    subprocess.run([sys.executable,str(analysis/'measure.py'),'--manifest',str(manifest),
                    '--detection-dir',str(base/'detections'),'--frame-dir',str(base/'frames'),'--output',str(base)],check=True)
    sys.path.insert(0,str(analysis))
    from motion import candidates_for_file, FIELDS
    from fuse import build, publish
    geometry=json.loads((analysis/'camera_403028/geometry.json').read_text(encoding='utf-8-sig'))
    motion=candidates_for_file(folder/'window.mp4',geometry,clip_id=clips[0]['clip_id'])
    measure.write_rows(base/'motion_crossings.csv',motion,FIELDS)
    fused=build(read_csv(base/'track_crossings.csv'),motion,clips,read_csv(base/'partial_track_classes.csv'))
    publish(fused,clips,base)
    subprocess.run([sys.executable,str(analysis/'speed.py'),'--results',str(base),
                    '--crossings',str(base/'crossings.csv'),'--skip-manual'],check=True)
    rebuilt,_=measure.track_session(clips,base/'detections',base/'frames',1)
    session=measure.session(clips[0]);tracks={}
    for track in rebuilt:
        tracks[f'{session}:{track.ident}']=[{'clip_id':h.clip,'frame_index':h.frame,'clip_time_s':round(h.local,6),
            'session_time_s':round(h.t,6),'box_pixels':[round(float(x),2) for x in h.box],
            'detector_score':round(h.score,5)} for h in track.hits]
    lookup={key:{(p['clip_id'],p['frame_index']):p for p in points} for key,points in tracks.items()}
    existing=read_csv(base/'crossing_tracks.csv.gz')
    for row in existing:
        point=lookup[f"{row['session']}:{row['track_id']}"][row['clip_id'],int(row['frame_index'])]
        assert point['box_pixels']==[float(row[k]) for k in ('x1','y1','x2','y2')]
        assert abs(point['session_time_s']-float(row['session_t_s']))<=.00011
    data.mkdir()
    bank=data/'track_bank.json.gz'
    encoded=json.dumps({'schema_version':1,'tracks':tracks,'tracker_sha256':digest(analysis/'measure.py')},sort_keys=True,separators=(',',':')).encode()
    bank.write_bytes(gzip.compress(encoded,mtime=0))
    bank_receipt={'path':str(bank.relative_to(root)),'sha256':digest(bank),'tracks':len(tracks),
                  'points':sum(map(len,tracks.values())),'matched_existing_points':len(existing),
                  'tracker_sha256':digest(analysis/'measure.py')}
    (data/'track_bank_receipt.json').write_text(json.dumps(bank_receipt,indent=2)+'\n')
    source,baseline,_=source_manifest(root,clip_index=manifest,results_dir=base,motion_file=base/'motion_crossings.csv',
                                      video_root=folder.relative_to(root))
    source['video_root']=str(folder.relative_to(root))
    source['artifacts']={key:{'path':str(path.relative_to(root)),'sha256':digest(path)} for key,path in
                         [('clip_index',manifest),('pose',base/'pose_checks.csv'),('speeds',base/'speeds.csv')]}
    source['acquisition_receipt_sha256']=digest(folder/'capture.json')
    (data/'source_events.json').write_text(json.dumps(source,indent=2)+'\n')
    (data/'baseline_events.json').write_text(json.dumps(baseline,indent=2)+'\n')
    from .evidence import SourceStore
    from .geometry import audit
    from .routing import route
    store=SourceStore(data);assert len(store.clips)==1 and len(store.events)==len(fused)
    report=audit(store,analysis/'camera_403028')
    (data/'geometry_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    queue=route(source,baseline,read_csv(base/'speeds.csv'),geometry['gate_edges_x'])
    (data/'review_queue.json').write_text(json.dumps(queue,indent=2)+'\n')
    summary={'source_events':len(fused),'motion_candidates':len(motion),'review_queue':queue['queued_events'],
             'already_definite_queued':queue['definite_events_queued'],'geometry_summary':report['summary'],
             'source_manifest_sha256':digest(data/'source_events.json'),'source_video_sha256':receipt['video_metadata']['sha256'],
             'reference_labels_loaded':False,'manual_vehicle_inspection':False,'source_data':str(data.relative_to(root)),
             'video_context_note':'Single separate acquisition. No previous/following source footage is borrowed from the archive.',
             'preparation_code_sha256':digest(Path(__file__))}
    (data/'preparation.json').write_text(json.dumps(summary,indent=2)+'\n')
    (data/'source').mkdir()
    for name in ('prepare_live_source.py','prepare.py','evidence.py','geometry.py','routing.py'):
        (data/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
