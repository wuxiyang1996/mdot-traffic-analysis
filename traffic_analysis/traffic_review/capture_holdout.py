"""Acquire a bounded public-camera window for a new, initially unviewed holdout."""
import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import av

from ..measure import CAMERA
from .prepare import digest


CATALOG='https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do'


def utc():return datetime.now(timezone.utc).isoformat()


def fetch(url):
    return subprocess.check_output(['curl','--fail','--silent','--show-error','--location',
                                    '--connect-timeout','5','--max-time','12',url],timeout=15)


def entries(text):
    sequence=None;duration=None;discontinuity=False;output=[]
    for line in text.splitlines():
        if line.startswith('#EXT-X-MEDIA-SEQUENCE:'):sequence=int(line.split(':',1)[1])
        elif line.startswith('#EXTINF:'):duration=float(line.split(':',1)[1].split(',')[0])
        elif line=='#EXT-X-DISCONTINUITY':discontinuity=True
        elif line and not line.startswith('#') and sequence is not None and duration is not None:
            output.append((sequence,duration,line,discontinuity))
            sequence+=1;duration=None;discontinuity=False
    if not output:raise ValueError('No timed source segments')
    return output


def remux(source,destination):
    with av.open(str(source)) as src, av.open(str(destination),'w') as dst:
        incoming=src.streams.video[0]
        outgoing=dst.add_stream_from_template(incoming)
        for packet in src.demux(incoming):
            if packet.dts is None:continue
            packet.stream=outgoing;dst.mux(packet)
    with av.open(str(destination)) as reader:
        stream=reader.streams.video[0];first=None;last=None;count=0
        for frame in reader.decode(stream):
            if frame.pts is None:raise ValueError('Decoded frame has no PTS')
            timestamp=frame.pts*frame.time_base
            if last is not None and timestamp<=last:raise ValueError('Non-increasing decoded source time')
            if first is None:first=timestamp
            last=timestamp;count+=1
        if not count or stream.duration is None:raise ValueError('Untimed or empty source video')
        return {'width':stream.width,'height':stream.height,'frames':count,
                'duration_s':float(stream.duration*stream.time_base),
                'first_pts_s':float(first),'last_pts_s':float(last),
                'sha256':digest(destination)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=180);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not 30<=a.seconds<=240:p.error('Use one bounded 30-240 second acquisition')
    if a.output.exists():raise ValueError('Preserve any prior acquisition; choose a fresh output')
    a.output.mkdir(parents=True)
    receipt={'started_utc':utc(),'camera_id':CAMERA,'requested_seconds':a.seconds,
             'status':'acquiring','frames_visually_inspected':False,'candidate_inference_performed':False,
             'camera_capture_wall_clock_verified':False,'segments':[],
             'clock_note':'Host receipt times are not asserted to be camera capture times.',
             'code_sha256':digest(Path(__file__))}
    destination=a.output/'capture.json'
    def save():destination.write_text(json.dumps(receipt,indent=2)+'\n')
    save()
    try:
        catalog=fetch(CATALOG);(a.output/'catalog.json').write_bytes(catalog)
        camera=next(c for c in json.loads(catalog)['data'] if c['id']==CAMERA)
        receipt['camera']=camera
        master=f"https://{camera['cctvIp']}/rtplive/{CAMERA}/playlist.m3u8"
        body=fetch(master);(a.output/'master.m3u8').write_bytes(body)
        variant=next(line for line in body.decode('utf-8-sig').splitlines() if line and not line.startswith('#'))
        variant=urljoin(master,variant);receipt.update(master_url=master,variant_url=variant)
        last=None;total=0.;started=time.monotonic();seen=set();source=a.output/'window.ts'
        with source.open('wb') as stream:
            while total+.02<a.seconds and time.monotonic()-started<a.seconds+45:
                playlist=fetch(variant);available=entries(playlist.decode('utf-8-sig'))
                selected=available[-1:] if last is None else [x for x in available if x[0]>last]
                for sequence,duration,uri,discontinuity in selected:
                    if last is not None and (sequence!=last+1 or discontinuity):raise ValueError('Source segment gap/discontinuity')
                    content=fetch(urljoin(variant,uri));sha=hashlib.sha256(content).hexdigest()
                    if not content or content[0]!=71 or sha in seen:raise ValueError('Invalid/repeated transport-stream segment')
                    stream.write(content);stream.flush();seen.add(sha);total+=duration;last=sequence
                    receipt['segments'].append({'sequence':sequence,'duration_s':duration,'sha256':sha,
                                                'received_utc':utc(),'bytes':len(content)})
                    save();print(json.dumps({'source_seconds':total,'segments':len(seen)}),flush=True)
                    if total+.02>=a.seconds:break
                if total+.02<a.seconds:time.sleep(1)
        if total+.02<a.seconds:raise TimeoutError('Acquisition ended before requested duration')
        video=a.output/'window.mp4';metadata=remux(source,video)
        receipt.update(status='captured_unviewed',completed_utc=utc(),source_seconds=total,
                       transport_sha256=digest(source),video=str(video),video_metadata=metadata)
    except BaseException as error:
        receipt.update(status='failed',error=f'{type(error).__name__}: {error}',failed_utc=utc());save();raise
    save();print(json.dumps({'status':receipt['status'],'video':str(video),'metadata':metadata}),flush=True)


if __name__=='__main__':main()
