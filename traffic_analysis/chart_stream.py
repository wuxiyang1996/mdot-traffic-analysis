"""Resolve CHART map cameras and save a bounded, contiguous HLS sample."""
import argparse
import hashlib
import json
import logging
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

CATALOG = 'https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do'


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_chart_curl(url, command, timeout):
    """Log only the public host, request stage and transport result on fetch failures."""
    try:
        return subprocess.check_output(command, timeout=timeout, stderr=subprocess.PIPE)
    except (subprocess.SubprocessError, OSError) as exc:
        target = urlsplit(url)
        if url == CATALOG:
            stage = 'camera catalog'
        elif target.path.endswith('/playlist.m3u8'):
            stage = 'master playlist'
        elif target.path.endswith('.m3u8'):
            stage = 'media playlist'
        else:
            stage = 'media segment'
        if isinstance(exc, subprocess.CalledProcessError):
            reason = f'curl {exc.returncode}'
            stderr = exc.stderr or b''
            if exc.returncode == 35 and b'wrong version number' in stderr.lower():
                reason += ' (TLS wrong version number)'
            if exc.returncode == 22:
                http = re.search(rb'returned error: (\d{3})', stderr)
                if http:
                    reason += ' (HTTP ' + http[1].decode() + ')'
        elif isinstance(exc, subprocess.TimeoutExpired):
            reason = 'transport deadline exceeded'
        else:
            reason = f'OS error {exc.errno}'
        logging.warning('CHART %s at %s failed: %s', stage, target.hostname, reason)
        raise


def fetch(url, max_time=15, retry_max_time=20):
    return run_chart_curl(url, ['curl', '--fail', '--silent', '--show-error', '--location',
                                '--connect-timeout', '5', '--max-time', str(max_time),
                                '--retry', '2', '--retry-delay', '1', '--retry-max-time', str(retry_max_time), url],
                          timeout=max_time+retry_max_time+5)


def select_camera(cameras, query):
    exact = [c for c in cameras if query.casefold() in (c['id'].casefold(), c['name'].casefold())]
    matches = exact or [c for c in cameras if query.casefold() in c['description'].casefold()]
    if len(matches) != 1:
        raise ValueError(f'Expected one camera, found {len(matches)}; use --list or an exact ID')
    return matches[0]


def segments(body):
    sequence = duration = None
    discontinuity = False
    result = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith(('#EXT-X-KEY:', '#EXT-X-MAP:', '#EXT-X-BYTERANGE:')):
            raise ValueError('Only unencrypted MPEG-TS HLS segments are supported')
        if line.startswith('#EXT-X-MEDIA-SEQUENCE:'):
            sequence = int(line.split(':', 1)[1])
        elif line.startswith('#EXTINF:'):
            duration = float(line.split(':', 1)[1].split(',')[0])
        elif line == '#EXT-X-DISCONTINUITY':
            discontinuity = True
        elif line and not line.startswith('#') and sequence is not None and duration is not None:
            result.append((sequence, duration, line, discontinuity))
            sequence += 1
            duration = None
            discontinuity = False
    if not result:
        raise ValueError('No timed media segments in playlist')
    return result


def remux_and_inspect(source, output):
    import av
    with av.open(str(source)) as src, av.open(str(output), 'w') as dst:
        incoming = src.streams.video[0]
        outgoing = dst.add_stream_from_template(incoming)
        for packet in src.demux(incoming):
            if packet.dts is not None:
                packet.stream = outgoing
                dst.mux(packet)
    first = last = None
    count = 0
    with av.open(str(output)) as reader:
        stream = reader.streams.video[0]
        for frame in reader.decode(stream):
            if frame.pts is None:
                raise ValueError('Frame has no presentation timestamp')
            stamp = float(frame.pts * frame.time_base)
            if last is not None and stamp <= last:
                raise ValueError('Non-increasing frame presentation timestamp')
            if first is None:
                first = stamp
                frame.to_image().save(output.with_name('preview.jpg'))
            last = stamp
            count += 1
        if not count or stream.duration is None:
            raise ValueError('Empty or untimed video')
        return dict(width=stream.width, height=stream.height, frames=count,
                    duration_s=float(stream.duration * stream.time_base), first_pts_s=first,
                    last_pts_s=last, sha256=hashlib.sha256(output.read_bytes()).hexdigest())


def capture(camera, seconds, folder, catalog, on_segment=None):
    folder.mkdir(parents=True, exist_ok=False)
    receipt = dict(status='acquiring', camera=camera, started_utc=utc(), requested_seconds=seconds,
                   segments=[], camera_capture_wall_clock_verified=False,
                   clock_note='Host receipt times are not camera exposure times.')

    def save():
        (folder/'capture.json').write_text(json.dumps(receipt, indent=2)+'\n')

    save()
    try:
        (folder/'catalog.json').write_bytes(catalog)
        master = f"https://{camera['cctvIp']}/rtplive/{camera['id']}/playlist.m3u8"
        body = fetch(master)
        (folder/'master.m3u8').write_bytes(body)
        text = body.decode('utf-8-sig')
        if '#EXT-X-STREAM-INF:' in text:
            variant = urljoin(master, next(s.strip() for s in text.splitlines() if s.strip() and not s.startswith('#')))
        else:
            variant = master
        receipt.update(master_url=master, variant_url=variant)
        receipt['playlist_refreshes'] = []
        receipt['segment_refreshes'] = []
        last = None
        seen = set()
        duration = 0.0
        deadline = time.monotonic() + seconds + 45
        with (folder/'window.ts').open('wb') as stream:
            while duration + .02 < seconds:
                if time.monotonic() > deadline:
                    raise TimeoutError('HLS stream did not advance within the bounded acquisition')
                try:
                    playlist = fetch(variant)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    # Wowza can expire a chunklist session while the public
                    # camera master remains available. Resolve a fresh session,
                    # but retain last sequence so missing footage is rejected.
                    if len(receipt['playlist_refreshes']) >= 3:
                        raise
                    refreshed = fetch(master).decode('utf-8-sig')
                    previous_variant = variant
                    variant = (urljoin(master,next(s.strip() for s in refreshed.splitlines()
                               if s.strip() and not s.startswith('#')))
                               if '#EXT-X-STREAM-INF:' in refreshed else master)
                    receipt['playlist_refreshes'].append(dict(at_utc=utc(),previous=previous_variant,
                        replacement=variant,reason=type(error).__name__,after_sequence=last))
                    receipt['variant_url'] = variant
                    save()
                    playlist = fetch(variant)
                (folder/'last_playlist.m3u8').write_bytes(playlist)
                available = segments(playlist.decode('utf-8-sig'))
                pending = available[-1:] if last is None else [s for s in available if s[0] > last]
                for seq, dur, uri, discontinuity in pending:
                    if last is not None and (seq != last + 1 or discontinuity):
                        raise ValueError('Segment gap or discontinuity: acquisition rejected')
                    try:
                        data = fetch(urljoin(variant, uri),max_time=5,retry_max_time=6)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                        # Recover a stale/blocked media session only when the
                        # exact required sequence is still in the public list.
                        # A shorter segment timeout leaves time to recover it.
                        if len(receipt['segment_refreshes'])>=3:raise
                        refreshed=fetch(master).decode('utf-8-sig')
                        variant=(urljoin(master,next(s.strip() for s in refreshed.splitlines()
                                 if s.strip() and not s.startswith('#')))
                                 if '#EXT-X-STREAM-INF:' in refreshed else master)
                        refreshed_segments=segments(fetch(variant).decode('utf-8-sig'))
                        replacement=next((s for s in refreshed_segments if s[0]==seq),None)
                        if replacement is None or replacement[3]:
                            raise ValueError(f'Required segment {seq} unavailable after session refresh') from error
                        if abs(replacement[1]-dur)>.001:
                            raise ValueError('Segment duration changed after session refresh') from error
                        data=fetch(urljoin(variant,replacement[2]),max_time=5,retry_max_time=6)
                        receipt['segment_refreshes'].append(dict(at_utc=utc(),sequence=seq,reason=type(error).__name__))
                        receipt['variant_url']=variant
                    received_monotonic = time.perf_counter()
                    sha = hashlib.sha256(data).hexdigest()
                    if not data or data[0] != 0x47 or sha in seen:
                        raise ValueError('Invalid or repeated MPEG-TS segment')
                    stream.write(data)
                    seen.add(sha)
                    last = seq
                    duration += dur
                    receipt['segments'].append(dict(sequence=seq, duration_s=dur, sha256=sha,
                                                    received_utc=utc(), bytes=len(data)))
                    save()
                    if on_segment is not None:
                        on_segment(dict(camera_id=camera['id'],sequence=seq,duration_s=dur,
                                        data=data,received_monotonic=received_monotonic,
                                        received_utc=receipt['segments'][-1]['received_utc']))
                    print(json.dumps(dict(acquired_seconds=duration, segments=len(seen))), flush=True)
                    if duration + .02 >= seconds:
                        break
                if duration + .02 < seconds:
                    time.sleep(1)
        metadata = remux_and_inspect(folder/'window.ts', folder/'window.mp4')
        receipt.update(status='captured', completed_utc=utc(), video='window.mp4', video_metadata=metadata)
    except BaseException as error:
        receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise
    save()
    print(json.dumps(receipt['video_metadata']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera', default='403028', help='Camera catalog ID, exact name, or unique description substring')
    p.add_argument('--list', action='store_true')
    p.add_argument('--search', default='')
    p.add_argument('--seconds', type=float, default=20)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    catalog = fetch(CATALOG)
    cameras = json.loads(catalog)['data']
    if a.list:
        for c in cameras:
            if a.search.casefold() in (c['id']+' '+c['name']+' '+c['description']).casefold():
                print(f"{c['id']}\t{c['description']}\t{c['commMode']} / {c['opStatus']}")
        return
    if not a.output or not 5 <= a.seconds <= 240:
        p.error('Capture requires --output (a new directory) and --seconds between 5 and 240')
    capture(select_camera(cameras, a.camera), a.seconds, a.output, catalog)


if __name__ == '__main__':
    main()
