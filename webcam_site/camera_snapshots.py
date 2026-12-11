"""On-demand directory JPEGs from the newest complete CHART segment; no inference."""
from collections import deque
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import threading
import time
from urllib.parse import urljoin, urlsplit

import av
import cv2

from traffic_analysis.chart_stream import CATALOG, run_chart_curl, segments, utc


REFRESH_S = 20
MAX_AGE_S = 45
RETRY_S = 5


def read_chart(url, limit):
    # Only server-selected Maryland sources can be fetched by a directory request.
    target = urlsplit(url)
    if (target.scheme != 'https' or not (target.hostname or '').endswith('.maryland.gov')
            or target.username or target.password or target.port not in (None, 443)):
        raise ValueError('Invalid CHART source')
    return run_chart_curl(url, [
        'curl', '--fail', '--silent', '--show-error', '--proto', '=https', '--max-time', '5',
        '--connect-timeout', '3', '--max-filesize', str(limit), url,
    ], timeout=6)


def decode_jpeg(data):
    last = None
    with av.open(io.BytesIO(data), format='mpegts') as reader:
        stream = reader.streams.video[0]
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(reader.decode(stream)):
            if index >= 900 or frame.width * frame.height > 1920 * 1080:
                raise ValueError('Segment exceeds thumbnail decoding budget')
            last = frame
        if last is None:
            raise ValueError('No decoded video frame')
        width = min(last.width, 480)
        image = last.reformat(width=width, height=max(1, round(last.height * width / last.width)),
                              format='bgr24').to_ndarray()
        pts = float(last.pts * last.time_base) if last.pts is not None and last.time_base is not None else None
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 76])
    if not ok:
        raise ValueError('Failed to encode thumbnail')
    return jpeg.tobytes(), pts


@dataclass
class Snapshot:
    jpeg: bytes | None = None
    received_at: str | None = None
    received: float | None = None
    source_pts_s: float | None = None
    digests: deque = field(default_factory=lambda: deque(maxlen=8))
    refreshing: bool = False
    failure_delay_s: int = 0
    retry_at: float = 0.

    def retry_failed_refresh(self, now):
        self.failure_delay_s = min(REFRESH_S, max(RETRY_S, self.failure_delay_s * 2))
        self.retry_at = now + self.failure_delay_s


class CameraSnapshots:
    """One cached JPEG and at most one in-flight refresh per enabled camera."""

    def __init__(self, cameras, *, fetch=read_chart, clock=time.monotonic):
        self.ids = {key: c['id'] for key, c in cameras.items() if c.get('live_enabled', True)}
        self.cache = {key: Snapshot() for key in self.ids}
        self.lock = threading.Lock()
        self.fetch = fetch
        self.clock = clock
        self.catalog_lock = threading.Lock()
        self.masters = {}
        self.catalog_until = 0.

    def _master_url(self, key):
        with self.catalog_lock:
            now = self.clock()
            if now >= self.catalog_until:
                # Four simultaneous first requests share a single CHART catalog fetch.
                try:
                    rows = json.loads(self.fetch(CATALOG, 4 * 1024 * 1024))['data']
                    wanted = set(self.ids.values())
                    self.masters = {r['id']: f"https://{r['cctvIp']}/rtplive/{r['id']}/playlist.m3u8"
                                    for r in rows if r['id'] in wanted}
                except Exception:
                    self.catalog_until = self.clock() + RETRY_S
                    # A catalog outage need not stop an already resolved HLS host.
                    # Only reuse its address. The segment must still arrive fresh.
                    if self.ids[key] not in self.masters:
                        raise
                else:
                    self.catalog_until = self.clock() + 300
            return self.masters[self.ids[key]]

    def _segment(self, key):
        url = self._master_url(key)
        playlist = self.fetch(url, 128 * 1024).decode('utf-8-sig')
        if '#EXT-X-STREAM-INF:' in playlist:
            variant = next(line.strip() for line in playlist.splitlines()
                           if line.strip() and not line.lstrip().startswith('#'))
            url = urljoin(url, variant)
            playlist = self.fetch(url, 128 * 1024).decode('utf-8-sig')
        if '#EXT-X-ENDLIST' in playlist:
            raise ValueError('Closed playlist')
        _, duration, uri, _ = segments(playlist)[-1]
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid segment duration')
        data = self.fetch(urljoin(url, uri), 8 * 1024 * 1024)
        if not data or data[0] != 0x47:
            raise ValueError('Expected a transport stream')
        return data

    def _refresh(self, key):
        entry = self.cache[key]
        try:
            data = self._segment(key)
            received, received_at = self.clock(), utc()
            digest = hashlib.blake2b(data, digest_size=16).digest()
            with self.lock:
                if digest in entry.digests:
                    # New media sequence numbers can still contain replayed bytes.
                    raise ValueError('No new segment')
            jpeg, pts = decode_jpeg(data)
            with self.lock:
                entry.jpeg = jpeg
                entry.source_pts_s = pts
                entry.received, entry.received_at = received, received_at
                entry.digests.append(digest)
                entry.retry_at = received + REFRESH_S
                entry.failure_delay_s = 0
        except Exception:
            with self.lock:
                entry.retry_failed_refresh(self.clock())
        finally:
            with self.lock:
                entry.refreshing = False

    def get(self, key):
        """Return immediately; no background polling survives a completed refresh."""
        with self.lock:
            entry = self.cache[key]  # Unknown or disabled keys never trigger a fetch.
            now = self.clock()
            if now >= entry.retry_at and not entry.refreshing:
                entry.refreshing = True
                try:
                    threading.Thread(target=self._refresh, args=(key,), daemon=True).start()
                except RuntimeError:
                    entry.refreshing = False
                    entry.retry_failed_refresh(now)
            fresh = entry.jpeg is not None and now - entry.received < MAX_AGE_S
            if fresh:
                status = 'ready'
            elif entry.received_at is not None:
                status = 'stale'
            elif entry.failure_delay_s:
                status = 'unavailable'
            else:
                status = 'loading'
            metadata = dict(status=status, refreshing=entry.refreshing, received_at=entry.received_at,
                            captured_at=None, source_pts_s=entry.source_pts_s,
                            age_s=now - entry.received if entry.received is not None else None,
                            retry_after_s=2 if entry.refreshing else max(1, math.ceil(entry.retry_at - now)))
            return (entry.jpeg if fresh else None), metadata
