"""Follow one CHART HLS media playlist, keeping its newest complete segment."""
from collections import deque
import hashlib
import math
import subprocess
import threading
import time
from urllib.parse import urljoin

from ..chart_stream import fetch, segments, utc


class LiveSource:
    def __init__(self, camera, stop_event):
        self.camera_id = camera['id']
        self._master = f"https://{camera['cctvIp']}/rtplive/{self.camera_id}/playlist.m3u8"
        self._stop = stop_event
        self._closed = threading.Event()
        self._wake = threading.Event()
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, name=f'hls-{self.camera_id}', daemon=True)
        self._pending = None
        self._wanted = True  # Prime one live-edge segment at startup.
        self._skipped = 0
        self._state = 'starting'
        self._started = time.monotonic()
        self._received = None
        self._received_at = None
        self._advanced = self._started
        self._duration = 5.0

        # The reader thread owns the playlist and its sequence cursor.
        self._variant = None
        self._sequence = None
        self._handled = False  # Current playlist sequence was downloaded or identified as a replay.
        self._rollback = None
        self._epoch = 0
        self._digests = deque(maxlen=16)
        self._break_before_next = False

    def start(self):
        self._thread.start()
        return self

    def _stopping(self):
        return self._closed.is_set() or self._stop.is_set()

    def _stalled(self, now):
        return now - self._advanced > max(15.0, 3 * self._duration)

    def status(self):
        with self._changed:
            return {'status': 'stalled' if self._stalled(time.monotonic()) else self._state,
                    'skipped_segments': self._skipped, 'last_received_at': self._received_at}

    def take(self, timeout=0):
        """Take a live-edge segment, or request its bytes asynchronously on a cache miss."""
        with self._changed:
            if self._pending is None and not self._wanted and not self._stopping():
                self._wanted = True
                self._wake.set()
            self._changed.wait_for(lambda: self._pending is not None or self._stopping(), timeout)
            if self._stopping():
                return None
            if self._pending is not None and self._stalled(time.monotonic()):
                self._pending = None
                self._skipped += 1
                self._break_before_next = True
            segment, self._pending = self._pending, None
            if segment is not None:
                self._wanted = False
            return segment

    def close(self):
        self._closed.set()
        self._wake.set()
        with self._changed:
            self._pending = None
            self._changed.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=11)

    def _read(self, url):
        if self._stopping():
            raise InterruptedError('HLS source stopped')
        # chart_stream.fetch also bounds the subprocess itself to 4 + 1 + 5 s.
        return fetch(url, max_time=4, retry_max_time=1)

    def _playlist(self):
        if self._variant is None:
            text = self._read(self._master).decode('utf-8-sig')
            if '#EXT-X-STREAM-INF:' not in text:
                self._variant = self._master
                return text
            variant = next((line.strip() for line in text.splitlines()
                            if line.strip() and not line.lstrip().startswith('#')), None)
            if not variant:
                raise ValueError('CHART master playlist has no variant')
            self._variant = urljoin(self._master, variant)
        return self._read(self._variant).decode('utf-8-sig')

    def _poll(self):
        sequence, duration, uri, marked = segments(self._playlist())[-1]
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid HLS duration')
        before = self._sequence
        rollback = before is not None and sequence < before
        if rollback and not marked:
            # A stale/cached playlist can briefly move backwards. Confirm forward
            # progress in the new sequence range before treating it as an epoch.
            if self._rollback is None or sequence <= self._rollback:
                self._rollback = sequence
                return
        if not rollback:
            self._rollback = None
        advanced = sequence != before
        if not advanced and (self._handled or self._stalled(time.monotonic())):
            # An advertised URI can freeze before the worker requests its bytes.
            # Downloading it late would falsely give old footage a fresh receipt.
            return

        with self._changed:
            wanted = self._wanted or rollback  # Verify an apparent stream restart against recent bytes.
        if not advanced and not wanted:
            return
        digest = None
        if wanted:
            data = self._read(urljoin(self._variant, uri))
            if not data or data[0] != 0x47:
                raise ValueError('Expected an MPEG-TS segment')
            digest = hashlib.sha256(data).digest()
            if rollback and digest in self._digests:
                self._rollback = sequence
                return
        if rollback:
            self._epoch += 1
            gap = sequence - self._rollback if self._rollback is not None else 0
            self._rollback = None
        else:
            gap = 0 if before is None or not advanced else sequence - before - 1
        if advanced and before is not None and not self._handled:
            gap += 1  # The prior advertised URI was superseded before its body was needed.
        self._sequence = sequence
        self._handled = digest is not None
        with self._changed:
            if self._stopping():
                return
            self._skipped += max(0, gap)
            self._break_before_next |= marked or gap > 0
            if digest is None:
                if self._pending is not None:
                    self._pending = None
                    self._skipped += 1
                    self._break_before_next = True
                self._advanced, self._duration = time.monotonic(), duration
                self._state = 'following_playlist'
                return
            if digest in self._digests:
                # A new media sequence carrying old bytes must not yield new vehicles.
                self._skipped += 1
                self._break_before_next = True
                return
            self._digests.append(digest)
            overwritten = self._pending is not None
            if overwritten:
                self._skipped += 1
            now, received_at = time.monotonic(), utc()
            self._pending = {
                'camera_id': self.camera_id, 'sequence': sequence, 'epoch': self._epoch,
                'duration_s': duration, 'data': data, 'received_monotonic': now,
                'received_utc': received_at,
                'discontinuity': before is None or marked or rollback or gap > 0 or
                                 overwritten or self._break_before_next,
            }
            self._received, self._received_at, self._duration = now, received_at, duration
            self._advanced = now
            self._state = 'receiving'
            self._break_before_next = False
            self._changed.notify_all()

    def _run(self):
        backoff = 1
        next_refresh = self._started
        try:
            while not self._stopping():
                try:
                    now = time.monotonic()
                    if self._stalled(now) and now >= next_refresh:
                        self._variant = None
                        next_refresh = now + 15
                    self._wake.clear()
                    self._poll()
                    delay = max(.5, min(3.0, self._duration / 2))
                    backoff = 1
                except (OSError, ValueError, subprocess.SubprocessError):
                    if self._stopping():
                        break
                    with self._changed:
                        self._state = 'reconnecting'
                    self._variant = None
                    delay = backoff
                    backoff = min(backoff * 2, 10)
                self._wake.wait(delay)
        finally:
            with self._changed:
                self._changed.notify_all()
