"""Verify on-demand live-edge thumbnails with real CPU video decoding."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from camera_snapshots import CATALOG, CameraSnapshots, MAX_AGE_S, REFRESH_S, RETRY_S


def ts_segment(offset):
    output = io.BytesIO()
    with av.open(output, 'w', format='mpegts') as writer:
        stream = writer.add_stream('libx264', rate=8)
        stream.width, stream.height, stream.pix_fmt = 640, 480, 'yuv420p'
        stream.options = {'bf': '0'}
        for i in range(3):
            pixels = np.full((480, 640, 3), 30 + i * 65, np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
            frame.pts, frame.time_base = offset + i, Fraction(1, 8)
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    return output.getvalue()


class SnapshotsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segments = [ts_segment(0), ts_segment(8)]

    def setUp(self):
        self.now = 100.
        self.calls = Counter()
        self.roster = {'west': {'id': 'abcd'}, 'east': {'id': '84'}, 'off': {'id': '90', 'live_enabled': False}}
        self.hold = threading.Event()
        self.hold.set()
        self.media = self.segments[0]
        self.snapshots = CameraSnapshots(self.roster, fetch=self.fetch, clock=lambda: self.now)

    def fetch(self, url, limit):
        self.calls[url] += 1
        self.hold.wait(3)
        if url == CATALOG:
            rows = [{'id': 'abcd', 'cctvIp': 'host.sha.maryland.gov'},
                    {'id': '84', 'cctvIp': 'host.sha.maryland.gov'}]
            return json.dumps({'data': rows}).encode()
        if url.endswith('/playlist.m3u8'):
            return b'#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=200000\nmedia/index.m3u8'
        if url.endswith('/index.m3u8'):
            return b'#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:12\n#EXTINF:3,\nold.ts\n#EXTINF:3,\nnew.ts'
        if url.endswith('/new.ts'):
            return self.media
        raise AssertionError(f'Unexpected URL: {url}')

    def wait(self, key):
        begin = time.monotonic()
        while time.monotonic() - begin < 3:
            data, meta = self.snapshots.get(key)
            if not meta['refreshing']:
                return data, meta
            time.sleep(.005)
        self.fail('Refresh did not finish')

    def test_multiple_requests_share_work_and_catalog_latest_frame_is_decoded(self):
        self.hold.clear()
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(self.snapshots.get, ['west', 'east'] * 8))
            self.assertTrue(all(data is None and meta['status'] == 'loading' for data, meta in results))
        finally:
            self.hold.set()
        for key in ('west', 'east'):
            jpeg, meta = self.wait(key)
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(image.shape, (360, 480))
            self.assertGreater(image.mean(), 140)
            self.assertEqual(meta['status'], 'ready')
            self.assertTrue(meta['received_at'])
            self.assertIsNone(meta['captured_at'])
            self.assertAlmostEqual(meta['source_pts_s'], .25)
        self.assertEqual(self.calls[CATALOG], 1)
        self.assertEqual(sum(self.calls.values()), 7)
        with self.assertRaises(KeyError):
            self.snapshots.get('off')
        with self.assertRaises(KeyError):
            self.snapshots.get('https://untrusted/anywhere')
        self.assertEqual(sum(self.calls.values()), 7)

    def test_repeated_segment_keeps_timestamp_and_expires_then_recovers(self):
        first, meta = self.wait('west')
        received = meta['received_at']
        self.now += REFRESH_S + 1
        cached, retry = self.wait('west')
        self.assertEqual(first, cached)
        self.assertEqual(retry['received_at'], received)
        self.assertEqual(retry['retry_after_s'], RETRY_S)
        calls = sum(self.calls.values())
        self.now += RETRY_S - 1
        self.snapshots.get('west')
        self.assertEqual(sum(self.calls.values()), calls)
        self.now = 100 + MAX_AGE_S
        stale, meta = self.wait('west')
        self.assertIsNone(stale)
        self.assertEqual(meta['status'], 'stale')
        self.assertEqual(meta['received_at'], received)
        self.media = self.segments[1]
        self.now += RETRY_S
        current, meta = self.wait('west')
        self.assertTrue(current)
        self.assertEqual(meta['status'], 'ready')
        self.assertGreater(meta['source_pts_s'], 1.)
        self.assertNotEqual(meta['received_at'], received)

    def test_failed_first_segment_without_image_backs_off(self):
        self.media = b'bad'
        data, meta = self.wait('east')
        self.assertIsNone(data)
        self.assertEqual(meta['status'], 'unavailable')
        self.assertIsNone(meta['received_at'])
        self.assertEqual(meta['retry_after_s'], RETRY_S)
        calls = sum(self.calls.values())
        for _ in range(20):
            self.snapshots.get('east')
        self.assertEqual(calls, sum(self.calls.values()))


if __name__ == '__main__':
    unittest.main()
