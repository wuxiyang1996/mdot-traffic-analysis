"""Exercise live-edge sequence tracking without depending on a network camera."""
import subprocess
import threading
import unittest
from unittest.mock import patch

from . import live_source


class LiveSourceTests(unittest.TestCase):
    def setUp(self):
        self.source = live_source.LiveSource({'id': 'camera', 'cctvIp': 'example.invalid'},
                                             threading.Event())

    def advance(self, seq, body=None, marked=False, demand=True):
        text = (f'#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:{seq}\n'
                + ('#EXT-X-DISCONTINUITY\n' if marked else '') + f'#EXTINF:5,\n{seq}.ts\n')
        body = body if body is not None else f'Gframe{seq}'.encode()
        if demand and self.source._pending is None:
            self.source.take()
        self.source._variant = 'https://example.invalid/stream.m3u8'
        with patch.object(self.source, '_playlist', return_value=text), \
             patch.object(self.source, '_read', return_value=body) as media:
            self.source._poll()
        return media

    def test_slow_consumer_follows_playlist_and_downloads_only_requested_edge(self):
        self.advance(40)
        first = self.source.take()
        self.advance(41, demand=False).assert_not_called()
        self.advance(42, demand=False, marked=True).assert_not_called()
        self.advance(43, demand=False).assert_not_called()
        self.advance(43, demand=False).assert_not_called()
        idle = self.source.status()
        self.assertEqual(idle['status'], 'following_playlist')
        self.assertEqual(idle['last_received_at'], first['received_utc'])
        self.assertEqual(idle['skipped_segments'], 2)
        self.assertIsNone(self.source.take(timeout=0))
        self.assertTrue(self.source._wake.is_set())
        self.advance(43).assert_called_once()
        fresh = self.source.take()
        self.assertEqual(fresh['sequence'], 43)
        self.assertTrue(fresh['discontinuity'])
        self.assertEqual(self.source.status()['skipped_segments'], 2)
        # A fresh consecutive URI held as metadata can still maintain continuity.
        self.advance(44, demand=False).assert_not_called()
        self.assertIsNone(self.source.take())
        self.advance(44)
        self.assertFalse(self.source.take()['discontinuity'])
        self.assertEqual(self.source.status()['skipped_segments'], 2)

    def test_frozen_metadata_is_not_freshened_by_repeated_polls_or_late_demand(self):
        self.advance(40)
        self.source.take()
        self.advance(41, demand=False)
        advanced = self.source._advanced
        with patch.object(live_source.time, 'monotonic', return_value=advanced + 20):
            self.advance(41, demand=False).assert_not_called()
            self.assertEqual(self.source.status()['status'], 'stalled')
            self.assertIsNone(self.source.take())
            self.advance(41).assert_not_called()
            self.assertIsNone(self.source.take())
            self.assertEqual(self.source.status()['status'], 'stalled')
            self.advance(42).assert_called_once()
            after = self.source.take()
            self.assertTrue(after['discontinuity'])
            self.assertEqual(after['sequence'], 42)
            self.assertEqual(self.source.status()['skipped_segments'], 1)

    def test_live_edge_keeps_one_slot_and_counts_sequence_gaps_once(self):
        self.advance(100)
        self.assertTrue(self.source.take()['discontinuity'])
        self.advance(101)
        self.assertFalse(self.source.take()['discontinuity'])
        self.advance(102)
        self.advance(105)
        self.advance(105).assert_not_called()
        latest = self.source.take()
        self.assertEqual(latest['sequence'], 105)
        self.assertTrue(latest['discontinuity'])
        self.assertEqual(self.source.status()['skipped_segments'], 3)  # 102 overwritten, 103–104 absent.
        self.assertIsNone(self.source.take())
        self.advance(106)
        self.assertFalse(self.source.take()['discontinuity'])

    def test_repeated_media_is_not_counted_and_unmarked_sequence_reset_is_confirmed(self):
        self.advance(90)
        self.source.take()
        self.advance(91, b'Gframe90')
        self.assertIsNone(self.source.take())
        self.advance(92)
        self.assertTrue(self.source.take()['discontinuity'])
        self.assertEqual(self.source.status()['skipped_segments'], 1)
        self.advance(4).assert_not_called()
        self.advance(93)  # A single cached older playlist must not restart tracking.
        self.assertEqual(self.source.take()['epoch'], 0)
        self.advance(7).assert_not_called()
        self.advance(8)
        first = self.source.take()
        self.assertTrue(first['discontinuity'])
        self.assertEqual(first['epoch'], 1)
        self.advance(9, marked=True)
        self.assertTrue(self.source.take()['discontinuity'])
        self.assertEqual(self.source.status()['skipped_segments'], 2)

    def test_stale_pending_media_discarded(self):
        self.advance(10)
        with patch.object(live_source.time, 'monotonic', return_value=self.source._received + 60):
            self.assertEqual(self.source.status()['status'], 'stalled')
            self.assertIsNone(self.source.take())
        self.advance(11)
        self.assertTrue(self.source.take()['discontinuity'])
        self.assertEqual(self.source.status()['skipped_segments'], 1)

    def test_session_expires_and_matches_next_sequence_after_reconnect(self):
        old = b'#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=4\nold.m3u8'
        new = old.replace(b'old', b'new')
        p1 = b'#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:87\n#EXTINF:5,\n87.ts'
        p2 = p1.replace(b'87', b'88')
        responses = iter((old, p1, b'Gsource87', subprocess.CalledProcessError(22, ['curl']),
                          new, p2, b'Gsource88'))
        urls, taken, states = [], [], []

        def fetch(url, **kwargs):
            urls.append(url)
            item = next(responses)
            if isinstance(item, Exception):
                raise item
            return item

        def tick(delay):
            segment = self.source.take()
            if segment:
                taken.append(segment)
                self.source.take()  # Register demand for the next sequence.
            states.append(self.source.status()['status'])
            if len(taken) == 2:
                self.source._stop.set()

        with patch.object(live_source, 'fetch', side_effect=fetch), \
             patch.object(self.source._wake, 'wait', side_effect=tick):
            self.source._run()
        self.assertEqual([s['sequence'] for s in taken], [87, 88])
        self.assertFalse(taken[1]['discontinuity'])
        self.assertEqual(states, ['receiving', 'reconnecting', 'receiving'])
        self.assertEqual(sum(url.endswith('/playlist.m3u8') for url in urls), 2)
        self.assertEqual(self.source.status()['skipped_segments'], 0)


if __name__ == '__main__':
    unittest.main()
