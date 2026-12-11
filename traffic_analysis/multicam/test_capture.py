"""Recovery must keep the exact HLS sequence; missing video must remain a failure."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .. import chart_stream


class CaptureTests(unittest.TestCase):
    camera=dict(id='camera',cctvIp='example.invalid')
    metadata=dict(width=640,height=480,frames=50,duration_s=5)

    @staticmethod
    def playlist(sequence,uri):
        return f'#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:{sequence}\n#EXTINF:5,\n{uri}\n'.encode()

    def recover(self,replacement_sequence):
        responses=[b'#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nold.m3u8\n',
                   self.playlist(7,'old.ts'),subprocess.CalledProcessError(28,['curl']),
                   b'#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nnew.m3u8\n',
                   self.playlist(replacement_sequence,'new.ts'),b'\x47valid segment bytes']
        return responses

    def test_segment_session_recovers_same_sequence(self):
        callbacks=[]
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(chart_stream,'fetch',side_effect=self.recover(7)), \
             patch.object(chart_stream,'remux_and_inspect',return_value=self.metadata):
            out=Path(tmp)/'capture'
            chart_stream.capture(self.camera,5,out,b'{}',callbacks.append)
            receipt=json.loads((out/'capture.json').read_text())
        self.assertEqual(receipt['status'],'captured')
        self.assertEqual([s['sequence'] for s in receipt['segments']],[7])
        self.assertEqual([s['sequence'] for s in callbacks],[7])
        self.assertEqual(len(receipt['segment_refreshes']),1)

    def test_expired_required_segment_is_not_skipped(self):
        callbacks=[]
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(chart_stream,'fetch',side_effect=self.recover(8)):
            out=Path(tmp)/'capture'
            with self.assertRaisesRegex(ValueError,'Required segment 7 unavailable'):
                chart_stream.capture(self.camera,5,out,b'{}',callbacks.append)
            receipt=json.loads((out/'capture.json').read_text())
        self.assertEqual(receipt['status'],'failed')
        self.assertEqual(callbacks,[])

    def test_advancing_playlist_gap_preserves_partial_evidence(self):
        responses=[self.playlist(7,'7.ts'),self.playlist(7,'7.ts'),b'\x47first',self.playlist(9,'9.ts')]
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(chart_stream,'fetch',side_effect=responses),patch.object(chart_stream.time,'sleep'):
            out=Path(tmp)/'capture'
            with self.assertRaisesRegex(ValueError,'Segment gap'):
                chart_stream.capture(self.camera,10,out,b'{}')
            receipt=json.loads((out/'capture.json').read_text())
            preserved=(out/'window.ts').read_bytes()
        self.assertEqual(receipt['status'],'failed')
        self.assertEqual([s['sequence'] for s in receipt['segments']],[7])
        self.assertEqual(preserved,b'\x47first')

    def test_curl_failure_identifies_stage_and_tls_error_without_url_parameters(self):
        failure = subprocess.CalledProcessError(35, ['curl'], stderr=b'OpenSSL: wrong version number')
        with patch.object(subprocess, 'check_output', side_effect=failure), self.assertLogs(level='WARNING') as logs:
            with self.assertRaises(subprocess.CalledProcessError):
                chart_stream.fetch('https://media.maryland.gov/session/index.m3u8?token=private')
        self.assertIn('media playlist at media.maryland.gov failed: curl 35 (TLS wrong version number)', logs.output[0])
        self.assertNotIn('private', logs.output[0])


if __name__=='__main__':unittest.main()
