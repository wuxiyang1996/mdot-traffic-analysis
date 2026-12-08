import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from .recovery_candidates import retain
from .recovery_review import verified_answer
from .transport import MeteredClient


def peak(t,x,strength=.8,reasons=()):
    return {'clip_time_s':t,'gate_x':x,'motion_strength':strength,'rejection_reasons':list(reasons)}


class RecoveryTests(unittest.TestCase):
    def test_two_front_votes_need_consistent_observed_times(self):
        a={'label':'front_crossing','front_frame_id':'v5','front_session_time_s':10.}
        b={'label':'front_crossing','front_frame_id':'v6','front_session_time_s':10.1}
        self.assertEqual(verified_answer([a,b]),b)
        self.assertEqual(verified_answer([a,dict(b,front_session_time_s=None)])['label'],'unknown')
        self.assertEqual(verified_answer([a,dict(b,front_session_time_s=10.5)])['label'],'unknown')

    def test_initial_unknown_requires_two_subsequent_front_votes(self):
        unknown={'label':'unknown','front_frame_id':'none','front_session_time_s':None}
        front={'label':'front_crossing','front_frame_id':'v6','front_session_time_s':10.}
        self.assertEqual(verified_answer([unknown,front])['label'],'unknown')
        self.assertEqual(verified_answer([unknown,front,dict(front,front_frame_id='v7',front_session_time_s=10.1)])['label'],'front_crossing')

    def test_disagreeing_front_vote_stays_unresolved(self):
        front={'label':'front_crossing','front_frame_id':'v5','front_session_time_s':10.}
        reflection={'label':'reflection_or_background','front_frame_id':'none','front_session_time_s':None}
        self.assertEqual(verified_answer([front,reflection])['label'],'unknown')

    def test_later_left_neighbor_does_not_suppress_separate_right_candidate(self):
        points=[peak(17.4,352,.74),peak(17.65,326,.79)]
        self.assertEqual(len(retain(points)),1)
        self.assertEqual(len(retain(points,directional=True)),2)

    def test_advancing_peaks_and_simultaneous_lamp_blobs_still_suppress(self):
        points=[peak(1.,250,.8),peak(1.2,270,.7),peak(1.,260,.6)]
        self.assertEqual(len(retain(points,directional=True)),1)

    def test_relaxing_darkness_does_not_bypass_missing_motion_support(self):
        good=peak(1.,200,reasons=['gate_dark_fraction_below_0.025'])
        bad=peak(3.,300,reasons=['gate_dark_fraction_below_0.025','flank_response_below_0.045'])
        self.assertEqual(retain([good,bad],relax_body=True),[good])

    def test_http_failure_is_durably_recorded_without_payload_or_credentials(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'attempts.jsonl'
            client=MeteredClient(base_url='https://example.invalid/v1',api_key='private-secret',audit_file=path)
            error=urllib.error.HTTPError('https://example.invalid',500,'failure',{},io.BytesIO(b'server error'))
            with patch('urllib.request.urlopen',side_effect=error):
                with self.assertRaises(RuntimeError):client.post('/chat/completions',{'model':'model','sensitive_payload':'do not log'})
            logged=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['event'] for r in logged],['started','finished'])
            self.assertEqual(logged[0]['attempt_id'],logged[1]['attempt_id'])
            self.assertEqual(logged[1]['http_status'],500)
            self.assertNotIn('private-secret',path.read_text())
            self.assertNotIn('sensitive_payload',path.read_text())


if __name__=='__main__':unittest.main()
