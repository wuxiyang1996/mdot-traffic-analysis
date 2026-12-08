import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from .evidence import SourceStore
from .timeline import TimelineEvidence
from .transport import MeteredClient

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'traffic_analysis/traffic_review_data'


class TimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=SourceStore(DATA)
        cls.cases=json.loads((DATA/'short_v3/inputs.json').read_text())['cases']

    def test_twelve_real_frames_keep_source_clocks_at_file_boundary(self):
        case=next(c for c in self.cases if len({f['clip_id'] for f in c.get('frame_sources',[])})>1)
        with tempfile.TemporaryDirectory() as temp:
            e=TimelineEvidence(self.store,case['event_id'],temp,case)
            e.timeline()
            panels=[p for key in e.visible for p in e.items[key]['panels']]
            self.assertEqual(len(e.paths()),4)
            self.assertEqual(len({p['source_id'] for p in panels}),12)
            self.assertEqual([p['session_time_s'] for p in panels],sorted(p['session_time_s'] for p in panels))
            self.assertGreater(len({p['clip_id'] for p in panels}),1)
            self.assertTrue(all(p['pts'] is not None for p in panels))
            self.assertEqual([e.items[key]['height'] for key in e.visible],[1440]*4)

    def test_end_of_session_window_does_not_invent_frames(self):
        case=next(c for c in self.cases if c['case_id']=='event_validity_B_027_-651')
        with tempfile.TemporaryDirectory() as temp:
            e=TimelineEvidence(self.store,case['event_id'],temp,case)
            e.timeline()
            times=[p['session_time_s'] for key in e.visible for p in e.items[key]['panels']]
            self.assertLess(max(times),self.store.session_durations['B'])
            self.assertEqual(len(set(times)),12)

    def test_short_manifest_preserves_legacy_prompts_and_excludes_references(self):
        old={c['prompt'] for c in json.loads((ROOT/'traffic_analysis/qwen_pilot/cases.json').read_text())}
        preserved=[c for c in self.cases if c['prompt_origin']=='unchanged_legacy_short_prompt']
        self.assertEqual(len(preserved),32)
        self.assertTrue(all(c['short_prompt'] in old for c in preserved))
        self.assertTrue(all(not any(k in c for k in ('reference_label','correct','review','reference_parent')) for c in self.cases))

    def test_each_pair_anchor_uses_its_own_event_time_and_position(self):
        case=next(c for c in self.cases if c['case_id']=='event_validity_B_016_-388')
        with tempfile.TemporaryDirectory() as temp:
            e=TimelineEvidence(self.store,case['event_id'],temp,case)
            alias=next(k for k,v in e.neighbour_aliases.items() if v['event_id']=='B:016:-384')
            e.pair_anchors(alias)
            anchors=[e.items[key] for key in e.visible if e.items[key]['bound_event_role']=='ANCHOR']
            self.assertEqual(len(anchors),2)
            self.assertEqual({a['bound_event_id'] for a in anchors},{'B:016:-384','B:016:-388'})
            for anchor in anchors:
                event=self.store.events[anchor['bound_event_id']]
                self.assertLess(abs(anchor['session_time_s']-event['session_time_s']),.04)
                self.assertEqual(anchor['marked_original_xy'],event['target_xy'])
            self.assertGreater(abs(anchors[1]['session_time_s']-anchors[0]['session_time_s']),2.)


class Response(io.BytesIO):
    status=200


class TransportTests(unittest.TestCase):
    def test_rate_limit_retry_counts_both_requests_without_recording_secret(self):
        client=MeteredClient(api_key='PRIVATE_TEST_KEY')
        error=urllib.error.HTTPError('http://local',429,'limited',{'Retry-After':'0'},io.BytesIO(b'limited'))
        with patch('urllib.request.urlopen',side_effect=[error,Response(b'{"ok": true}')]),patch('time.sleep'):
            self.assertEqual(client.post('/chat/completions',{'model':'test'}),{'ok':True})
        self.assertEqual([r['http_status'] for r in client.http_attempts],[429,200])
        self.assertNotIn('PRIVATE_TEST_KEY',json.dumps(client.http_attempts))

    def test_timeout_is_recorded_and_not_retried(self):
        client=MeteredClient()
        with patch('urllib.request.urlopen',side_effect=TimeoutError('timeout')):
            with self.assertRaises(TimeoutError): client.post('/chat/completions',{'model':'test'})
        self.assertEqual(len(client.http_attempts),1)
        self.assertEqual(client.http_attempts[0]['error_type'],'TimeoutError')


if __name__=='__main__': unittest.main()
