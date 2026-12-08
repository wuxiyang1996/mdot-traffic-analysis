import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .component_type_review import retrieve


class ComponentViewsTests(unittest.TestCase):
    def evidence(self, directory, events):
        def frame(session, t):
            return np.zeros((480,640,3),dtype=np.uint8),{
                'session_time_s':t,'clip_time_s':t,'clip_id':'test','source_id':f'{session}:{t}',
                'pts':round(t*30),'time_base':[1,30],'video_sha256':'test-source'}
        return SimpleNamespace(store=SimpleNamespace(events=events,frame=frame),
                               items={},visible=[],trace=[],output=Path(directory))

    def test_every_group_member_keeps_its_own_target_time_and_position(self):
        events={f'e{i}':{'event_id':f'e{i}','session':'B','session_time_s':1+i*.2,
                         'target_xy':[200+i*20,300]} for i in range(3)}
        with tempfile.TemporaryDirectory() as directory:
            evidence=self.evidence(directory,events)
            retrieve(evidence,list(events))
            self.assertEqual(len(evidence.visible),4)
            anchors=[r for r in evidence.items.values() if r['bound_event_role']=='ANCHOR']
            self.assertEqual({r['bound_event_id'] for r in anchors},set(events))
            for row in anchors:
                original=events[row['bound_event_id']]
                self.assertEqual(row['bound_event_time_s'],original['session_time_s'])
                self.assertEqual(row['session_time_s'],original['session_time_s'])
                self.assertEqual(row['marked_original_xy'],original['target_xy'])
                self.assertTrue(Path(row['path']).exists())
            times=[evidence.items[k]['session_time_s'] for k in evidence.visible]
            self.assertEqual(times,sorted(times))

    def test_unrelated_session_or_unbounded_group_cannot_reuse_root_clock(self):
        for session,t in [('A',1.5),('B',5.)]:
            events={'a':{'event_id':'a','session':'B','session_time_s':1.,'target_xy':[200,300]},
                    'b':{'event_id':'b','session':session,'session_time_s':t,'target_xy':[230,300]}}
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):retrieve(self.evidence(directory,events),list(events))


if __name__=='__main__':unittest.main()
