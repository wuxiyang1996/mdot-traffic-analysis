import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from .bridge_identity_review import retrieve, source_times


class BridgeEvidenceTest(unittest.TestCase):
    def test_anchor_times_survive_reversed_order_and_session_boundary(self):
        a={'session':'B','session_time_s':2.6};b={'session':'B','session_time_s':.1}
        times=source_times(a,b,3.)
        self.assertEqual([.1,2.6],[times[0],times[-1]])
        self.assertTrue(all(.1<t<2.6 for t in times[1:3]))
        times=source_times(dict(a,session_time_s=.1),dict(b,session_time_s=.2),.5)
        self.assertTrue(all(0<=t<.5 for t in times))
        with self.assertRaisesRegex(ValueError,'Cross-session'):
            source_times(a,dict(b,session='A'),3.)

    def test_crop_retains_both_own_time_anchor_bindings(self):
        class Source:
            events={'late':{'session':'B','session_time_s':3.,'target_xy':[300.,300.]},
                    'early':{'session':'B','session_time_s':1.,'target_xy':[200.,300.]}}
            session_durations={'B':5.}
            def frame(self,session,t):
                pixels=np.zeros((480,640,3),dtype=np.uint8)
                pixels[340:345,350:355]=(200,100,50)
                return pixels,{'source_id':str(t),'session_time_s':t,'clip_time_s':t}
        with tempfile.TemporaryDirectory() as tmp:
            frames=retrieve(Source(),{'event_a':'late','event_b':'early'},Path(tmp))
            self.assertEqual([['B'],[],[],['A']],[f['bound_event_names'] for f in frames])
            self.assertEqual([1.,3.],[frames[0]['session_time_s'],frames[-1]['session_time_s']])
            for frame in frames:
                pixels=cv2.imread(frame['path'])
                self.assertEqual((328,360,3),pixels.shape)
                # Independent source feature survives the original-region transform,
                # while only the two anchor frames carry target crosses.
                self.assertGreater(int(pixels[230,252,0]),150)
            self.assertGreater(int(cv2.imread(frames[0]['path'])[188,100,0]),150)
            self.assertLess(int(cv2.imread(frames[1]['path'])[188,100,0]),20)


if __name__=='__main__':unittest.main()
