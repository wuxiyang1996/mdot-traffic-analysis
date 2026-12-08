"""Check counting identity, polygon hysteresis, source timing and speed exclusions."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .engine import CameraTracker, PTSTracker
from types import SimpleNamespace


class Tracks:
    def __init__(self):self.rows=[]
    def update(self, boxes):return np.asarray(self.rows)


class CountingTests(unittest.TestCase):
    def camera(self, kind='freeway', key='camera'):
        c=CameraTracker(dict(key=key,kind=kind,gate=dict(y=100,x=[0,200],direction=1),
                            polygon=[[50,50],[150,50],[150,150],[50,150]]),10)
        c.tracker=Tracks()
        return c

    def feed(self, camera, xy, index, folder):
        x,y=xy
        camera.tracker.rows=[[x-10,y-20,x+10,y,1,.9,2,0]]
        camera.update(dict(t_sec=index*.1,frame=index,image=np.zeros((200,200,3),np.uint8)),[],folder)

    def test_repeat_crossing_counts_same_id_once(self):
        c=self.camera()
        with TemporaryDirectory() as tmp:
            for i,y in enumerate([80,85,90,99,101,110,90,101]):self.feed(c,(100,y),i,Path(tmp))
        self.assertEqual(len(c.events),1)
        self.assertAlmostEqual(c.events[0]['t_sec'],.35)

    def test_source_gap_does_not_imply_crossing(self):
        c=self.camera()
        with TemporaryDirectory() as tmp:
            for i,y in [(0,80),(1,85),(2,90),(20,110)]:self.feed(c,(100,y),i,Path(tmp))
        self.assertEqual(c.events,[])

    def test_polygon_deadband_and_initial_occupancy(self):
        c=self.camera('intersection')
        with TemporaryDirectory() as tmp:
            for i,x in enumerate([40,44,48,51,54,80,40,54]):self.feed(c,(x,100),i,Path(tmp))
        self.assertEqual(len(c.events),1)
        occupied=self.camera('intersection')
        with TemporaryDirectory() as tmp:
            for i in range(5):self.feed(occupied,(100,100),i,Path(tmp))
        self.assertEqual(occupied.events,[])

    def test_camera_track_ids_are_isolated(self):
        a,b=self.camera(key='a'),self.camera(key='b')
        with TemporaryDirectory() as tmp:
            for c in (a,b):
                for i,y in enumerate([80,90,99,102]):self.feed(c,(100,y),i,Path(tmp))
        self.assertEqual((len(a.events),len(b.events)),(1,1))
        self.assertNotEqual(a.events[0]['event_id'],b.events[0]['event_id'])

    def test_projective_speed_uses_irregular_timestamps(self):
        c=self.camera()
        c.config['speed']=dict(method='projective_y',A=100,B=-10000,h=50,valid_y=[150,450],source='synthetic')
        times=np.array([0,.09,.21,.30,.43,.55,.69,.82,.95,1.1])
        meters=20+20*times
        ys=50-10000/(meters-100)
        c.histories[1]=[dict(t=float(t),x=100,y=float(y)) for t,y in zip(times,ys)]
        c.events=[dict(track_id=1,t_sec=.55,gate_x=100,detector_class='passenger_vehicle')]
        result=c.finalize()[0]
        self.assertEqual(result['speed_status'],'provisional')
        self.assertAlmostEqual(result['speed_mph'],20*2.2369362921,places=2)

    def test_later_rejected_trajectory_clears_prior_speed(self):
        c=self.camera()
        c.config['speed']=dict(method='projective_y',A=100,B=-10000,h=50,valid_y=[150,450],source='synthetic')
        times=np.linspace(0,1,11)
        c.histories[1]=[dict(t=float(t),x=100,y=float(50-10000/(20+20*t-100))) for t in times]
        c.events=[dict(track_id=1,t_sec=.55,gate_x=100,detector_class='passenger_vehicle')]
        self.assertIsNotNone(c.finalize()[0]['speed_mph'])
        c.histories[1].append(dict(t=2,x=100,y=300))
        result=c.finalize()[0]
        self.assertEqual(result['speed_status'],'gapped_or_short_trajectory')
        self.assertIsNone(result['speed_mph'])
        self.assertNotIn('speed_source',result)

    def test_pts_tracker_preserves_identity_and_expires_after_gap(self):
        tracker=PTSTracker()
        ids=[]
        for t in [0,.09,.21,.33,.45]:
            y=180+30*t
            rows=tracker.update(SimpleNamespace(data=np.array([[90,y-25,110,y,.9,2]])),t)
            ids.append(int(rows[0,4]))
        self.assertEqual(len(set(ids)),1)
        later=tracker.update(SimpleNamespace(data=np.array([[90,170,110,195,.9,2]])),1.2)
        self.assertNotEqual(int(later[0,4]),ids[0])


if __name__=='__main__':unittest.main()
