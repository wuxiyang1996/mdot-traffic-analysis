"""Check native crop coordinates and that the pointed-to pixels stay visible."""
import unittest
import numpy as np

from .anchor_point_review import HEADER, crop_region, render


class PointViewTests(unittest.TestCase):
    def test_native_pixels_and_target_mapping(self):
        rng=np.random.default_rng(31);pixels=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        before=pixels.copy();target=[310.0,300.0];region=crop_region(pixels.shape,target)
        view=render(pixels,target,region,'CROP');x,y=round(target[0])-region[0],round(target[1])-region[1]
        np.testing.assert_array_equal(view[HEADER+y-2:HEADER+y+3,x-2:x+3],pixels[298:303,308:313])
        np.testing.assert_array_equal(view[HEADER:HEADER+50,:50],pixels[region[1]:region[1]+50,region[0]:region[0]+50])
        np.testing.assert_array_equal(pixels,before)

    def test_boundary_crop_stays_inside_source(self):
        self.assertEqual(crop_region((480,640,3),[0,0]),[0,0,160,160])
        self.assertEqual(crop_region((480,640,3),[639,479]),[480,320,640,480])
        with self.assertRaises(ValueError):crop_region((480,640,3),[640,480])

if __name__=='__main__':unittest.main()
