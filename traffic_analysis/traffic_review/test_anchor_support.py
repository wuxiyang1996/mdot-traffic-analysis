import unittest

import numpy as np

from .anchor_support import measure,supported


class AnchorSupportTest(unittest.TestCase):
    def test_box_covering_pavement_does_not_imply_mask_support(self):
        masks=np.zeros((1,20,20),dtype=np.uint8);masks[0,2:15,2:6]=1
        boxes=[{'box_pixels':[1,1,17,17]}]
        result=measure(boxes,masks,[12,8],[0,0,20,20],False)
        row={'conditions':{'full960':result}}
        self.assertTrue(supported(row,'full960','box',0))
        self.assertFalse(supported(row,'full960','mask',3))
        self.assertFalse(result['absence_proves_false_trigger'])

    def test_native_crop_offset_and_pixel_rounding(self):
        mask=np.zeros((1,8,10),dtype=np.uint8);mask[0,3,4]=1
        result=measure([{'box_pixels':[102,142,108,147]}],mask,[104.2,143.2],[100,140,110,148],False)
        self.assertEqual(result['target_pixel_xy'],[104,143])
        self.assertEqual(result['instances'][0]['mask_distance_px'],0)
        self.assertFalse(result['identity_verified'])
        with self.assertRaisesRegex(ValueError,'pixel grid'):
            measure([{'box_pixels':[102,142,108,147]}],np.zeros((1,16,20)),[104,143],[100,140,110,148],False)

    def test_boundary_and_empty_predictions_do_not_authorize_support(self):
        a=measure([{'box_pixels':[100,140,110,148]}],np.ones((1,8,10)),[104,143],[100,140,110,148],True)
        self.assertFalse(supported({'conditions':{'road960':a}},'road960','mask',3))
        b=measure([],np.zeros((0,8,10)),[104,143],[100,140,110,148],False)
        self.assertFalse(supported({'conditions':{'road960':b}},'road960','mask',3))
        self.assertFalse(supported({'error':'inference failed'},'road960','mask',3))


if __name__=='__main__':unittest.main()
