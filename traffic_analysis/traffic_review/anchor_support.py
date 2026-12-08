"""Measure anchor support in predicted boxes and native-resolution masks."""
import math

import numpy as np


def measure(boxes,masks,target_xy,region,reject_boundary):
    left,top,right,bottom=region
    width,height=right-left,bottom-top
    if masks.shape!=(len(boxes),height,width):raise ValueError('Masks must use the input image pixel grid')
    x,y=[int(round(v)) for v in target_xy]
    if not (left<=x<right and top<=y<bottom):raise ValueError('Anchor outside source region')
    result=[]
    for i,(box,mask) in enumerate(zip(boxes,masks)):
        x1,y1,x2,y2=box['box_pixels']
        if x1>x2 or y1>y2:raise ValueError('Inverted box')
        boundary=reject_boundary and (x1<left+2 or y1<top+2 or x2>right-2 or y2>bottom-2)
        ys,xs=np.nonzero(mask)
        distance=float(np.sqrt(np.min((xs+left-x)**2+(ys+top-y)**2))) if len(xs) else None
        result.append(dict(box,mask_index=i,mask_pixels=int(len(xs)),crop_boundary_touch=bool(boundary),
            box_distance_px=math.hypot(max(x1-x,0,x-x2),max(y1-y,0,y-y2)),
            mask_distance_px=distance,mask_contains_anchor=bool(mask[y-top,x-left])))
    return {'target_pixel_xy':[x,y],'region_xyxy':list(region),'instances':result,
            'identity_verified':False,'absence_proves_false_trigger':False}


def supported(row,condition,footprint,radius):
    if footprint not in ('box','mask') or radius not in (0,3):raise ValueError('Unregistered support condition')
    if row.get('error'):return False
    return any(not b['crop_boundary_touch'] and b[footprint+'_distance_px'] is not None and
               b[footprint+'_distance_px']<=radius
               for b in row['conditions'][condition]['instances'])
