"""Verify a return in the calibrated aisle with fresh rear color and range."""
import numpy as np

from .vision_floor import FloorWatch


REAR_HALF_WIDTH = .36


class RearWatch:
    def __init__(self, plane):
        self.floor = FloorWatch(plane, rows=np.arange(-1.21,2.36,.02),
                                columns=2.02+(np.arange(72)-35.5)*.01)

    def check(self, pose, start, stop, depth, color, side_views, rays, *, start_x=2.02):
        low, high = stop-.27, start+.27
        # Hold steps at home can settle on either side of the nominal stop.
        if high < low or abs(start-stop)>2.4 or low < -1.22 or abs(start_x-2.02)>.11:
            return "unverified","The return leaves the measured aisle.",0.
        if (depth is None or color is None or len(side_views)!=2 or side_views[1].color is None
                or any(view.depth.shape!=depth.shape or np.array_equal(view.depth,depth) for view in side_views)
                or np.array_equal(side_views[0].depth,side_views[1].depth)):
            return "unverified","Wait for fresh images from the rear cameras.",0.
        colors = (color,color,side_views[1].color)
        views = [(pose,depth)]
        for view in side_views:
            shifted = dict(pose,eye=np.asarray(pose["eye"])+view.offset*np.asarray(pose["right"]))
            views.append((shifted,view.depth))
        if any(self.floor.range_below_floor(eye,image) for eye,image in views):
            return "range_drift","Rear depth readings fall below the kitchen floor. Waiting for fresh measurements.",0.
        plane = self.floor.plane
        for eye_pose,image in views:
            i,j = np.nonzero((image>=100)&(image<=5000))
            eye,vec = rays(eye_pose,i,j)
            points = eye+vec*image[i,j,None]*.001
            height = points[:,2]-points[:,:2]@plane[:2]-plane[2]
            x,y = points[:,:2].T
            hit = (y>=low)&(y<=high)&(abs(x-2.02)<=REAR_HALF_WIDTH)&(height>.055)
            if np.count_nonzero(hit)>=8:
                return "blocked","An object is in the return path.",0.
        center,left,right = [self.floor.sample(eye,image,range_map)
                             for (eye,range_map),image in zip(views,colors,strict=True)]
        route = (self.floor.y>=low)&(self.floor.y<=high)
        common = center.visible & right.visible
        support = (center.visible & (left.visible | right.visible))[route]
        coverage = float(support.mean(axis=1).min()) if support.size else 0.
        if coverage < .83 or np.lib.stride_tricks.sliding_window_view(~support,5,axis=1).all(-1).any():
            return "unverified","Part of the return path is hidden from the rear cameras.",coverage
        if (common&route[:,None]).sum()<200:
            return "unverified","Need an independent rear view of the floor.",coverage
        gain = np.median((center.rgb[common].sum(axis=1)+12)/(right.rgb[common].sum(axis=1)+12))
        different = np.abs(center.rgb-right.rgb*gain).mean(axis=2)>18*min(gain,1.)
        if self.floor.patches(common & different & route[:,None]).any():
            return "unverified","The rear cameras disagree about the floor.",coverage
        return "clear",None,coverage
