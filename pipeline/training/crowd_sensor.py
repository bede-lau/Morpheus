"""Class-independent obstacle detections from onboard optical range images."""
import math
import numpy as np

from .crossing_sensor import _PIXEL, _LEFT_RAY, _goal


def rays(depth, height, heading, pitch):
    """Level the image with known optical pitch and integrated body gyro."""
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    z = depth.astype(np.float32)*.001
    u = z*(c-s*_PIXEL[:,None])
    v = z*_LEFT_RAY
    h = height-z*(s+c*_PIXEL[:,None])
    f = math.cos(heading)*u - math.sin(heading)*v
    l = math.sin(heading)*u + math.cos(heading)*v
    return f, l, h


def forward_view(rgb, depth, height, heading):
    f,l,h = rays(depth,height,heading,24)
    raised = (depth>0) & (f>0) & (h>.07)
    goal = _goal(rgb,depth*.001,f,l,h,raised)
    return goal, f,l,h,raised


# Sparse connected components in a horizontal 5 cm grid. Join thin gaps
# between body parts without connecting overlapping objects at different depths.
_STEPS = tuple(i*64+j for i in range(-2,3) for j in range(-2,3) if 0<i*i+j*j<=5)


def clusters(x, y, h):
    if len(x)<14:
        return []
    cells = (np.floor(y*20).astype(int)+1)*64 + np.floor(x*20).astype(int)+32
    counts = np.bincount(cells)
    rest = set(np.flatnonzero(counts>=2).tolist())
    labels = np.zeros(len(counts),dtype=np.int32)
    n = 0
    while rest:
        n += 1
        stack = [rest.pop()]
        while stack:
            cell = stack.pop()
            labels[cell] = n
            for step in _STEPS:
                if cell+step in rest:
                    stack.append(cell+step)
                    rest.remove(cell+step)
    which = labels[cells]
    detections = []
    for group in np.flatnonzero(np.bincount(which)>=14):
        if group==0:
            continue
        mask = which==group
        low,high = np.percentile(np.stack([x[mask],y[mask],h[mask]]),[2,98],axis=1)
        span = high-low
        if high[2]<.155 or span[2]<.075 or max(span[:2])<.045:
            continue
        # A bare face underestimates width. Infer unobserved thickness only
        # for association. Raw occupied points independently veto a route.
        radius = float(np.clip(max(span[0],span[1])/2,.11,.26))
        cx = float((low[0]+high[0])*.5)
        cy = float((low[1]+high[1])*.5)
        if span[1]<.10:
            cy -= radius*.75
        if span[0]<.10 and abs(cx)>.10:
            cx += math.copysign(radius*.75,cx)
        detections.append((cx,cy,radius,float(high[2])))
    return sorted(detections, key=lambda d:-d[1])


def observe_movers(front, reference, flank, height, heading, sign):
    """Group raised surfaces in the usable aisle around the visible goal.

    x is positive left of the marker. y increases back toward the start.
    Search bounds reflect the measured galley, not the moving actor layout.
    """
    distance,lateral = reference
    def crop(f,l,h,valid):
        x,y = l-lateral, distance-f
        ok = valid & (h>.09) & (h<2.05) & (abs(x)<.505) & (y>.28) & (y<5)
        return x[ok],y[ok],h[ok]

    _,f,l,h,raised = front
    points = crop(f,l,h,raised)
    if flank is not None:
        sf,sl,sh = rays(flank,height,heading-sign*math.pi/2,48)
        side = crop(sf,sl,sh,(flank>0) & (sf>-.58) & (sf<.70))
        points = tuple(np.concatenate(pair) for pair in zip(points,side))
    return clusters(*points)
