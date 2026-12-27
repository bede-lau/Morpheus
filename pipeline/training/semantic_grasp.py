"""Antipodal grasp hypotheses from the selected depth component."""
import math
from types import SimpleNamespace

import numpy as np

from . import grasp_model
from .grasp_policy import LANDS, UNSEEN, GraspPolicy

END_GAP = .010          # between the palm and the near end of the object
MIDDLE = .45            # share of the visible height; a grip above the middle slides off what narrows toward the top


def antipodal_sites(points, support):
    points = np.asarray(points)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<24
            or not np.isfinite(points).all() or not np.isfinite(support)):
        return ()
    top = np.quantile(points[:,2],.97)
    if top<=support+.017:
        return ()
    center = np.median(points[:,:2],axis=0)
    _,axes = np.linalg.eigh(np.cov((points[:,:2]-center).T))
    short = axes[:,0]
    yaw0 = math.atan2(-short[0],short[1])
    candidates = []
    for fraction in (.48,.68,.33):
        z = max(support+.017,support+(top-support)*fraction)
        band = points[np.abs(points[:,2]-z)<.012,:2]-center
        if len(band)<20:
            continue
        for angle in (0.,math.pi/12,-math.pi/12,math.pi/6,-math.pi/6):
            for turn in (0.,math.pi):
                yaw = math.remainder(yaw0+angle+turn,2*math.pi)
                along = np.array((math.cos(yaw),math.sin(yaw)))
                across = np.array((-along[1],along[0]))
                x,y = band@along,band@across
                for site in (.50,.28,.72):
                    depth = np.quantile(x,site)
                    # Pads are centered 11 mm ahead of the wrist pivot. The palm
                    # starts 54 mm ahead; keep it outside the local depth band.
                    pivot = depth-.011
                    patch = np.abs(x-depth)<.026
                    if patch.sum()<16:
                        continue
                    lo,hi = np.quantile(y[patch],(.04,.96))
                    width = hi-lo
                    if not .014<width<.101:
                        continue
                    lateral = (lo+hi)/2
                    left,right = patch&(y<lo+.25*width),patch&(y>hi-.25*width)
                    if min(left.sum(),right.sum())<4:
                        continue
                    overlap = min(np.max(x[left]),np.max(x[right]))-max(np.min(x[left]),np.min(x[right]))
                    occluded = np.mean((x>=pivot+.049)&(np.abs(y-lateral)<.092))
                    score = (width-.6*min(overlap,.030)+.16*occluded
                             +.15*abs(depth-np.median(x))+.11*abs(z-(support+.52*(top-support)))
                             +.004*(1-math.cos(yaw)))
                    xy = center+pivot*along+lateral*across
                    candidates.append((float(score),(float(xy[0]),float(xy[1]),float(z),float(yaw))))
    sites = []
    ordered = sorted(candidates)
    if ordered:
        sites.append(ordered[0][1])
        different_height = next((p for _,p in ordered if abs(p[2]-sites[0][2])>=.008),None)
        if different_height is not None:
            sites.append(different_height)
    for _,candidate in ordered:
        if not any(np.linalg.norm(np.subtract(candidate[:3],s[:3]))<.019
                   and abs(math.remainder(candidate[3]-s[3],2*math.pi))<.40 for s in sites):
            sites.append(candidate)
        if len(sites)==3:
            break
    return tuple(sites)


def rests_on_palm(sites, target, rig):
    """Issue 30's check: would the palm come down on the visible object?"""
    if not len(sites):
        return np.zeros(0,bool)
    return GraspPolicy._touches_palm(SimpleNamespace(target=target,rig=rig),np.atleast_2d(np.array(sites,float))).astype(bool)


def beside_palm(target, rig, *, count=2):
    """Grips with the thin side between the fingers, taken near one end so that the palm goes down past the object.

    Every row passes the hand-shape checks of the grasp policy. Its scorer, when installed, only orders them."""
    points = target.points
    if len(points)<24:
        return ()
    top = float(np.quantile(points[:,2],.97))
    if top<=target.support+.017:
        return ()
    center = np.median(points[:,:2],axis=0)
    _,axes = np.linalg.eigh(np.cov((points[:,:2]-center).T))
    long = math.atan2(axes[1,1],axes[0,1])
    palm,pad = rig.boxes[0],rig.boxes[1]
    front = palm[0][0]+palm[1][0]
    reach = pad[0][0]-pad[1][0],pad[0][0]+pad[1][0]
    rows = []
    for turn in (0.,math.pi):
        for angle in (0.,math.pi/12,-math.pi/12,math.pi/6,-math.pi/6):
            yaw = math.remainder(long+turn+angle,2*math.pi)
            along = np.array((math.cos(yaw),math.sin(yaw)))
            across = np.array((-along[1],along[0]))
            x,y = (points[:,:2]-center)@along,(points[:,:2]-center)@across
            tool = np.quantile(x,.01)-END_GAP-front
            held = (x>tool+reach[0])&(x<tool+reach[1])
            if held.sum()<16:
                continue
            low,high = np.quantile(y[held],(.02,.98))
            if high-low>rig.opening-.010:
                continue
            for side in (-.010,0.,.010):            # the far face is unseen
                xy = center+tool*along+((low+high)/2+side)*across
                for share in (.33,.5):
                    rows.append((*xy,max(target.support+.017,target.support+share*(top-target.support)),yaw))
    rows = np.array(rows).reshape(-1,4)
    rows = rows[np.all((rows[:,:3]>=rig.low)&(rows[:,:3]<=rig.high),axis=1)]
    if len(rows):
        rows = rows[~rests_on_palm(rows,target,rig)]
    if len(rows):
        rows = rows[grasp_model.lands(rows,target,rig)<=LANDS]
    if len(rows):
        rows = rows[grasp_model.clear(rows,target,rig,margin=UNSEEN)]
    if not len(rows):
        return ()
    # Without the scorer: closest to the long side, and near the middle of the height.
    order = -np.abs(np.sin(rows[:,3]-long))-np.abs((rows[:,2]-target.support)/(top-target.support)-MIDDLE)
    try:
        order = .2*order+grasp_model.load().score(target,rows)
    except grasp_model.ModelMissing:
        pass
    chosen = []
    for i in np.argsort(-order,kind="stable"):
        if all(abs(math.remainder(rows[i][3]-c[3],2*math.pi))>.4 for c in chosen):
            chosen.append(tuple(map(float,rows[i])))
        if len(chosen)==count:
            break
    return tuple(chosen)
