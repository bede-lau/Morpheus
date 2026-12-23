"""Antipodal grasp hypotheses from the selected depth component."""
import math

import numpy as np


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
