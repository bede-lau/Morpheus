"""Directed planar grasp frames from the visible RGB-D component."""
import math

import numpy as np


METHOD = "directed_cloud_pca"
MIN_POINTS = 24
MIN_AXIS_RATIO = 1.5
MIN_AXIS_SKEW = .25
MAX_SPREAD_FACTOR = 1.5


def _cloud_frame(cloud):
    if cloud is None:
        return None,None,"missing_cloud"
    points,support = cloud
    points = np.asarray(points)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<MIN_POINTS:
        return None,None,"small_cloud"
    if not np.isfinite(points).all() or not np.isfinite(support):
        return None,None,"invalid_cloud"
    center = np.mean(points,axis=0)
    center[2] = support
    xy = points[:,:2]-center[:2]
    values,vectors = np.linalg.eigh(xy.T@xy/len(xy))
    if values[0]<=0. or not np.isfinite(values).all():
        return None,None,"degenerate_cloud"
    ratio = float(values[1]/values[0])
    if not math.isfinite(ratio):
        return None,None,"degenerate_cloud"
    if ratio<MIN_AXIS_RATIO:
        return None,ratio,"isotropic_cloud"
    axis = vectors[:,1]
    skew = np.mean(((xy@axis)/math.sqrt(values[1]))**3)
    if abs(skew)<MIN_AXIS_SKEW:
        return None,ratio,"ambiguous_axis_sign"
    if skew<0.:
        axis = -axis
    basis = np.array(((axis[0],-axis[1]),(axis[1],axis[0])))
    return (center,basis,np.sqrt(values)),ratio,None


def _grip_index(plan):
    if not plan or plan[0][0]!="move" or any(row[0] in ("move","align","follow") for row in plan[1:]):
        return None
    if not any(len(row)==8 and row[6]!=0. for row in plan):
        return None
    return next((i for i,row in enumerate(plan) if row[0]=="grip" and row[5]>.033),None)


def encode(plan, cloud, anchor):
    grip = _grip_index(plan)
    if grip is None or anchor is None:
        return None
    frame,_,_ = _cloud_frame(cloud)
    if frame is None:
        return None
    center,basis,spread = frame
    site = np.asarray(anchor)+np.sum([row[2:5] for row in plan[:grip+1]],axis=0)-center
    axis_yaw = math.atan2(basis[1,0],basis[0,0])
    yaw = plan[grip][6] if len(plan[grip])==8 else 0.
    return dict(method=METHOD,site=[*(basis.T@site[:2]).tolist(),float(site[2])],
                yaw=math.remainder(yaw-axis_yaw,2*math.pi),spread=spread.tolist())


def _numbers(values,length):
    return (isinstance(values,list) and len(values)==length
            and all(type(v) in (float,int) and abs(v)<=2. for v in values))


def adapt(plan, saved, cloud, anchor):
    evidence = dict(method=METHOD,yaw_delta_rad=None,axis_ratio=None,skip_reason=None,executed=False)
    grip = _grip_index(plan)
    if (grip is None or not isinstance(saved,dict) or saved.get("method")!=METHOD
            or not _numbers(saved.get("site"),3) or not _numbers(saved.get("spread"),2)
            or min(saved["spread"])<=0.
            or type(saved.get("yaw")) not in (float,int) or not -math.pi<=saved["yaw"]<=math.pi):
        return None,dict(evidence,skip_reason="invalid_grasp_frame")
    if anchor is None:
        return None,dict(evidence,skip_reason="no_live_lock")
    frame,ratio,reason = _cloud_frame(cloud)
    evidence["axis_ratio"] = ratio
    if frame is None:
        return None,dict(evidence,skip_reason=reason)
    center,basis,spread = frame
    if np.any(spread>MAX_SPREAD_FACTOR*np.asarray(saved["spread"])) or np.any(
            np.asarray(saved["spread"])>MAX_SPREAD_FACTOR*spread):
        return None,dict(evidence,skip_reason="inconsistent_cloud_spread")
    old_yaw = plan[grip][6] if len(plan[grip])==8 else 0.
    delta = math.remainder(math.atan2(basis[1,0],basis[0,0])+saved["yaw"]-old_yaw,2*math.pi)
    evidence["yaw_delta_rad"] = delta
    c,s = math.cos(delta),math.sin(delta)
    rotation = np.array(((c,-s),(s,c)))
    site = center+np.array([*(basis@np.asarray(saved["site"][:2])),saved["site"][2]])
    offsets = np.asarray([row[2:5] for row in plan],dtype=float)
    offsets[1:,:2] = offsets[1:,:2]@rotation.T
    offsets[0] = site-anchor-offsets[1:grip+1].sum(axis=0)
    if abs(delta)<1e-9 and np.allclose(offsets,[row[2:5] for row in plan],rtol=0.,atol=1e-9):
        return None,dict(evidence,skip_reason="unchanged_grasp")
    return [(row[0],row[1],*map(float,offset),row[5],
             math.remainder((row[6] if len(row)==8 else 0.)+delta,2*math.pi),row[-1])
            for row,offset in zip(plan,offsets)],evidence
