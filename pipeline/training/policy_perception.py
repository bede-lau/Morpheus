"""Turn a calibrated frame and perception's selected surface into a policy Target."""
import numpy as np

from .policy_interface import Target
from .semantic_perception import SUPPORT_CLEARANCE, _depth_support, discover_candidates, point_image


def without_hand(points, tool, yaw, rig, margin=.022):
    """Drop points on the robot's own hand, known from its command."""
    if not len(points):
        return points
    d = points-np.asarray(tool)
    c,s = np.cos(yaw),np.sin(yaw)
    p = np.stack((c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1],d[:,2]),axis=1)
    boxes = rig.hand(tool,yaw)
    low = np.min([np.subtract(b,h) for b,h in boxes],axis=0)-margin
    high = np.max([np.add(b,h) for b,h in boxes],axis=0)+margin
    own = np.all((p>low)&(p<high),axis=1)
    for center,axes,half in rig.arm(tool,yaw):
        own |= np.all(np.abs((points-center)@axes)<half+margin,axis=1)
    return points[~own]


def make_target(cloud, position, depth, calibration, rig, tool, yaw=0.):
    """``cloud`` is perception's (points, support) for the selected object."""
    points,support = cloud
    image = point_image(depth,calibration)
    data = _depth_support(depth,image,calibration)
    if data is None:
        empty = np.empty((0,3))
        return Target(np.asarray(points),float(support),tuple(map(float,position)),empty,empty)
    valid,level,_ = data
    raised = image[valid&(image[...,2]>level+SUPPORT_CLEARANCE)]
    raised = without_hand(raised,tool,yaw,rig)
    keys = {p.tobytes() for p in np.round(points,6)}
    clutter = np.array([p for p in raised if np.round(p,6).tobytes() not in keys]).reshape(-1,3)
    # The rim of the selected surface can fall just outside its component.
    if len(clutter):
        near = np.zeros(len(clutter),bool)
        sample = np.asarray(points)[::max(1,len(points)//600)]
        for start in range(0,len(clutter),2000):
            block = clutter[start:start+2000]
            near[start:start+2000] = np.min(np.sum((block[:,None]-sample[None])**2,axis=2),axis=1)<.006**2
        clutter = clutter[~near]
    surface = image[valid&(np.abs(image[...,2]-level)<SUPPORT_CLEARANCE)]
    return Target(np.asarray(points),float(support),tuple(map(float,position)),clutter,surface[::7])


def clusters(rgb, depth, calibration, rig, tool, yaw):
    """Depth components on the surface, excluding the hand."""
    found = []
    for c in discover_candidates(rgb,depth,calibration):
        points = without_hand(c.grasp_cloud[0],tool,yaw,rig)
        if len(points)>=.6*len(c.grasp_cloud[0]) and len(points)>=24 and points[:,2].min()<c.grasp_cloud[1]+.045:
            found.append((c,points))
    return found


def _against(points, depth, calibration, margin):
    """Along the camera's own rays: which remembered points it now sees at all, sees past, or finds covered."""
    t = np.asarray(calibration["T_mount_camera"]).reshape(4,4)
    local = (np.asarray(points)-t[:3,3])@t[:3,:3]
    z = np.maximum(local[:,2],1e-6)
    u = np.rint(local[:,0]*calibration["fx"]/z+calibration["cx"]).astype(int)
    v = np.rint(local[:,1]*calibration["fy"]/z+calibration["cy"]).astype(int)
    inside = (u>=0)&(v>=0)&(u<depth.shape[1])&(v<depth.shape[0])
    seen = np.zeros(len(local))
    seen[inside] = depth[v[inside],u[inside]]
    known = seen>0
    return known,known&(seen>z+margin),known&(seen<z-margin),(local,seen,z,t)


def seen_past(points, depth, calibration, margin=.010):
    """Boolean per remembered point: the camera now sees something behind it."""
    return _against(points,depth,calibration,margin)[1]


def visibility(points, depth, calibration, margin=.010):
    """Compare a remembered surface with a new depth image, along the camera's own rays.

    Returns the share still there, the share the camera now sees past, and the points covering the rest.
    Only seeing past a surface is evidence that it moved. Being covered is not.
    """
    known,gone,covered,(local,seen,z,t) = _against(points,depth,calibration,margin)
    cover = (local[covered]*(seen[covered]/z[covered])[:,None])@t[:3,:3].T+t[:3,3]
    return float(np.mean(known&~gone&~covered)),float(np.mean(gone)),cover
