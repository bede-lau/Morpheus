"""Pixel and calibration checks for the semantic lift RGB-D stream."""

import numpy as np


_NORMAL_TOLERANCE = np.sin(np.deg2rad(.75))
_NEAR_AXIS = np.sin(np.deg2rad(18.))
_PLANAR_SUPPORT = .05
_MASK_DISAGREEMENT = .01


def _off_axis_planes(depth, calibration):
    stride = max(1, round(depth.shape[0] / 128))
    sample = depth[::stride, ::stride].astype(float)
    inverse = np.divide(1., sample, out=np.zeros_like(sample), where=sample > 0.)
    a, b, c, d = inverse[:-2, :-2], inverse[:-2, 2:], inverse[2:, :-2], inverse[2:, 2:]
    # Inverse optical depth is affine on a plane. Screen out discontinuities
    # and curved surfaces before using a patch as an orientation vote.
    tol = 2.e-6
    planar = ((np.minimum.reduce((a,b,c,d)) > 0.)
              & (np.abs(a+d-b-c) < tol)
              & (np.abs(a+b-2*inverse[:-2, 1:-1]) < tol)
              & (np.abs(a+c-2*inverse[1:-1, :-2]) < tol))
    y,x = np.nonzero(planar)
    if not x.size or len(x) < _PLANAR_SUPPORT * a.size:
        return False

    fx,fy,cx,cy = (calibration[key] for key in ("fx","fy","cx","cy"))
    # A patch with n·P=1 in camera XYZ (P=z K^-1 [u,v,1]) has
    # inverse depth n·K^-1 [u,v,1]. Recover n and rotate it into the mount.
    q = a[y,x]
    nx,ny = (b[y,x]-q)*fx/(2*stride),(c[y,x]-q)*fy/(2*stride)
    nz = q - nx*(x*stride-cx)/fx - ny*(y*stride-cy)/fy
    rotation = np.asarray(calibration["T_mount_camera"]).reshape(4,4)[:3,:3]
    normals = np.stack((nx,ny,nz),axis=1) @ rotation.T
    elevation = np.abs(normals[:,2]) / np.linalg.norm(normals,axis=1)
    horizontal = np.sqrt(np.maximum(0.,1.-elevation**2))
    for deviation in (horizontal, elevation):
        near_axis = deviation[deviation < _NEAR_AXIS]
        if (len(near_axis) >= _PLANAR_SUPPORT*a.size
                and np.mean(near_axis > _NORMAL_TOLERANCE) >= .8):
            return True
    return False


def integrity_reason(rgb, depth, calibration):
    """Return a reason to reject an observable exposure, or None."""
    valid = (np.isfinite(depth) & (depth >= calibration["depth_min"])
             & (depth <= calibration["depth_max"]))
    if not valid.any():
        return None

    color = np.any(rgb,axis=2)
    # No return at the top is normal when upper rays miss the scene.
    for available in (valid,color):
        if not (available[:,0].any() and available[:,-1].any() and available[-1].any()):
            return "RGB-D integrity: an outer border has no samples."
    if np.all(rgb == rgb[0,0]):
        return "RGB-D integrity: the color image is blank."
    if np.mean(valid != color) >= _MASK_DISAGREEMENT:
        return "RGB-D integrity: color and depth coverage disagree."
    if _off_axis_planes(np.where(valid,depth,0.),calibration):
        return "RGB-D integrity: depth surfaces disagree with camera calibration."
    return None
