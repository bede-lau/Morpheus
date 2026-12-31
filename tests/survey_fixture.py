"""Synthetic calibrated RGB-D exposures shared by room inspection tests."""

import numpy as np

from pipeline.training.angle_survey import _Capture


def exposure(t=0, pose=None, *, height=0.08, colour=0, gap=False):
    # One textured, horizontal rectangle observed from a known perspective.
    k = np.array([[140.0, 0, 79.5], [0, 140.0, 79.5], [0, 0, 1]])
    if pose is None:
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[2, 3] = 1.0
    pose = np.asarray(pose)
    y, x = np.indices((160, 160))
    rays = (
        np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T @ pose[:3, :3].T
    )
    eye = pose[:3, 3]
    visible = rays[:, :, 2] < -0.01
    z = (height - eye[2]) / np.minimum(rays[:, :, 2], -0.01)
    points = eye + rays * z[:, :, None]
    mask = visible & (np.abs(points[:, :, 0]) < 0.16) & (np.abs(points[:, :, 1]) < 0.14)
    if gap:
        mask.fill(False)
    rgb = np.full((160, 160, 3), 35, np.uint8)
    rgb[mask, 0] = (120 + points[:, :, 0][mask] * 150).astype(np.uint8)
    rgb[mask, 1] = 120 + colour + t
    depth = np.where(
        visible, np.where(mask, z, -eye[2] / np.minimum(rays[:, :, 2], -0.01)), 0
    )
    return {
        "stamp": t,
        "rgb": rgb,
        "depth": depth.astype(np.float32),
        "intrinsics": k,
        "world_from_camera": pose,
    }


def source():
    frame = exposure()
    (det,) = _Capture(frame).rows
    return {
        "stamp": 0,
        "detections": [{**det, "id": 12, "depth_proposal": True}],
    }, frame
