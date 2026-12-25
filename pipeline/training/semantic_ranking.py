"""Pick the requested object with one calibrated score per visible depth proposal.

The camera draws objects in flat colour, so their shape shows only in depth. Each proposal is therefore shaded from its
own depth before SigLIP2 sees it. The request is scored against a list of rival names for the same crop, and scores are
centred on what this camera's crops look like in general. ``semantic_ranking.json`` holds that centre, a few weights and
the thresholds. ``scripts/calibrate-recognition.py`` fits them on development objects.
"""
from base64 import b64decode
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

CALIBRATION = Path(__file__).with_name("semantic_ranking.json")
RIVALS = Path(__file__).with_name("semantic_rivals.txt")
LIGHT = np.array([-.4,-.5,-1.])/np.linalg.norm([-.4,-.5,-1.])
MAX_STEP = .012         # m between neighbouring pixels of one surface
SCALE = 1.25            # crop side over the proposal's longer side
GREY = 128
CLIP = 6.
ALONE = 0.              # the lead of an object with nothing beside it: no evidence either way
TEMPLATES = ("{}","a photo of a {}.","a close-up photo of a {}.","a small {} on a tabletop.")


@lru_cache(maxsize=1)
def calibration():
    data = CALIBRATION.read_bytes()
    values = json.loads(data)
    centre = np.frombuffer(b64decode(values["centre"]),dtype="<f2").astype(float)
    return dict(values,centre=centre,digest=sha256(data+RIVALS.read_bytes()).hexdigest()[:16])


@lru_cache(maxsize=1)
def rivals():
    lines = RIVALS.read_text(encoding="ascii").splitlines()
    return tuple(line for line in lines if line and not line.startswith("#"))


def _pixels(candidate, camera):
    transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    x,y,z = ((candidate.grasp_cloud[0]-transform[:3,3])@transform[:3,:3]).T
    return (np.rint(y/z*camera["fy"]+camera["cy"]).astype(int),np.rint(x/z*camera["fx"]+camera["cx"]).astype(int))


def _brightness(depth, mask, camera):
    """Lambert shading of the masked surface from its depth, between 0 and 1. Pixels without a normal get .8."""
    v,u = np.indices(depth.shape)
    z = np.where(mask,depth,0.)
    x0,y0 = camera["origin"]
    points = np.stack(((u+x0-camera["cx"])*z/camera["fx"],(v+y0-camera["cy"])*z/camera["fy"],z),axis=-1)
    dx,dy = np.zeros_like(points),np.zeros_like(points)
    across = np.diff(points,axis=1)*(mask[:,1:]&mask[:,:-1]&(np.abs(np.diff(z,axis=1))<=MAX_STEP))[...,None]
    down = np.diff(points,axis=0)*(mask[1:]&mask[:-1]&(np.abs(np.diff(z,axis=0))<=MAX_STEP))[...,None]
    dx[:,:-1] += across
    dx[:,1:] += across
    dy[:-1] += down
    dy[1:] += down
    normals = np.cross(dy,dx)
    length = np.linalg.norm(normals,axis=-1)
    good = mask&(length>0.)
    shade = np.full(depth.shape,.8)
    shade[good] = np.clip((normals[good]/length[good,None])@LIGHT,0.,1.)
    return shade


def views(candidate, rgb, depth, camera):
    """The shaded object in its surroundings, and the same object alone on grey."""
    ys,xs = _pixels(candidate,camera)
    height,width = depth.shape
    side = int(min(height,width,round(SCALE*(max(np.ptp(ys),np.ptp(xs))+1)+4)))
    top = int(np.clip(round((ys.min()+ys.max())/2-side/2),0,height-side))
    left = int(np.clip(round((xs.min()+xs.max())/2-side/2),0,width-side))
    window = np.s_[top:top+side,left:left+side]
    mask = np.zeros((side,side),dtype=bool)
    inside = (ys>=top)&(ys<top+side)&(xs>=left)&(xs<left+side)
    mask[ys[inside]-top,xs[inside]-left] = True
    lit = rgb[window]*(.35+.75*_brightness(depth[window],mask,dict(camera,origin=(left,top))))[...,None]
    lit = np.clip(np.rint(lit),0,255).astype(np.uint8)
    context,alone = rgb[window].copy(),np.full((side,side,3),GREY,np.uint8)
    context[mask] = alone[mask] = lit[mask]
    return context,alone
