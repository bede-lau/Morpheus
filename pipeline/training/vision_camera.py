"""Fixed head RGB-D sensor using a software z-buffer (no window or GL context)."""
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import math

import mujoco as mj
import numpy as np

from . import discovery_backdrop
from .vision_perception import WORK_VOLUMES

kitchen_background = _DEFAULT_KITCHEN_BACKGROUND = discovery_backdrop.kitchen_background

WIDTH, HEIGHT = 160, 120
FOVY, NEAR, FAR, RATE = 70., .1, 4., 20
FX = FY = HEIGHT / (2 * math.tan(math.radians(FOVY / 2)))
CX, CY = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
_PITCH = math.radians(42.)
_MOUNT = np.array([[0., -math.sin(_PITCH), math.cos(_PITCH), .10],
                   [-1., 0., 0., 0.],
                   [0., -math.cos(_PITCH), -math.sin(_PITCH), .46],
                   [0., 0., 0., 1.]])
_MOUNT.setflags(write=False)
_PIXEL_RAYS = np.stack(np.broadcast_arrays((np.arange(WIDTH)[None,:]-CX)/FX,
                                           (np.arange(HEIGHT)[:,None]-CY)/FY,
                                           np.ones((HEIGHT,WIDTH))),axis=-1)
_BASE_RAYS = _PIXEL_RAYS @ _MOUNT[:3,:3].T
_ROOM_SHELL = frozenset(("floor","room_floor","room_wall","room_shell"))


def mount(forward, up, pitch_deg):
    """Pelvis-to-camera transform for a head camera pitched down by ``pitch_deg``."""
    pitch = math.radians(pitch_deg)
    result = np.array([[0.,-math.sin(pitch),math.cos(pitch),forward],[-1.,0.,0.,0.],
                       [0.,-math.cos(pitch),-math.sin(pitch),up],[0.,0.,0.,1.]])
    result.setflags(write=False)
    return result


def calibration(scale=1, pose=None):
    return dict(mount="pelvis", width=WIDTH*scale, height=HEIGHT*scale, fovy_deg=FOVY,
                fx=FX*scale, fy=FY*scale, cx=(WIDTH*scale-1)/2, cy=(HEIGHT*scale-1)/2, depth_min=NEAR, depth_max=FAR,
                rate_hz=RATE, T_mount_camera=(_MOUNT if pose is None else pose).ravel().tolist())


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    t: float
    step: int
    phase: str
    backdrop: dict | None = None


def _backdrop(status, *, fallback=False, sample_free=False, reason=None):
    return dict(status=status,registered_kitchen=False,fallback=fallback,sample_free=sample_free,
                scan_file=None,expected_sha256=None,actual_sha256=None,expected_bytes=None,actual_bytes=None,
                composited_frames=0,total_frames=0,reason=reason)


def merge_backdrops(records, *, sensor=False):
    records = [r for r in records if r["total_frames"]]
    if not records:
        return _backdrop("not_captured",reason="No head-camera RGB-D frames were captured.")
    priority = ("corrupt_scan","missing_scan","mismatched_scan","synthetic_override","uncomposited_scan",
                "non_kitchen","room_scan","registered_scan")
    worst = min(records,key=lambda r:priority.index(r["status"]))
    total = sum(r["total_frames"] for r in records)
    composited = sum(r["composited_frames"] for r in records)
    registered = worst["status"] == "registered_scan" and (
        all(r["registered_kitchen"] for r in records) if sensor is False else composited > 0)
    result = dict(worst,total_frames=total,composited_frames=composited,registered_kitchen=registered,
                  fallback=any(r["fallback"] for r in records),sample_free=all(r["sample_free"] for r in records))
    if len(records)>1:
        statuses = sorted({s for r in records for s in r.get("statuses",[r["status"]])})
        if len(statuses)>1:
            result["statuses"] = statuses
    if sensor is not None and worst["status"] == "registered_scan" and not registered:
        result.update(status="uncomposited_scan",fallback=True,
                      reason="The registered scan contributed no pixels to one or more camera inputs.")
    return result


def accumulate_backdrop(previous, frame):
    return merge_backdrops([previous,frame],sensor=None) if previous is not None else frame


@lru_cache(maxsize=512)
def _mesh(kind, size):
    g = mj.mjtGeom
    a, b, c = size
    if kind in (g.mjGEOM_BOX, g.mjGEOM_PLANE):
        if kind == g.mjGEOM_PLANE:
            a, b, c = a or FAR * 2, b or FAR * 2, 0.
        v = np.array([(x*a, y*b, z*c) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
        faces = ((0, 1, 3, 2),) if not c else (
            (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
            (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
        return v[np.array([t for i, j, k, l in faces for t in ((i, j, k), (i, k, l))])]
    if kind == g.mjGEOM_CYLINDER:
        profile = [(0., -b), (a, -b), (a, b), (0., b)]
        rx, ry = 1., 1.
    elif kind in (g.mjGEOM_SPHERE, g.mjGEOM_ELLIPSOID, g.mjGEOM_CAPSULE):
        rx, ry, rz = (a, b, c) if kind == g.mjGEOM_ELLIPSOID else (a, a, a)
        half = b if kind == g.mjGEOM_CAPSULE else 0.
        turns = np.linspace(-math.pi/2, math.pi/2, 9)
        if half:
            turns = np.insert(turns, 4, 0.)
        profile = [(math.cos(t), rz*math.sin(t) + (-half if i < len(turns)//2 else half))
                   for i, t in enumerate(turns)]
    else:
        raise ValueError(f"Unsupported RGB-D geom type: {kind}")
    theta = np.arange(16)*math.tau/16
    vertices = np.array([np.stack((rx*r*np.cos(theta), ry*r*np.sin(theta), np.full_like(theta, z)), axis=1)
                         for r, z in profile])
    lower, upper = vertices[:-1], vertices[1:]
    lower_next, upper_next = np.roll(lower, -1, axis=1), np.roll(upper, -1, axis=1)
    return np.concatenate((np.stack((lower, lower_next, upper), axis=2),
                           np.stack((lower_next, upper_next, upper), axis=2))).reshape(-1, 3, 3)


def _clip(vertices, distance):
    polygon = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        if a[2] >= distance:
            polygon.append(a)
        if (a[2] >= distance) != (b[2] >= distance):
            polygon.append(a + (b-a)*((distance-a[2])/(b[2]-a[2])))
    return [np.array((polygon[0], polygon[i], polygon[i+1])) for i in range(1, len(polygon)-1)]


def _surface_maps(model, visuals, maps):
    """Bind per-corner UVs to the original visual, never to a collision hull."""
    surfaces = {}
    for name, (uv, image) in maps.items():
        matches = [(body, triangles, color) for body, triangles, color in visuals
                   if model.body(body).name == name]
        if not name or len(matches) != 1:
            raise ValueError("Expected one named visual for each surface map")
        body, triangles, color = matches[0]
        uv = np.array(uv, dtype=np.float64, copy=True)
        image = np.asarray(image)
        if uv.shape != (len(triangles), 3, 2) or not np.isfinite(uv).all():
            raise ValueError("Expected a finite UV pair per triangle corner")
        if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
            raise ValueError("Expected a nonempty uint8 RGB texture")
        image = image.copy()
        uv.setflags(write=False)
        image.setflags(write=False)
        surfaces[body] = (color, (uv, image))
    return surfaces


def _shade(rgb, faces, x0, y0, x, y, den, inverse, uv, image):
    """Sample only depth winners, with perspective-correct UVs and repeat wrap."""
    row, col = np.nonzero(faces >= 0)
    # Bound temporary gathers even if a close-up occupies the entire frame.
    for start in range(0, len(row), 65536):
        sl = slice(start, start + 65536)
        i = faces[row[sl], col[sl]]
        px, py = col[sl] + x0, row[sl] + y0
        u, v = px - x[i, 2], py - y[i, 2]
        a = ((y[i, 1] - y[i, 2]) * u + (x[i, 2] - x[i, 1]) * v) / den[i]
        b = ((y[i, 2] - y[i, 0]) * u + (x[i, 0] - x[i, 2]) * v) / den[i]
        weights = np.column_stack((a, b, 1 - a - b)) * inverse[i]
        coords = np.einsum("ij,ijk->ik", weights, uv[i]) / weights.sum(1, keepdims=True)
        # GLB v=0 is the top row. Wrap after interpolation to preserve seams.
        size = np.array([image.shape[1], image.shape[0]])
        tx, ty = np.floor((coords % 1) * size).astype(np.intp).T % size[:, None]
        rgb[py, px] = image[ty, tx]


def _draw(triangles, color, depth, rgb, projection, *, surface=None):
    if not len(triangles):
        return
    partial = triangles[:, :, 2].min(axis=1) < NEAR
    if surface is not None:
        uv, image = surface
    clipped = []
    for i in np.flatnonzero(partial):
        if triangles[i, :, 2].max() >= NEAR:
            # A clipped edge introduces vertices with new texture coordinates.
            verts = triangles[i] if surface is None else np.column_stack((triangles[i], uv[i]))
            clipped.extend((t, i) for t in _clip(verts, NEAR))
    triangles = triangles[~partial]
    if color.ndim==2:
        color = color[[*np.flatnonzero(~partial),*(i for _,i in clipped)]]
    if clipped:
        triangles = np.concatenate((triangles, np.array([t[:, :3] for t,_ in clipped])))
    if surface is not None and partial.any():
        uv = uv[~partial]
        if clipped:
            uv = np.concatenate((uv, np.array([t[:, 3:] for t, _ in clipped])))
    if not len(triangles):
        return
    inverse = 1/triangles[:, :, 2]
    fx,fy,cx,cy,gx,gy = projection
    height,width = depth.shape
    x, y = triangles[:, :, 0]*inverse*fx+cx, triangles[:, :, 1]*inverse*fy+cy
    xmin = np.ceil(x.min(axis=1)).clip(0, width).astype(int)
    xmax = np.floor(x.max(axis=1)).clip(-1, width-1).astype(int)
    ymin = np.ceil(y.min(axis=1)).clip(0, height).astype(int)
    ymax = np.floor(y.max(axis=1)).clip(-1, height-1).astype(int)
    den = (y[:, 1]-y[:, 2])*(x[:, 0]-x[:, 2]) + (x[:, 2]-x[:, 1])*(y[:, 0]-y[:, 2])
    visible = (xmin <= xmax) & (ymin <= ymax) & (np.abs(den) > 1e-8)
    if surface is not None:
        if not visible.any():
            return
        left, top = xmin[visible].min(), ymin[visible].min()
        faces = np.full((ymax[visible].max() + 1 - top, xmax[visible].max() + 1 - left),
                        -1, dtype=np.int32)
    for i in np.flatnonzero(visible):
        x0, x1, y0, y1 = xmin[i], xmax[i]+1, ymin[i], ymax[i]+1
        u, v = gx[:, x0:x1]-x[i, 2], gy[y0:y1, :]-y[i, 2]
        a = ((y[i, 1]-y[i, 2])*u + (x[i, 2]-x[i, 1])*v)/den[i]
        b = ((y[i, 2]-y[i, 0])*u + (x[i, 0]-x[i, 2])*v)/den[i]
        c = 1-a-b
        inside = (a >= -1e-8) & (b >= -1e-8) & (c >= -1e-8)
        inv = a*inverse[i, 0]+b*inverse[i, 1]+c*inverse[i, 2]
        d = depth[y0:y1, x0:x1]
        take = inside & (inv > d)
        d[take] = inv[take]
        if surface is None:
            rgb[y0:y1, x0:x1][take] = color[i] if color.ndim==2 else color
        else:
            faces[y0-top:y1-top, x0-left:x1-left][take] = i
    if surface is not None:
        _shade(rgb, faces, left, top, x, y, den, inverse, uv, image)


_X = np.arange(WIDTH)[None, :]
_Y = np.arange(HEIGHT)[:, None]


class HeadCamera:
    def __init__(self, model, *, kitchen=False, manipulating=False, visuals=(), scale=1,
                 pose=None, scan=None, work_volume=None, surface_maps=None):
        self.scan = scan
        if work_volume is None:
            work_volume = WORK_VOLUMES.get("manipulation", WORK_VOLUMES["kitchen"])
        self.scan_free = np.array(work_volume)
        self.pose = _MOUNT if pose is None else pose
        self.mount = model.body("pelvis").id
        # Box in the mount frame where the simulation replaces the scan.
        self.replaced = WORK_VOLUMES["manipulation" if manipulating else "kitchen"]
        self.kitchen, self.manipulating = kitchen, manipulating
        self.meshes = tuple((i, _mesh(int(model.geom_type[i]), tuple(model.geom_size[i])),
                             np.rint(np.clip(model.geom_rgba[i, :3], 0, 1)*255).astype(np.uint8))
                            for i in range(model.ngeom) if model.geom_rgba[i, 3] > 0.)
        self.shell = frozenset(i for i,_,_ in self.meshes
                               if model.geom(i).name in _ROOM_SHELL
                               or scan is not None and model.geom(i).name.startswith("env_")
                               or model.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE)
        self._scan_key = self._scan = None
        self._shapes_key = self._drawn_shapes = None
        self._backdrop_info = None
        self.visuals = visuals
        self._surfaces = _surface_maps(model, visuals, surface_maps) if surface_maps else {}
        self._closer = None
        self._optics(scale)

    def _optics(self, scale):
        self.calibration = cal = calibration(scale,self.pose)
        self.pixel_scale = scale
        self.width,self.height = cal["width"],cal["height"]
        fx,fy,cx,cy = (cal[k] for k in ("fx","fy","cx","cy"))
        gx,gy = (_X,_Y) if scale==1 else (np.arange(self.width)[None,:],np.arange(self.height)[:,None])
        self.projection = fx,fy,cx,cy,gx,gy
        self.rays = _BASE_RAYS if scale==1 and self.pose is _MOUNT else np.stack(np.broadcast_arrays(
            (gx-cx)/fx,(gy-cy)/fy,np.ones((self.height,self.width))),axis=-1) @ self.pose[:3,:3].T

    @property
    def _mount_transform(self):
        """The renderer and the measured-room camera share one calibration."""
        return self.pose

    @_mount_transform.setter
    def _mount_transform(self, value):
        pose = np.array(value, dtype=float, copy=True)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite 4x4 mount transform")
        pose.setflags(write=False)
        self.pose = pose
        self._closer = self._scan_key = self._scan = self._backdrop_info = None
        self._shapes_key = self._drawn_shapes = self.first_frame = None
        self._optics(self.pixel_scale)

    def offset_eye(self, right_m):
        """Return a separate virtual eye translated along the camera's right axis."""
        eye = copy(self)
        pose = self.pose.copy()
        pose[:3, 3] += right_m * pose[:3, 0]
        eye._mount_transform = pose
        return eye

    def closer(self):
        """The same camera with twice the detail, for a second look. Made once, when first needed."""
        if self._closer is None:
            self._closer = twin = copy(self)
            twin._scan_key = twin._scan = twin._backdrop_info = None
            # A measured room's depth and colour layers use the original pixel grid.
            twin._shapes_key = twin._drawn_shapes = None
            twin._optics(2*self.pixel_scale)
            twin.first_frame = None
        return self._closer

    def _background(self, helper, origin, axes, **asset):
        eye = np.round(origin,3)
        right = np.round(axes[:,0],4)
        forward = np.round(axes[:,2],4)
        key = (helper,asset.get("asset_key"),*eye,*right,*forward)
        if key!=self._scan_key:
            right /= np.linalg.norm(right)
            forward -= (forward@right)*right
            forward /= np.linalg.norm(forward)
            fx,fy,cx,cy,*_ = self.projection
            self._scan = helper(eye=eye,right=right,down=np.cross(forward,right),forward=forward,
                                width=self.width,height=self.height,fx=fx,fy=fy,cx=cx,cy=cy,
                                manipulating=self.manipulating,**asset)
            self._scan_key = key if self._scan is not None else None
        return self._scan

    def _shapes(self, data, origin, axes):
        """The fixed shapes of a measured room, drawn again only when the camera moved. Rounded like the scan behind them."""
        eye,right,forward = np.round(origin,3),np.round(axes[:,0],4),np.round(axes[:,2],4)
        key = (*eye,*right,*forward)
        if key!=self._shapes_key:
            right = right/np.linalg.norm(right)
            forward = forward-(forward@right)*right
            forward /= np.linalg.norm(forward)
            to_camera = np.stack((right,np.cross(forward,right),forward),axis=1)
            rgb = np.zeros((self.height,self.width,3),np.uint8)
            inverse = np.full((self.height,self.width),1/FAR,np.float32)
            for i, triangles, color in self.meshes:
                if i in self.shell:
                    _draw(triangles @ (to_camera.T @ data.geom_xmat[i].reshape(3,3)).T
                          + (data.geom_xpos[i]-eye) @ to_camera, color, inverse, rgb, self.projection)
            self._shapes_key,self._drawn_shapes = key,(rgb,inverse)
        return self._drawn_shapes

    def capture(self, data, *, step, phase):
        mount_rotation = data.xmat[self.mount].reshape(3, 3)
        origin = data.xpos[self.mount] + mount_rotation @ self.pose[:3, 3]
        to_camera = mount_rotation @ self.pose[:3, :3]
        rgb = np.zeros((self.height,self.width,3),np.uint8)
        inverse = np.full((self.height,self.width),1/FAR,np.float32)
        def draw(i, triangles, color):
            rotation = data.geom_xmat[i].reshape(3, 3)
            _draw(triangles @ (to_camera.T @ rotation).T
                  + (data.geom_xpos[i]-origin) @ to_camera, color, inverse, rgb, self.projection)

        for i, triangles, color in self.meshes:
            if i not in self.shell:
                draw(i,triangles,color)
        for body, triangles, color in self.visuals:
            rotation = data.xmat[body].reshape(3,3)
            vertices = triangles @ (to_camera.T @ rotation).T + (data.xpos[body]-origin) @ to_camera
            # An explicit material override (e.g. a solid segmentation pass)
            # replaces the texture too. The camera never publishes face IDs.
            original, surface = self._surfaces.get(body, (None, None))
            _draw(vertices, color, inverse, rgb, self.projection,
                  surface=surface if color is original else None)
        active = inverse > np.float32(1/FAR)
        if self.scan is not None:
            room_rgb,room_inverse = self._shapes(data,origin,to_camera)
            nearer = room_inverse > inverse
            rgb[nearer],inverse[nearer] = room_rgb[nearer],room_inverse[nearer]
        for i, triangles, color in self.meshes:
            if i in self.shell and self.scan is None:
                draw(i,triangles,color)
        depth = np.zeros_like(inverse)
        np.divide(1., inverse, out=depth, where=inverse > np.float32(1/FAR))
        info = _backdrop("non_kitchen")
        composited = 0
        if self.kitchen:
            helper = kitchen_background
            if helper is _DEFAULT_KITCHEN_BACKGROUND:
                path = discovery_backdrop.SPLAT
                asset_key = discovery_backdrop.scan_key(path)
                info = discovery_backdrop.backdrop_status(path,asset_key=asset_key)
                background = None
                if not info["fallback"]:
                    try:
                        background = self._background(helper,origin,to_camera,asset_key=asset_key)
                    except ValueError as exc:
                        info.update(status="corrupt_scan",registered_kitchen=False,fallback=True,reason=str(exc))
            else:
                background = self._background(helper,origin,to_camera) if helper is not None else None
                info = _backdrop("synthetic_override",fallback=background is None,sample_free=True,
                                 reason="Sample-free camera override; no registered kitchen scan was used.")
            if background is not None:
                scan_rgb, scan_depth = background
                valid = np.isfinite(scan_depth) & (scan_depth>=NEAR) & (scan_depth<=FAR)
                y,x = np.nonzero(valid & ~active & ((scan_depth<depth) | (depth==0.)))
                points = self.rays[y,x]*scan_depth[y,x,None]+self.pose[:3,3]
                lo,hi = self.replaced
                outside = ~np.all((points>=lo) & (points<=hi),axis=1)
                y,x = y[outside],x[outside]
                rgb[y,x],depth[y,x] = scan_rgb[y,x],scan_depth[y,x]
                composited = int(y.size > 0)
        if self.scan is not None:
            info = self.scan.info
            scan_rgb,scan_depth = self._background(self.scan,origin,to_camera,asset_key=id(self.scan))
            valid = np.isfinite(scan_depth) & (scan_depth>=NEAR) & (scan_depth<=FAR)
            # The scan is noisy by a few centimetres, so it colours a shape just in front of it and hides an object only from well in front.
            shown = valid & np.where(active,scan_depth<depth-.03,(depth==0.) | (scan_depth<depth+.05))
            nearer = shown & ((depth==0.) | (scan_depth<depth))
            if self.manipulating:       # a hand works in millimetres: over the work surface the scan gives colour, the measured shapes depth
                points = self.rays*np.where(depth>0.,depth,FAR)[...,None]+self.pose[:3,3]
                nearer &= ~np.all((points>=self.scan_free[0]) & (points<=self.scan_free[1]),axis=-1)
            rgb[shown],depth[nearer] = scan_rgb[shown],scan_depth[nearer]
            composited = int(shown.any())
        info = dict(info,total_frames=1,composited_frames=composited,
                    registered_kitchen=info["registered_kitchen"] and bool(composited))
        self._backdrop_info = accumulate_backdrop(self._backdrop_info,info)
        return Frame(rgb, depth, float(data.time), step, phase, info)

    def backdrop_provenance(self):
        if self._backdrop_info is None and not self.kitchen and self.scan is None:
            return _backdrop("non_kitchen")
        return merge_backdrops([self._backdrop_info] if self._backdrop_info else [],sensor=True)
