"""Bind experimental detour evidence to native pose and account for self-occlusion."""

from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import math
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .detour_clearance import SWEEP_DIRECTIONS
from .detour_vision import CELL, Coverage, IncrementCoverage, _registered_images, assess_increment
from .vision import DEPTH_SIZE, MAX_AGE, camera_rays


@dataclass(frozen=True)
class SurveyAnchor:
    run: str
    room_revision: str
    scene_version: int
    seconds: float
    position: tuple
    velocity: tuple

    @classmethod
    def capture(cls, world, *, run, room_revision, scene_version):
        return cls(run, room_revision, scene_version, float(world.d.time),
                   tuple(world.d.qpos), tuple(world.d.qvel))


@dataclass(frozen=True)
class CameraMount:
    name: str
    body: str
    offset: tuple[float,float,float]
    turn: float
    tilt: float
    fov: float


def mounted_views(world, plane, mounts):
    """Project fixed body-local camera mounts into the registered room."""
    model,data = world.m,copy(world.d)
    mj.mj_forward(model,data)
    native_to_room = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    origin_x,origin_y = world.room.origin
    slope = np.asarray(plane[:2])
    views = []
    for mount in mounts:
        index = mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,mount.body)
        if index<0 or model.body_rootid[index]!=1:
            raise ValueError(f"Camera mount {mount.name} must attach to a robot body.")
        basis = data.xmat[index].reshape(3,3)
        point = data.xpos[index]+basis@mount.offset
        xy = np.array([origin_x-point[1],origin_y+point[0]])
        axes = native_to_room@basis
        turn,tilt = math.radians(mount.turn),math.radians(mount.tilt)
        look = axes@[math.cos(turn)*math.cos(tilt),math.sin(turn)*math.cos(tilt),-math.sin(tilt)]
        right = axes@[math.sin(turn),-math.cos(turn),0.]
        views.append(dict(name=mount.name,pose=dict(
            eye=[*xy,point[2]+xy@slope+plane[2]],look=look.tolist(),right=right.tolist(),fov=mount.fov)))
    return views


def _no_coverage(cells, tiles, state):
    def empty(count):
        return Coverage(state, np.zeros(count, dtype=bool), np.zeros(count, dtype=bool))
    return IncrementCoverage(state, empty(len(cells)), empty(len(tiles)))


@lru_cache(maxsize=8)
def _body_boxes(sizes):
    root = ET.Element("mujoco")
    scene = ET.SubElement(root,"worldbody")
    for size in sizes:
        body = ET.SubElement(scene,"body",mocap="true")
        ET.SubElement(body,"geom",type="box",size=" ".join(map(str,size)),contype="0",conaffinity="0")
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))


def _envelope(model, data, ids):
    boxes = model.geom_aabb[ids]
    rotations = data.geom_xmat[ids].reshape(-1,3,3)
    centers = data.geom_xpos[ids]+(rotations@boxes[:,:3,None])[:,:,0]
    half_sizes = np.maximum(boxes[:,3:]+.001,.001)
    envelope = _body_boxes(tuple(map(tuple,half_sizes)))
    pose = mj.MjData(envelope)
    pose.mocap_pos[:] = centers
    for matrix, quat in zip(rotations,pose.mocap_quat,strict=True):
        mj.mju_mat2Quat(quat,matrix.ravel())
    mj.mj_forward(envelope,pose)
    return envelope, pose, centers, rotations, half_sizes


def _mesh_hull(model, mesh):
    """Read vertex and face indices from the compiled convex collision hull."""
    address = model.mesh_graphadr[mesh]
    if address < 0:
        return None
    graph = model.mesh_graph[address:]
    vertex_count, face_count = graph[:2]
    vertex_ids = graph[2+vertex_count:2+2*vertex_count]
    first_face = 2+3*vertex_count+3*face_count
    faces = graph[first_face:first_face+3*face_count].reshape(-1, 3)
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start:start+count].astype(float)
    return vertices, vertex_ids, faces


def _mesh_planes(model, mesh):
    hull = _mesh_hull(model,mesh)
    if hull is None:
        return None
    vertices, vertex_ids, faces = hull
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.cross(b-a,c-a)
    length = np.linalg.norm(normals,axis=1)
    valid = length > 1e-12
    if valid.sum() < 4:
        return None
    a, normals = a[valid], normals[valid]/length[valid,None]
    inward = np.einsum("ij,ij->i",normals,vertices[vertex_ids].mean(axis=0)-a) > 0.
    normals[inward] *= -1.
    return normals, np.einsum("ij,ij->i",normals,a)


def collision_projections(model, geometry, positions, rotations):
    """Directional extents of native colliders over measured simulation poses."""
    # Project world directions into each sampled local geometry basis.
    directions = SWEEP_DIRECTIONS@rotations
    result = positions@SWEEP_DIRECTIONS.T
    for i, geom in enumerate(geometry):
        kind = model.geom_type[geom]
        local = directions[:,i]
        size = model.geom_size[geom]
        if kind == mj.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            extent = size[0]*np.linalg.norm(local[...,:2],axis=-1)+size[1]*np.abs(local[...,2])
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            extent = np.abs(local)@size
        else:
            hull = _mesh_hull(model,model.geom_dataid[geom]) if kind == mj.mjtGeom.mjGEOM_MESH else None
            if hull is None:
                box = model.geom_aabb[geom]
                extent = local@box[:3]+np.abs(local)@box[3:]
            else:
                vertices, ids, _ = hull
                # Block the multiplication to bound the dense replay's memory.
                for start in range(0,len(local),16):
                    chunk = slice(start,start+16)
                    result[chunk,i] += (local[chunk]@vertices[ids].T).max(axis=-1)
                continue
        result[:,i] += extent
    return result


def collision_interior(world, cells):
    """Mark cells entirely inside one native collision shape at this instant.

    Cells are in floor-relative room coordinates. Only a convex shape
    containing all eight corners qualifies. The result is diagnostic and
    supplies no camera evidence, pose tolerance or collision clearance.
    """
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 3 or not np.issubdtype(cells.dtype,np.integer):
        raise ValueError("Expected integer room cell indices.")
    model, data = world.m, copy(world.d)
    mj.mj_kinematics(model,data)
    is_robot = model.body_rootid[model.geom_bodyid] == 1
    is_collider = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    corners = (cells[:,None,:]+np.indices((2,2,2)).reshape(3,-1).T)*CELL
    x, y = world.room.origin
    native = np.stack((corners[...,1]-y,x-corners[...,0],corners[...,2]),axis=-1)
    contained = np.zeros(len(cells),dtype=bool)
    inset = .001
    for geom in np.flatnonzero(is_robot & is_collider):
        kind = model.geom_type[geom]
        box = model.geom_aabb[geom]
        local = (native-data.geom_xpos[geom])@data.geom_xmat[geom].reshape(3,3)
        inside_box = (np.abs(local-box[:3]) < box[3:]-inset).all(axis=(1,2))
        candidates = np.flatnonzero(inside_box & ~contained)
        if not len(candidates):
            continue
        points = local[candidates]
        size = model.geom_size[geom]
        if kind == mj.mjtGeom.mjGEOM_SPHERE:
            inside = (np.linalg.norm(points,axis=2) < size[0]-inset).all(axis=1)
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            inside = ((np.linalg.norm(points[...,:2],axis=2) < size[0]-inset)
                      & (np.abs(points[...,2]) < size[1]-inset)).all(axis=1)
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            inside = (np.abs(points) < size-inset).all(axis=(1,2))
        elif kind == mj.mjtGeom.mjGEOM_MESH:
            planes = _mesh_planes(model,model.geom_dataid[geom])
            if planes is None:
                continue
            normals, offsets = planes
            inside = (points@normals.T < offsets-inset).all(axis=(1,2))
        else:
            continue
        contained[candidates[inside]] = True
    return contained


def mask_robot_depth(world, views, plane, *, exact=False):
    """Blank environment returns hidden by the articulated body at this pose.

    The browser packets in this experiment have no robot drawn in them.
    Native body geometry can remove evidence from those packets. It never
    supplies free depth or replaces a nearer environment return.
    """
    original, current = world.m, copy(world.d)
    mj.mj_forward(original,current)
    robot = np.flatnonzero(original.body_rootid[original.geom_bodyid] == 1)
    if not len(robot):
        raise ValueError("Could not locate the native robot's geometry.")
    if exact:
        model, data = original, current
    else:
        model, data, centers, rotations, half_sizes = _envelope(original,current,robot)
    origin_x, origin_y = world.room.origin
    slope = np.asarray(plane[:2])
    masked, counts = [], []
    for pose, depth in views:
        if depth.shape != (DEPTH_SIZE, DEPTH_SIZE):
            raise ValueError("Expected a registered depth image for the robot mask.")
        rows, columns = np.nonzero((depth >= 100) & (depth <= 5000))
        if not len(rows):
            masked.append((pose, depth))
            counts.append(0)
            continue
        eye, rays = camera_rays(pose, rows, columns)
        start = np.array([eye[1]-origin_y, origin_x-eye[0], eye[2]-eye[:2]@slope-plane[2]])
        if not exact and np.any((np.abs((rotations.transpose(0,2,1)@(start-centers)[:,:,None])[:,:,0]) <= half_sizes).all(axis=1)):
            # A virtual lens inside a box can have no trustworthy clear
            # rays. Do not rely on MuJoCo's reported exit distance.
            masked.append((pose,np.zeros_like(depth)))
            counts.append(len(rows))
            continue
        native_rays = np.column_stack((rays[:,1],-rays[:,0],rays[:,2]-rays[:,:2]@slope))
        geoms = np.empty(len(rows), dtype=np.int32)
        distances = np.empty(len(rows), dtype=np.float64)
        # Static kitchen geometry is already represented in the browser
        # depth. Positive distance is the axial ray parameter, in meters.
        mj.mj_multiRay(model,data,start,native_rays.ravel(),None,not exact,-1,geoms,distances,None,len(rows),12.)
        hidden = (distances >= 0) & (distances*1000 <= depth[rows,columns]+1.)
        if exact:
            hidden &= np.isin(geoms,robot)
        observed = depth.copy()
        observed[rows[hidden],columns[hidden]] = 0
        masked.append((pose, observed))
        counts.append(int(hidden.sum()))
    return masked, counts


def assess_bound_increment(world, cells, tiles, plane, views, *, captured, run,
                           room_revision, scene_version, age, replayed=False):
    """Check pose, scene and age before these frames can clear an increment."""
    started = time.perf_counter()
    if not 0 <= age <= MAX_AGE:
        return _no_coverage(cells, tiles, "stale"), []
    if replayed:
        return _no_coverage(cells, tiles, "replayed"), []
    current = SurveyAnchor.capture(world, run=run, room_revision=room_revision, scene_version=scene_version)
    if captured != current:
        return _no_coverage(cells, tiles, "unverified"), []
    if not _registered_images(views):
        return _no_coverage(cells, tiles, "unverified"), []
    corrected, counts = mask_robot_depth(world, views, plane)
    # Several fully blocked eyes can all become zero after local masking.
    # They supply no evidence. Only the original capture can be a duplicate.
    usable = [(pose,depth) for pose,depth in corrected if ((depth >= 100) & (depth <= 5000)).any()]
    result = assess_increment(cells, tiles, plane, usable, age=age+time.perf_counter()-started)
    return result, counts
