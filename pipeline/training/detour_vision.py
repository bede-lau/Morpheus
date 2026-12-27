"""Check a sampled swept volume against registered, current depth images."""

from dataclasses import dataclass
import math
import time

import numpy as np

from .vision import DEPTH_SIZE, MAX_AGE, SIDE_OFFSETS, camera_rays


CELL = .05
EYE_BASELINE = .10
_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T
_PIXEL_NEAR = 100
_PIXEL_FAR = 5000
_SURFACE_GUARD_MM = 20
_RANGE_BIN_MM = 25
_FLOOR_TOLERANCE = .025


@dataclass(frozen=True)
class Coverage:
    state: str
    free: np.ndarray
    occupied: np.ndarray

    def counts(self):
        return dict(state=self.state, free=int(self.free.sum()), occupied=int(self.occupied.sum()),
                    unseen=len(self.free)-int(self.free.sum()+self.occupied.sum()), total=len(self.free))


@dataclass(frozen=True)
class IncrementCoverage:
    state: str
    volume: Coverage
    floor: Coverage


def registered_views(pose, depth, sides):
    if len(sides) != len(SIDE_OFFSETS):
        return ()
    eye, right = np.asarray(pose["eye"]), np.asarray(pose["right"])
    return ((pose, depth), *((dict(pose, eye=eye+offset*right), image)
                             for offset, image in zip(SIDE_OFFSETS, sides, strict=True)))


def _swept_bounds(bounds, plane, padding):
    boxes = np.asarray(bounds, dtype=float)
    plane = np.asarray(plane, dtype=float)
    if (boxes.ndim != 4 or boxes.shape[2:] != (2, 3) or min(boxes.shape[:2]) == 0
            or plane.shape != (3,) or not np.isfinite(boxes).all() or not np.isfinite(plane).all()
            or not np.isfinite(padding) or padding < 0 or (boxes[:, :, 0] > boxes[:, :, 1]).any()):
        raise ValueError("Expected finite registered swept bounds and floor plane.")
    low, high = boxes[:, :, 0]-padding, boxes[:, :, 1]+padding
    if len(boxes) > 1:
        low = np.minimum(low[:-1], low[1:])
        high = np.maximum(high[:-1], high[1:])
    return low, high, plane


def swept_cells(bounds, plane, padding=0.):
    """Voxelize registered XYZ boxes, preserving geometry at different heights."""
    low, high, plane = _swept_bounds(bounds, plane, padding)
    # Quantize outward in floor-relative height. The first 5 cm of support
    # surface is intentionally left to a separate floor continuity check.
    lower, upper = np.floor(low/CELL).astype(int), np.floor(high/CELL).astype(int)
    extreme = np.where(plane[:2] >= 0, high[..., :2], low[..., :2])
    low_floor = np.where(plane[:2] >= 0, low[..., :2], high[..., :2])
    lower[..., 2] = np.maximum(1, np.floor((low[..., 2]-extreme@plane[:2]-plane[2])/CELL).astype(int))
    upper[..., 2] = np.floor((high[..., 2]-low_floor@plane[:2]-plane[2])/CELL).astype(int)
    limits = np.unique(np.stack((lower, upper), axis=-1).reshape(-1, 3, 2), axis=0)
    cells = set()
    for (x0, x1), (y0, y1), (z0, z1) in limits:
        cells.update((x, y, z) for x in range(x0, x1+1) for y in range(y0, y1+1) for z in range(z0, z1+1))
    return np.asarray(sorted(cells), dtype=int).reshape(-1, 3)


def support_tiles(bounds, plane, padding=0.):
    """Include the ground under each swept part close enough to plant a foot."""
    low, high, plane = _swept_bounds(bounds, plane, 0.)
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("Floor support padding needs a finite nonnegative distance.")
    highest_floor = np.where(plane[:2] >= 0, high[..., :2], low[..., :2])@plane[:2]+plane[2]
    near = low[..., 2]-highest_floor <= CELL
    first = np.floor((low[near, :2]-padding)/CELL).astype(int)
    last = np.floor((high[near, :2]+padding)/CELL).astype(int)
    limits = np.unique(np.stack((first,last), axis=-1), axis=0)
    tiles = {(x,y) for (x0,x1),(y0,y1) in limits for x in range(x0,x1+1) for y in range(y0,y1+1)}
    return np.asarray(sorted(tiles), dtype=int).reshape(-1, 2)


def _bounds_in_image(corners, pose):
    eye, look, right = (np.asarray(pose[key], dtype=float) for key in ("eye", "look", "right"))
    fov = float(pose["fov"])
    if (any(vector.shape != (3,) or not np.isfinite(vector).all() for vector in (eye, look, right))
            or not 5. <= fov <= 160. or not np.isclose(np.linalg.norm(look), 1.)
            or not np.isclose(np.linalg.norm(right), 1.) or abs(look@right) > 1e-5):
        raise ValueError("Depth image needs a calibrated orthonormal camera pose.")
    delta = corners-eye
    axial = delta@look
    scale = .5/math.tan(math.radians(fov/2))/np.maximum(axial, .001)
    u = (.5+(delta@right)*scale)*DEPTH_SIZE
    v = (.5-(delta@np.cross(right, look))*scale)*DEPTH_SIZE
    framed = ((axial >= _PIXEL_NEAR*.001).all(axis=1) & (u >= 0).all(axis=1) & (u < DEPTH_SIZE).all(axis=1)
              & (v >= 0).all(axis=1) & (v < DEPTH_SIZE).all(axis=1))
    # Include the neighboring sample pixels at a projected boundary.
    bounds = np.stack((np.floor(v.min(axis=1)-.5), np.floor(u.min(axis=1)-.5),
                       np.ceil(v.max(axis=1)+.5), np.ceil(u.max(axis=1)+.5)), axis=1).astype(int)
    framed &= (bounds[:, :2] >= 0).all(axis=1) & (bounds[:, 2:] < DEPTH_SIZE).all(axis=1)
    far = _guarded_range_mm(axial.max(axis=1))
    # A pixel covering the projected center must see at least that far.
    mid_axial = axial.mean(axis=1)
    middle = delta.mean(axis=1)
    mid_scale = .5/math.tan(math.radians(fov/2))/np.maximum(mid_axial, .001)
    mid_row = np.clip(((.5-(middle@np.cross(right, look))*mid_scale)*DEPTH_SIZE).astype(int), 0, DEPTH_SIZE-1)
    mid_column = np.clip(((.5+(middle@right)*mid_scale)*DEPTH_SIZE).astype(int), 0, DEPTH_SIZE-1)
    return framed, bounds, far, (mid_row, mid_column, mid_axial)


def _guarded_range_mm(axial):
    return np.ceil((axial*1000+_SURFACE_GUARD_MM)/_RANGE_BIN_MM)*_RANGE_BIN_MM


def _pixel_exit(lower, upper, minimum_ray, maximum_ray):
    """Bound the depth interval of a ray anywhere inside each pixel footprint.

    Coordinate-wise ray intervals overestimate the actual frustum. A ray
    outside these intervals cannot hit the cell. Keep possible hits when
    the separate axis constraints cannot establish a miss.
    """
    enter_lower = np.divide(lower, maximum_ray, out=np.zeros_like(lower), where=maximum_ray != 0)
    enter_upper = np.divide(upper, minimum_ray, out=np.zeros_like(upper), where=minimum_ray != 0)
    near = np.maximum(np.where(maximum_ray > 0, enter_lower, -np.inf),
                      np.where(minimum_ray < 0, enter_upper, -np.inf)).max(axis=1)
    far = np.minimum(np.where(maximum_ray < 0, enter_lower, np.inf),
                     np.where(minimum_ray > 0, enter_upper, np.inf)).min(axis=1)
    outside = ((maximum_ray == 0) & (lower > 0)) | ((minimum_ray == 0) & (upper < 0))
    possible = ~outside.any(axis=1) & (far >= np.maximum(near, _PIXEL_NEAR*.001))
    return possible, far


def _ray_tiles(lower, upper, plane, pose, bounds):
    if not len(lower):
        return
    eye, right, look = (np.asarray(pose[key], dtype=float) for key in ("eye", "right", "look"))
    slope = plane[:2]
    up = np.cross(right, look)
    basis = np.stack((right, up))
    basis[:, 2] -= basis[:, :2]@slope
    radius = np.abs(basis).sum(axis=0)*math.tan(math.radians(pose["fov"]/2))/DEPTH_SIZE
    floor_eye = eye-np.array([0., 0., eye[:2]@slope+plane[2]])
    lower, upper = lower-floor_eye, upper-floor_eye
    for first in range(0, len(lower), 32):
        chunk = slice(first, first+32)
        top, left, bottom, last_column = bounds[chunk].T
        width = last_column-left+1
        pixels = (bottom-top+1)*width
        owners = np.repeat(np.arange(len(pixels)),pixels)
        offsets = np.arange(pixels.sum())-np.repeat(np.cumsum(pixels)-pixels,pixels)
        rows = top[owners]+offsets//width[owners]
        columns = left[owners]+offsets%width[owners]
        _, rays = camera_rays(pose, rows, columns)
        rays[:, 2] -= rays[:, :2]@slope
        possible, far = _pixel_exit(lower[chunk][owners], upper[chunk][owners], rays-radius, rays+radius)
        yield chunk, len(pixels), owners, rows, columns, possible, far, floor_eye[2], rays[:, 2]


def _refine_pixels(cells, plane, pose, bounds, depth, valid):
    clear = np.zeros(len(cells), dtype=bool)
    lower = cells*CELL
    for chunk, size, owners, rows, columns, possible, far, _, _ in _ray_tiles(lower, lower+CELL, plane, pose, bounds):
        supported = np.bincount(owners[possible], minlength=size) > 0
        invalid = possible & (~valid[rows, columns] | (depth[rows, columns] <= _guarded_range_mm(far)))
        rejected = np.bincount(owners[invalid], minlength=size) > 0
        clear[chunk] = supported & ~rejected
    return clear


def _visible(corners, cells, plane, pose, depth, valid):
    framed, bounds, far, middle = _bounds_in_image(corners, pose)
    framed &= far < _PIXEL_FAR
    clear = np.zeros(len(corners), dtype=bool)
    for distance in np.unique(far[framed]):
        mask = framed & (far == distance)
        top, left, bottom, right = bounds[mask].T
        blocked = ~valid | (depth <= distance)
        summed = np.pad(blocked, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        count = summed[bottom+1, right+1]-summed[top, right+1]-summed[bottom+1, left]+summed[top, left]
        clear[mask] = count == 0
    row, column, axial = middle
    candidates = framed & ~clear & valid[row,column] & (depth[row,column] > _guarded_range_mm(axial))
    clear[candidates] = _refine_pixels(cells[candidates], plane, pose, bounds[candidates], depth, valid)
    return clear


def _registered_images(views):
    images = [np.asarray(depth) for _, depth in views]
    if (len(images) < 2 or any(image.shape != (DEPTH_SIZE, DEPTH_SIZE) for image in images)
            or any(np.array_equal(image, previous) for i, image in enumerate(images) for previous in images[:i])):
        return ()
    return images


def _range_points(pose, depth, valid, plane):
    i, j = np.nonzero(valid)
    eye, rays = camera_rays(pose, i, j)
    points = eye+rays*(depth[i,j,None]*.001)
    points[:, 2] -= points[:, :2]@plane[:2]+plane[2]
    return eye, points


def assess_volume(cells, plane, views, *, age, replayed=False):
    """Two separated eyes must see a complete cell ahead of its first return."""
    started = time.perf_counter()
    voxels = np.asarray(cells)
    plane = np.asarray(plane, dtype=float)
    if (voxels.ndim != 2 or voxels.shape[1] != 3 or not np.issubdtype(voxels.dtype, np.integer)
            or plane.shape != (3,) or not np.isfinite(plane).all()):
        raise ValueError("Expected registered integer voxel indices and a floor plane.")
    free = np.zeros(len(voxels), dtype=bool)
    hit = free.copy()
    if not 0 <= age <= MAX_AGE:
        return Coverage("stale", free, hit)
    if replayed:
        return Coverage("replayed", free, hit)
    images = _registered_images(views)
    if not len(voxels) or not images:
        return Coverage("unverified", free, hit)

    corners = (voxels[:, None, :]+_CORNERS)*CELL
    corners[..., 2] += corners[..., :2]@plane[:2]+plane[2]
    lower, upper = voxels.min(axis=0), voxels.max(axis=0)
    shape = tuple(upper-lower+1)
    keys, lookup = np.unique(np.ravel_multi_index((voxels-lower).T,shape), return_inverse=True)
    observed = np.zeros(len(keys), dtype=bool)
    evidence = []
    for (pose, _), depth in zip(views, images, strict=True):
        if age+time.perf_counter()-started > MAX_AGE:
            return Coverage("stale", np.zeros_like(free), hit)
        valid = (depth >= _PIXEL_NEAR) & (depth <= _PIXEL_FAR)
        visible = _visible(corners, voxels, plane, pose, depth, valid)
        eye, points = _range_points(pose, depth, valid, plane)
        seen = np.floor(points/CELL).astype(int)
        inside = ((seen >= lower) & (seen <= upper) & (seen[:, 2, None] >= 1)).all(axis=1)
        returns = np.ravel_multi_index((seen[inside]-lower).T,shape)
        indices = np.searchsorted(keys,returns)
        available = indices < len(keys)
        indices = indices[available]
        observed[indices[keys[indices] == returns[available]]] = True
        for other_eye, other_visible in evidence:
            if np.linalg.norm(eye-other_eye) >= EYE_BASELINE:
                free |= visible & other_visible
        evidence.append((eye, visible))
    hit = observed[lookup]
    free &= ~hit
    if age+time.perf_counter()-started > MAX_AGE:
        return Coverage("stale", np.zeros_like(free), np.zeros_like(hit))
    return Coverage("blocked" if hit.any() else "clear" if free.all() else "unverified", free, hit)


def _supported_floor(lower, upper, corners, plane, pose, depth, valid):
    framed, bounds, _, _ = _bounds_in_image(corners, pose)
    status = np.zeros(len(lower), dtype=bool)
    seen_floor = np.zeros(int(framed.sum()), dtype=bool)
    for chunk, size, owners, rows, columns, possible, _, eye_height, ray_height in _ray_tiles(
            lower[framed], upper[framed], plane, pose, bounds[framed]):
        actual = eye_height+depth[rows,columns]*.001*ray_height
        usable = valid[rows,columns] & (np.abs(actual) <= _FLOOR_TOLERANCE)
        covered = np.bincount(owners[possible], minlength=size) > 0
        rejected = np.bincount(owners[possible & ~usable], minlength=size) > 0
        seen_floor[chunk] = covered & ~rejected
    status[framed] = seen_floor
    return status


def assess_floor(tiles, plane, views, *, age, replayed=False):
    """Require two measured views of the support surface under every requested tile."""
    started = time.perf_counter()
    xy = np.asarray(tiles)
    plane = np.asarray(plane, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.issubdtype(xy.dtype, np.integer)
            or plane.shape != (3,) or not np.isfinite(plane).all()):
        raise ValueError("Expected registered floor tile indices and a floor plane.")
    free = np.zeros(len(xy), dtype=bool)
    hazards = free.copy()
    if not 0 <= age <= MAX_AGE:
        return Coverage("stale", free, hazards)
    if replayed:
        return Coverage("replayed", free, hazards)
    images = _registered_images(views)
    if not len(xy) or not images:
        return Coverage("unverified", free, hazards)

    lower = np.column_stack((xy*CELL,np.zeros(len(xy))))
    upper = lower+np.array([CELL,CELL,0.])
    corners = lower[:,None,:]+_CORNERS*np.array([CELL,CELL,0.])
    corners[...,2] += corners[...,:2]@plane[:2]+plane[2]
    evidence = []
    observed_hazards = set()
    for (pose,_), depth in zip(views,images,strict=True):
        if age+time.perf_counter()-started > MAX_AGE:
            return Coverage("stale", np.zeros_like(free), hazards)
        valid = (depth >= _PIXEL_NEAR) & (depth <= _PIXEL_FAR)
        visible = _supported_floor(lower,upper,corners,plane,pose,depth,valid)
        eye, points = _range_points(pose,depth,valid,plane)
        # Returns above the support band are handled by the volume check.
        # In the band itself a small rise can already catch a foot.
        height = points[:,2]
        uneven = (height < -_FLOOR_TOLERANCE) | ((height > _FLOOR_TOLERANCE) & (height < CELL))
        witnessed = np.unique(np.floor(points[uneven,:2]/CELL).astype(int),axis=0)
        observed_hazards.update(map(tuple,witnessed))
        for previous_eye, previous_visible in evidence:
            if np.linalg.norm(eye-previous_eye) >= EYE_BASELINE:
                free |= visible & previous_visible
        evidence.append((eye,visible))
    hazards = np.fromiter((tuple(cell) in observed_hazards for cell in xy),dtype=bool,count=len(xy))
    free &= ~hazards
    if age+time.perf_counter()-started > MAX_AGE:
        return Coverage("stale", np.zeros_like(free), np.zeros_like(hazards))
    return Coverage("blocked" if hazards.any() else "clear" if free.all() else "unverified", free, hazards)


def assess_increment(cells, tiles, plane, views, *, age, replayed=False):
    """The 3-D sweep and its floor support share one camera freshness deadline."""
    started = time.perf_counter()
    volume = assess_volume(cells, plane, views, age=age, replayed=replayed)
    floor = assess_floor(tiles, plane, views, age=age+time.perf_counter()-started, replayed=replayed)
    states = {volume.state, floor.state}
    if "stale" in states or age+time.perf_counter()-started > MAX_AGE:
        volume, floor = (Coverage("stale", np.zeros_like(item.free), np.zeros_like(item.occupied)) for item in (volume, floor))
        return IncrementCoverage("stale", volume, floor)
    if "replayed" in states:
        return IncrementCoverage("replayed", volume, floor)
    if "blocked" in states:
        return IncrementCoverage("blocked", volume, floor)
    return IncrementCoverage("clear" if states == {"clear"} else "unverified", volume, floor)


def survey_view_support(cells, tiles, plane, views):
    """Single-view visibility for calibration. These masks cannot authorize a step."""
    plane = np.asarray(plane)
    corners = (cells[:,None,:]+_CORNERS)*CELL
    corners[...,2] += corners[...,:2]@plane[:2]+plane[2]
    floor_lower = np.column_stack((tiles*CELL,np.zeros(len(tiles))))
    floor_upper = floor_lower+np.array([CELL,CELL,0.])
    floor_corners = floor_lower[:,None,:]+_CORNERS*np.array([CELL,CELL,0.])
    floor_corners[...,2] += floor_corners[...,:2]@plane[:2]+plane[2]
    support = []
    for pose,depth in views:
        valid = (depth>=_PIXEL_NEAR)&(depth<=_PIXEL_FAR)
        volume = _visible(corners,cells,plane,pose,depth,valid)
        floor = _supported_floor(floor_lower,floor_upper,floor_corners,plane,pose,depth,valid)
        support.append(np.concatenate((volume,floor)))
    return np.asarray(support,dtype=bool)


def choose_survey_views(eyes, support, weights, limit):
    """Rank calibration lenses by added two-view coverage per lens."""
    pairs = [(i,j,visible & support[j])
             for i,(eye,visible) in enumerate(zip(eyes,support,strict=True))
             for j in range(i) if np.linalg.norm(eye-eyes[j])>=EYE_BASELINE]
    selected = set()
    covered = np.zeros(len(weights),dtype=bool)
    while len(selected)<limit:
        best_score,best_new = (0.,0.),set()
        for first,second,mask in pairs:
            additions = {first,second}-selected
            if not additions or len(selected)+len(additions)>limit:
                continue
            gain = int(weights[mask & ~covered].sum())
            score = (gain/len(additions),gain)
            if score>best_score:
                best_score,best_new = score,additions
        if not best_new:
            break
        selected.update(best_new)
        for first,second,mask in pairs:
            if first in selected and second in selected:
                covered |= mask
    return sorted(selected),covered
