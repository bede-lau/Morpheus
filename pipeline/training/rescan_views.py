"""Select views from a partial kitchen map and test them with MuJoCo depth rays.

The planner gets no hidden geometry. The sensor casts against a separate world.
All examples assume exact calibration and a stationary room.
"""
from collections import deque
from dataclasses import dataclass
import json

import mujoco as mj
import numpy as np

from .partial_scan import path_endpoints, rectangles, scenarios
from .rescan import RegistrationConflict, integrate, request_patch


@dataclass(frozen=True)
class View:
    eye: tuple
    aim: tuple


def candidates(xs, ys, free, unknown, start=(2.02, -.91)):
    """Sample the connected set of measured 55 cm standing patches only."""
    if not unknown.any():
        return []
    room = np.zeros_like(free)
    room[5:-5, 5:-5] = np.lib.stride_tricks.sliding_window_view(free, (11, 11)).all(axis=(-1, -2))
    origin = (int(np.argmin(abs(ys-start[1]))), int(np.argmin(abs(xs-start[0]))))
    if not room[origin]:
        return []
    queue = deque([origin])
    room[origin] = False
    i, j = np.where(unknown)
    aim = (float(xs[j].mean()), float(ys[i].mean()), 0.)
    views = []
    while queue:
        y, x = queue.popleft()
        if (y, x) == origin or (y % 5 == 0 and x % 5 == 0):
            views.append(View((float(xs[x]), float(ys[y]), 1.25), aim))
        for p in ((y-1,x), (y+1,x), (y,x-1), (y,x+1)):
            if room[p]:
                room[p] = False
                queue.append(p)
    return views


def rays(view, width=128, height=96):
    """Pinhole camera with square pixels and 70 degree horizontal field of view."""
    forward = np.subtract(view.aim, view.eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0., 0., 1.))
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    y, x = np.indices((height, width))
    focal = .5*width / np.tan(np.deg2rad(35.))
    vec = forward*focal + (x.reshape(-1, 1)+.5-width/2)*right + (height/2-y.reshape(-1, 1)-.5)*up
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)


class DepthRoom:
    """Static 60 cm obstacles. Only measured floor returns can verify a cell."""
    def __init__(self, xs, ys, floor, blocked):
        self.xs, self.ys = xs, ys
        geoms = []
        for mask, z, half in ((floor & ~blocked, -.01, .01), (blocked, .3, .3)):
            for l, r, b, t in rectangles(mask):
                x, y = (xs[l]+xs[r-1])/2, (ys[b]+ys[t-1])/2
                geoms.append(f'<geom type="box" pos="{x} {y} {z}" size="{(r-l)*.025} {(t-b)*.025} {half}"/>')
        self.model = mj.MjModel.from_xml_string('<mujoco><worldbody>'+''.join(geoms)+'</worldbody></mujoco>')
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)

    def observe(self, view, max_range=3.0):
        vec = rays(view)
        eye = np.array(view.eye, dtype=float)
        distance = np.empty(len(vec))
        ids = np.empty(len(vec), dtype=np.int32)
        mj.mj_multiRay(self.model, self.data, eye, vec.ravel(), None, True, -1,
                       ids, distance, None, len(vec), max_range)
        valid = (distance >= .1) & (distance <= max_range) & np.isfinite(distance)
        points = eye + vec[valid]*distance[valid, None]
        # Ignore cell seams, including vertical walls. Never project through an occluder.
        xy = (points[:, :2]-[self.xs[0], self.ys[0]])/.05
        x, y = np.rint(xy).astype(int).T
        inside = (abs(xy-np.rint(xy)) < .499).all(axis=1)
        inside &= (x>=0) & (y>=0) & (x<len(self.xs)) & (y<len(self.ys))
        def mask(keep):
            out = np.zeros((len(self.ys), len(self.xs)), bool)
            pick = inside & keep
            out[y[pick], x[pick]] = True
            return out
        floor = mask(abs(points[:, 2]) < 1e-6)
        wall = mask(points[:, 2] > .001)
        return floor & ~wall, wall


def predict_views(xs, ys, free, blocked, hidden):
    planner = DepthRoom(xs, ys, np.ones_like(free), blocked)
    return {v:planner.observe(v)[0] for v in candidates(xs, ys, free, hidden)}


def survey(route, free, blocked, predictions, observe, budget=3, *, record=None, corroborate=False):
    """Rank untried views by expected missing floor coverage, then measure."""
    pending = dict(predictions)
    steps = []
    # Only new floor claims need corroboration. A single wall or a
    # contradiction is already enough to veto this route.
    witnesses = {}
    provisional = np.zeros_like(free)
    for _ in range(budget):
        patch = request_patch(route, free, blocked)
        if not patch.any() or not pending:
            break
        def useful(candidate):
            coverage = pending[candidate] & patch
            for prior, mask in witnesses.items():
                if np.linalg.norm(np.subtract(candidate.eye[:2],prior.eye[:2])) < .20:
                    coverage &= ~mask
            return int(coverage.sum())
        view = max(pending, key=useful)
        expected = useful(view)
        del pending[view]
        if not expected:
            break
        floor, wall = observe(view)
        # A wider image can contradict earlier evidence anywhere along
        # the route, even if the request covered only a small hole.
        try:
            if corroborate:
                # Check raw observations first, including conflicts with a
                # previously tentative measurement. No vote overrides a wall.
                integrate(free | provisional, blocked, route, floor, wall)
                supported = np.zeros_like(free)
                for prior, mask in witnesses.items():
                    if np.linalg.norm(np.subtract(view.eye[:2],prior.eye[:2])) >= .20:
                        supported |= mask
                first = floor & patch & ~provisional
                if first.any():
                    witnesses[view] = first
                    provisional |= first
                floor = floor & supported
            free, blocked = integrate(free, blocked, route, floor, wall)
        except RegistrationConflict:
            steps.append(dict(eye=view.eye, aim=view.aim, expected=expected,
                              measured=0, blocked=0, conflict=True))
            return "conflict", steps
        steps.append(dict(eye=view.eye, aim=view.aim, expected=expected,
                          measured=int(((floor|wall)&patch).sum()), blocked=int((wall&patch).sum())))
        if record is not None:
            record(free, blocked, view)
    status = 'blocked' if (blocked&route).any() else 'clear' if free[route].all() else 'unknown'
    return status, steps


def experiment():
    results = []
    for xs, ys, truth, hidden, blocked, free, paths, added, floor in scenarios(include_reference_floor=True):
        predictions = predict_views(xs, ys, free, blocked, hidden)
        sensor = DepthRoom(xs, ys, floor, truth)
        measured = {v:sensor.observe(v) for v in predictions}
        for budget in (0, 1, 3):
            row = dict(missing=round(float(hidden.mean()),2), addedObstacle=added, budget=budget,
                       candidates=len(predictions), tested=len(paths), clear=0, blocked=0, unknown=0,
                       collisions=0, clearRejected=0, viewsUsed=0)
            for endpoint, (route, hit) in zip(path_endpoints(), paths, strict=True):
                status, steps = survey(route, free, blocked, predictions, measured.__getitem__, budget)
                row[status] += 1
                row['viewsUsed'] += len(steps)
                row['collisions'] += int(hit and status=='clear')
                row['clearRejected'] += int(not hit and status!='clear')
                if endpoint == (2.02, 1.85):
                    row['central'] = dict(status=status, steps=steps)
            results.append(row)
    return results


if __name__ == '__main__':
    print(json.dumps(experiment(), indent=2))
