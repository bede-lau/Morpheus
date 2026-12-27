"""Deterministic 2D planner for a disk moving among closed rectangles.

Coordinates and radius are in metres. The disk may touch the workspace
boundary, but contact with any obstacle (including a corner) is a collision.
"""

from heapq import heappop, heappush
from math import ceil, hypot, isclose, isfinite, ulp


_MAX_RECTS = 1200
_GRID_RESOLUTIONS = (64, 128, 256)
_BINS = 32
_MOVES = ((-1, 0), (0, -1), (1, 0), (0, 1),
          (-1, -1), (1, -1), (1, 1), (-1, 1))


def _number(value, name):
    try:
        if isinstance(value, (str, bytes, bool)):
            raise TypeError
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain only finite numbers") from exc
    if not isfinite(value):
        raise ValueError(f"{name} must contain only finite numbers")
    return value


def _values(values, count, name):
    try:
        if isinstance(values, (str, bytes)):
            raise TypeError
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain {count} coordinates") from exc
    if len(result) != count:
        raise ValueError(f"{name} must contain {count} coordinates")
    return tuple(_number(value, name) for value in result)


def _hits_rect(ax, ay, bx, by, dx, dy, length, radius, rect):
    """Test segment distance to a closed rectangle after an AABB prefilter."""
    x0, y0, x1, y1 = rect
    enter, leave = 0.0, 1.0
    for a, d, low, high in ((ax, dx, x0, x1), (ay, dy, y0, y1)):
        if not d:
            if a < low or a > high:
                break
        else:
            t0, t1 = (low - a) / d, (high - a) / d
            enter = max(enter, min(t0, t1))
            leave = min(leave, max(t0, t1))
            if enter > leave and not isclose(enter, leave, abs_tol=2e-15,
                                             rel_tol=2e-15):
                break
    else:
        return True

    if not radius:
        return False
    for x, y in ((ax, ay), (bx, by)):
        distance = hypot(max(x0 - x, x - x1, 0.0),
                         max(y0 - y, y - y1, 0.0))
        if distance <= radius or (isfinite(distance) and
                                  distance - radius <= 4 * ulp(distance)):
            return True
    if length:
        # For disjoint segments, a nearest pair includes an endpoint of
        # at least one segment. The tests above handle the path endpoints.
        ux, uy = dx / length, dy / length
        for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
            offset_x, offset_y = x - ax, y - ay
            dot_x, dot_y = offset_x * ux, offset_y * uy
            along = dot_x + dot_y
            along_error = 4 * (ulp(dot_x) + ulp(dot_y) + ulp(length))
            if -along_error <= along <= length + along_error:
                cross_x, cross_y = offset_x * uy, offset_y * ux
                cross_error = 4 * (ulp(cross_x) + ulp(cross_y))
                if abs(cross_x - cross_y) <= radius + cross_error:
                    return True
    return False


class ClearanceMap:
    def __init__(self, bounds, rects, radius):
        x0, y0, x1, y1 = _values(bounds, 4, "bounds")
        width, height = x1 - x0, y1 - y0
        if not (0.0 < width < float("inf") and 0.0 < height < float("inf")):
            raise ValueError("bounds must have positive, finite width and height")
        radius = _number(radius, "radius")
        if radius < 0.0:
            raise ValueError("radius must be nonnegative")
        self.radius = radius
        self.fits = 2.0 * radius <= min(width, height)
        self.bounds = x0 + radius, y0 + radius, x1 - radius, y1 - radius
        self.bin_frame = x0, y0, width, height
        try:
            if isinstance(rects, (str, bytes)):
                raise TypeError
            iterator = iter(rects)
        except TypeError as exc:
            raise ValueError("rects must be an iterable of rectangles") from exc
        self.rects = []
        for index, rect in enumerate(iterator):
            if index == _MAX_RECTS:
                raise ValueError(f"at most {_MAX_RECTS} rectangles are supported")
            left, bottom, right, top = _values(rect, 4, f"rects[{index}]")
            if left > right or bottom > top:
                raise ValueError(f"rects[{index}] has inverted coordinates")
            if right >= x0 and left <= x1 and top >= y0 and bottom <= y1:
                self.rects.append((left, bottom, right, top))
        self.bins = None

    def plan(self, start, goal, *, quick=False):
        """Reuse validated geometry and index across episodes and replans."""
        return _plan(self, tuple(start), tuple(goal), _GRID_RESOLUTIONS[:1] if quick else _GRID_RESOLUTIONS)

    def _bin_range(self, x0, y0, x1, y1):
        xmin, ymin, width, height = self.bin_frame

        def index(value, low, span):
            fraction = (value - low) / span
            if fraction <= 0.0:
                return 0
            if fraction >= 1.0:
                return _BINS - 1
            return int(fraction * _BINS)

        return (index(x0, xmin, width), index(y0, ymin, height),
                index(x1, xmin, width), index(y1, ymin, height))

    def build_index(self):
        if self.bins is not None:
            return
        if len(self.rects) < 12:
            return
        self.bins = [[] for _ in range(_BINS * _BINS)]
        for i, rect in enumerate(self.rects):
            x0, y0, x1, y1 = self._bin_range(*rect)
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    self.bins[y * _BINS + x].append(i)

    def _candidates(self, x0, y0, x1, y1):
        if self.bins is None:
            return self.rects
        i0, j0, i1, j1 = self._bin_range(x0, y0, x1, y1)
        if i0 == i1 and j0 == j1:
            return (self.rects[i] for i in self.bins[j0 * _BINS + i0])
        if (i1 - i0 + 1) * (j1 - j0 + 1) > 64:
            return self.rects
        indices = set()
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                indices.update(self.bins[j * _BINS + i])
        return (self.rects[i] for i in indices)

    def clear(self, a, b):
        if not self.fits:
            return False
        if b < a:
            a, b = b, a
        ax, ay = a
        bx, by = b
        x0, y0, x1, y1 = self.bounds
        left, right = min(ax, bx), max(ax, bx)
        bottom, top = min(ay, by), max(ay, by)
        if left < x0 or right > x1 or bottom < y0 or top > y1:
            return False
        radius = self.radius
        left, right = left - radius, right + radius
        bottom, top = bottom - radius, top + radius
        dx, dy = bx - ax, by - ay
        length = hypot(dx, dy)
        for rect in self._candidates(left, bottom, right, top):
            rx0, ry0, rx1, ry1 = rect
            if rx0 <= right and rx1 >= left and ry0 <= top and ry1 >= bottom:
                if _hits_rect(ax, ay, bx, by, dx, dy, length, radius, rect):
                    return False
        return True


def clear_segment(a, b, bounds, rects, radius):
    """Return whether the entire swept disk fits in bounds and misses rects.

    A zero-length segment tests a single disk. Malformed input raises
    ValueError; a valid segment outside the allowed region returns False.
    Near numerical tangencies, obstacle clearance is conservative.
    """
    world = ClearanceMap(bounds, rects, radius)
    return world.clear(_values(a, 2, "a"), _values(b, 2, "b"))


def _distance(a, b):
    return hypot(b[0] - a[0], b[1] - a[1])


def _axis(lo, hi, count):
    if not count:
        return [lo]
    span = hi - lo
    return [lo + span * (i / count) for i in range(count)] + [hi]


def _search(world, start, goal, resolution):
    x0, y0, x1, y1 = world.bounds
    span_x, span_y = x1 - x0, y1 - y0
    longest = max(span_x, span_y)
    if longest <= 0.0:
        return None
    xs = _axis(x0, x1, ceil((span_x / longest) * resolution))
    ys = _axis(y0, y1, ceil((span_y / longest) * resolution))
    nx, ny = len(xs), len(ys)
    goal_id = nx * ny
    occupancy = bytearray(goal_id)
    closed = bytearray(goal_id)
    distances = [float("inf")] * (goal_id + 1)
    parents = [-1] * (goal_id + 1)
    queue = []

    def point(node):
        y, x = divmod(node, nx)
        return xs[x], ys[y]

    def free(node, xy):
        if not occupancy[node]:
            occupancy[node] = 1 if world.clear(xy, xy) else 2
        return occupancy[node] == 1

    def links(endpoint):
        x, y = endpoint
        i = int(((x - x0) / span_x) * (nx - 1)) if span_x else 0
        j = int(((y - y0) / span_y) * (ny - 1)) if span_y else 0
        for iy in range(max(0, j - 1), min(ny, j + 3)):
            for ix in range(max(0, i - 1), min(nx, i + 3)):
                node = iy * nx + ix
                xy = xs[ix], ys[iy]
                if free(node, xy) and world.clear(endpoint, xy):
                    yield node, xy

    def relax(node, parent, cost, heuristic):
        if cost < distances[node]:
            distances[node] = cost
            parents[node] = parent
            heappush(queue, (cost + heuristic, heuristic, node, cost))

    exits = {node: _distance(xy, goal) for node, xy in links(goal)}
    if not exits:
        return None
    for node, xy in links(start):
        relax(node, -1, _distance(start, xy), _distance(xy, goal))

    while queue:
        _, _, node, cost = heappop(queue)
        if cost != distances[node]:
            continue
        if node == goal_id:
            route = [goal]
            node = parents[node]
            while node != -1:
                route.append(point(node))
                node = parents[node]
            route.append(start)
            route.reverse()
            return route
        if closed[node]:
            continue
        closed[node] = 1
        if node in exits:
            relax(goal_id, node, cost + exits[node], 0.0)
        y, x = divmod(node, nx)
        xy = xs[x], ys[y]
        for dx, dy in _MOVES:
            ix, iy = x + dx, y + dy
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            neighbor = iy * nx + ix
            next_xy = xs[ix], ys[iy]
            if closed[neighbor] or not free(neighbor, next_xy):
                continue
            if dx and dy:
                if not (free(y * nx + ix, (xs[ix], ys[y])) and
                        free(iy * nx + x, (xs[x], ys[iy]))):
                    continue
            if world.clear(xy, next_xy):
                relax(neighbor, node, cost + _distance(xy, next_xy),
                      _distance(next_xy, goal))
    return None


def _simplify(world, route):
    result = [route[0]]
    previous = route[0]
    for i in range(1, len(route)):
        xy = route[i]
        if not world.clear(result[-1], xy):
            result.append(previous)
        previous = xy
    result.append(route[-1])
    return result


def plan_path(start, goal, bounds, rects, radius):
    """Return collision-free (x, y) waypoints, with unsnapped endpoints.

    Uses bounded A* on successively finer grids (at most 256 intervals
    along the longer axis), then shortcuts with swept-disk tests. Raises
    ValueError for invalid inputs, blocked endpoints, or no path found
    within that resolution. Very narrow routes can be missed.
    """
    start = _values(start, 2, "start")
    goal = _values(goal, 2, "goal")
    world = ClearanceMap(bounds, rects, radius)
    return _plan(world, start, goal, _GRID_RESOLUTIONS)


def _plan(world, start, goal, resolutions):
    if not world.clear(start, start):
        raise ValueError("start is blocked or outside the usable bounds")
    if not world.clear(goal, goal):
        raise ValueError("goal is blocked or outside the usable bounds")
    if start == goal:
        return [start]
    if world.clear(start, goal):
        return [start, goal]
    world.build_index()
    for resolution in resolutions:
        route = _search(world, start, goal, resolution)
        if route is not None:
            return _simplify(world, route)
    raise ValueError("no collision-free path found within the grid resolution")
