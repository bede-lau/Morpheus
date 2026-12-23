"""Global association and motion tracking in a fixed two-dimensional frame."""

from math import hypot, inf, isfinite, sqrt


_MEASUREMENT_VAR = 0.03**2
_ACCEL_NOISE = 0.9
_MAX_COST = 2.0
_EXPIRE_MISSES = 12


def _assign(costs):
    """Maximize valid matches, then minimize their total cost (Hungarian)."""
    n = len(costs)
    if not n:
        return []
    m = len(costs[0])
    if not m:
        return [None] * n

    # A dummy column means unmatched. Its penalty dominates all valid costs.
    unmatched = (n + 1) * _MAX_COST
    width = m + n
    u, v = [0.0] * (n + 1), [0.0] * (width + 1)
    owner, previous = [0] * (width + 1), [0] * (width + 1)
    for i in range(1, n + 1):
        owner[0] = i
        minimum = [inf] * (width + 1)
        seen = [False] * (width + 1)
        col = 0
        while True:
            seen[col] = True
            row = owner[col]
            delta, next_col = inf, 0
            for j in range(1, width + 1):
                if seen[j]:
                    continue
                cost = costs[row - 1][j - 1] if j <= m else unmatched
                if cost is None:
                    cost = 2 * unmatched
                slack = cost - u[row] - v[j]
                if slack < minimum[j]:
                    minimum[j], previous[j] = slack, col
                if minimum[j] < delta:
                    delta, next_col = minimum[j], j
            for j in range(width + 1):
                if seen[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            col = next_col
            if not owner[col]:
                break
        while col:
            predecessor = previous[col]
            owner[col] = owner[predecessor]
            col = predecessor

    result = [None] * n
    for col in range(1, m + 1):
        row = owner[col]
        if row and costs[row - 1][col - 1] is not None:
            result[row - 1] = col - 1
    return result


class _Track:
    def __init__(self, track_id, detection):
        self.id = track_id
        self.x, self.y, self.r, self.h = detection
        self.vx = self.vy = 0.0
        self.pp, self.pv, self.vv = _MEASUREMENT_VAR, 0.0, 1.5**2
        self.missed, self.hits = 0, 1

    def predict(self, dt):
        self.x += dt * self.vx
        self.y += dt * self.vy
        self.pp += dt * (2 * self.pv + dt * (self.vv + _ACCEL_NOISE * dt / 3))
        self.pv += dt * (self.vv + _ACCEL_NOISE * dt / 2)
        self.vv += _ACCEL_NOISE * dt

    def costs(self, detections):
        gate = max(0.18, 4 * sqrt(self.pp + _MEASUREMENT_VAR))
        costs = []
        for x, y, r, h in detections:
            distance = hypot(x - self.x, y - self.y)
            if distance > gate:
                costs.append(None)
                continue
            shape = 0.22 * min(abs(r - self.r) / 0.30, 1.0)
            shape += 0.12 * min(abs(h - self.h) / 0.60, 1.0)
            costs.append((distance / gate) ** 2 + shape + 0.045 * self.missed)
        return costs

    def correct(self, detection):
        x, y, r, h = detection
        dx, dy = x - self.x, y - self.y
        innovation_var = self.pp + _MEASUREMENT_VAR
        kp, kv = self.pp / innovation_var, self.pv / innovation_var
        self.x += kp * dx
        self.y += kp * dy
        self.vx += kv * dx
        self.vy += kv * dy
        self.vv -= kv * self.pv
        self.pp, self.pv = kp * _MEASUREMENT_VAR, kv * _MEASUREMENT_VAR
        self.r += 0.25 * (r - self.r)
        self.h += 0.25 * (h - self.h)
        self.missed = 0
        self.hits += 1

    def snapshot(self):
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "vy": self.vy,
            "r": self.r,
            "h": self.h,
            "missed": self.missed,
            "hits": self.hits,
        }


class Tracks:
    """Track an unordered set of (x, y, radius, height) detections in metres.

    Call update once per frame, including empty frames, at dt seconds
    (default 0.06). The input coordinates must already share a fixed frame.
    Returns independent dictionaries sorted by ID. Positions and dimensions
    are in metres; vx and vy are in metres per second. IDs start at 1 and
    are never reused within an instance. A new track is reported immediately
    with zero velocity and hits=1; hits counts associated detections.

    missed counts consecutive frames without an association. Missed counts
    1–11 report predicted positions for uncertainty handling.
    The 12th consecutive miss deletes the track. Predictions
    assume constant velocity during occlusion. Non-finite tuples are skipped.
    """

    def __init__(self, dt=0.06):
        self._dt = float(dt)
        if not isfinite(self._dt) or self._dt <= 0:
            raise ValueError("dt must be finite and positive")
        self._next_id = 1
        self._tracks = []
        self.observations = {}

    def update(self, detections):
        """Process one frame and return visible and briefly coasted tracks."""
        valid = []
        for detection in detections:
            try:
                x, y, r, h = map(float, detection)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("each detection must contain four numeric values") from error
            if r>0 and h>0 and all(map(isfinite, (x, y, r, h))):
                valid.append((x, y, r, h))
        valid.sort()

        active = self._tracks
        for track in active:
            track.predict(self._dt)
        matches = _assign([track.costs(valid) for track in active])
        # Pair an RGB proposal with exactly the depth measurement that won
        # association. Coasting tracks have no image to classify this frame.
        self.observations = {}
        used = set()
        survivors = []
        for track, match in zip(active, matches):
            if match is None:
                track.missed += 1
            else:
                track.correct(valid[match])
                self.observations[track.id] = valid[match]
                used.add(match)
            if track.missed < _EXPIRE_MISSES:
                survivors.append(track)
        for i, detection in enumerate(valid):
            if i not in used:
                survivors.append(_Track(self._next_id, detection))
                self.observations[self._next_id] = detection
                self._next_id += 1
        self._tracks = survivors
        return [track.snapshot() for track in survivors]
