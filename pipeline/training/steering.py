"""Waypoint following for scan rooms. All coordinates here are local metres."""
from __future__ import annotations

import math
import numpy as np


class Route:
    """Track a clearance-checked path without changing the task's scoring goal."""

    def __init__(self, room, start, label):
        self.room = room
        self.points = np.asarray(room.route(start.tolist(), label), dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 2 or not len(self.points)
                or not np.isfinite(self.points).all()
                or not np.isfinite(room.goals[label]).all()
                or math.dist(start, self.points[0]) > 1e-6
                or math.dist(room.goals[label], self.points[-1]) > 1e-6
                or not room.clear(start, start)
                or any(not room.clear(a, b) for a, b in zip(self.points, self.points[1:]))):
            raise ValueError("No clear route to this destination.")
        self.index = min(1, len(self.points) - 1)

    @property
    def final(self):
        return self.index == len(self.points) - 1

    def remaining(self, point):
        return [point, *self.points[self.index:]]

    def distance(self, point):
        points = self.remaining(point)
        return sum(math.dist(a, b) for a, b in zip(points, points[1:]))

    def advance(self, point):
        # A corner can only be cut when the entire next segment is observed free.
        while (not self.final and math.dist(point, self.points[self.index]) <= .105
               and self.room.clear(point, self.points[self.index + 1])):
            self.index += 1

    def features(self, point, yaw):
        # Express the approach as a forward task in the current segment's frame.
        # A fixed segment heading prevents chasing the bearing during a hold.
        target = self.points[self.index]
        leg = target - self.points[max(0, self.index - 1)]
        heading = math.atan2(leg[1], leg[0]) if math.hypot(*leg) > .145 else yaw
        error = math.remainder(yaw - heading, math.tau)
        return [min(.9, math.dist(point, target)), 0., max(-.55, min(.55, error))]

    def _margin_offset(self, point, target, leg, length):
        """Bias toward spare clearance where the planned line grazes a wall."""
        if length < .15 or math.dist(point, target) < .10:
            return 0.
        direction = leg / length
        along = max(0., min(length, float((target - point) @ direction)))
        start = target - along * direction
        end = start + min(.25, along) * direction
        # Probe both sides with the same swept-body check as the route. If
        # neither side has spare space, stay on the original verified line.
        left = .06 * np.array([-direction[1], direction[0]])
        free_left = self.room.clear(start + left, end + left)
        free_right = self.room.clear(start - left, end - left)
        if free_left == free_right:
            return 0.
        shift = left if free_left else -left
        return shift if self.room.clear(point, end + shift) else 0.

    def commands(self, robot, point, yaw, action, scale):
        """Project learned speed toward the waypoint using the measured body pose."""
        target = self.points[self.index]
        # Aim at a short lookahead on the segment to correct lateral drift
        # promptly, rather than waiting until the far end of a long leg.
        leg = target - self.points[max(0, self.index - 1)]
        ux, uy = leg
        length = math.hypot(ux, uy)
        dx, dy = target - point + self._margin_offset(point, target, leg, length)
        if length > .32:
            fraction = min(1., max(0., (dx * ux + dy * uy - .32 * length) / length**2))
            dx, dy = dx - fraction * ux, dy - fraction * uy
        distance = math.hypot(dx, dy)
        g1 = robot == "g1"
        # Keep the stop envelope independent of policy excursions at a corner.
        speed = min(max(0., float(action[0])) * (.35 if g1 else .44) * scale,
                    1.6 * distance)
        c, s = math.cos(yaw), math.sin(yaw)
        factor = speed / max(distance, .015)
        forward = factor * (dx * c + dy * s)
        lateral = factor * (dy * c - dx * s)
        turn = .9 * float(action[1])
        # These pinned locomotion policies creep at zero command, particularly
        # Go2 during pivots. Fade the forward trim as normal walking resumes.
        if g1:
            forward -= .03 * max(0., 1 - abs(forward) / .25)
            lateral += .03
        else:
            forward -= .15 * max(0., 1 - abs(forward) / .25)
        return forward, turn, max(-.28, min(.28, lateral))
