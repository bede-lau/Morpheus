"""Physical initial conditions for the pinned simulation models, before any optimizer."""
import math
import numpy as np

from .plan import validate, WAITS


def preflight(world, program, steps):
    """Run an unperturbed 200 ms reset probe. A Trial always resets independently."""
    arm = world.robot == "stretch"
    if not math.isfinite(program.distance) or not (.55 <= program.distance <= .58 if arm
                                                   else 1.4 <= program.distance <= 1.7):
        raise ValueError("Start distance outside the calibrated range.")
    if world.room is None or arm:
        validate(world.robot, world.prop, steps)
    else:
        world.room.validate(" ".join(steps), steps)
        if getattr(world.room,"kind",None)=="scan":
            if any(len(p)!=2 or not all(map(math.isfinite,p)) for p in world.room.goals.values()):
                raise ValueError("Invalid scan destination.")
        for action in steps:
            if action not in WAITS and not math.isfinite(world.room.targets.get(action, math.nan)):
                raise ValueError("A stop has no finite room position.")
    world.reset(program.distance)
    d, m = world.d, world.m
    floor = m.geom("floor").id
    start, obj = d.qpos[:2].copy(), world.obj.copy()
    support = False
    penetration = drift = 0.
    for tick in range(11):
        if tick:
            world.step()
        if (not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.ctrl, d.qacc, d.contact.dist))
                or d.warning.number.any() or not math.isclose(d.time, tick*.02, abs_tol=1e-8)):
            raise ValueError("Unstable or invalid reset state.")
        drift = max(drift, float(np.linalg.norm(d.qpos[:2]-start)))
        if drift > .05 or np.linalg.norm(world.obj-obj) > .02 or d.xmat[1,8] < .90:
            raise ValueError("Robot or object moved too far during the initial hold.")
        support = False
        prop_support = not world.has_prop
        for pair, dist in zip(d.contact.geom,d.contact.dist):
            if any(g in world.room_geoms for g in pair):
                raise ValueError("Robot starts in contact with a room obstacle.")
            if world.gid in pair:
                if (world.table_id if arm else floor) not in pair:
                    raise ValueError("Object starts in unintended contact.")
                prop_support = True
            elif floor in pair:
                support = True
            # The pinned Go2 feet settle about 13 mm into the compliant floor.
            allowance = .02 if world.robot=="go2" and floor in pair else .012
            if dist < -allowance:
                raise ValueError("Excessive contact penetration at reset.")
            penetration = max(penetration, -float(dist))
    if not support or not prop_support or world.touched or world.hit_table:
        raise ValueError("Missing support or premature contact during the initial hold.")
    return dict(robot=world.robot, seconds=round(d.time,3), maxDriftM=drift,
                maxPenetrationM=penetration, supported=True)
