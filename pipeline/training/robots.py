"""The robots that can run a typed manipulation request. Add one here and it gets the whole pipeline.

docs/ADDING_A_ROBOT.md lists the steps and tests/test_rig_contract.py holds every entry to the same contract.
"""
from dataclasses import dataclass
from typing import Callable

from .policy_interface import Rig


@dataclass(frozen=True)
class Robot:
    name: str               # what a request and a saved skill call it
    label: str
    rig: Rig                # all that the policy learns about the robot
    bench: Callable         # scene variation -> simulation, see So101Bench
    pose: Callable          # station -> base-to-camera transform, or None for the G1's own head camera
    to_base: Callable       # world position -> base frame, for graders and scene builders only
    volume: tuple | None = None     # box in the base frame where objects may be, None for the G1's
    replaced: tuple | None = None   # box where the simulation replaces the scanned room, None for the G1's


def _g1():
    from .kitchen_manipulation_physics import ManipulationBench
    from .policy_rig import G1, to_base
    from .vision_camera import mount

    return Robot("g1","Unitree G1",G1,lambda variation:ManipulationBench([dict(type="lift")],variation,wrist_yaw=True),
                 lambda place:None if place.camera is None else mount(*place.camera),to_base)


def _so101():
    from .so101_bench import REPLACED, So101Bench, camera_pose, to_base
    from .so101_rig import SO101
    from .vision_perception import WORK_VOLUMES

    return Robot("so101","SO-101",SO101,So101Bench,camera_pose,to_base,WORK_VOLUMES["so101"],REPLACED)


_ROBOTS = {"g1":_g1,"so101":_so101}
NAMES = tuple(_ROBOTS)


def get(name="g1"):
    if name not in _ROBOTS:
        raise ValueError("Unknown robot. Choose "+" or ".join(NAMES)+".")
    return _ROBOTS[name]()


def cameras(robot, bench, place, *, tracker, phase="policy", hook=None, publish=False):
    """The tracking camera, with its full-resolution sensor, for one episode."""
    from .semantic_perception import LABEL
    from .vision_camera import HeadCamera
    from .vision_verifier import CameraRun

    pose = robot.pose(place)
    sensor = HeadCamera(bench.model,kitchen=place.kitchen,manipulating=True,visuals=bench.visuals,scale=4,pose=pose)

    def placed(calibration):
        if robot.volume is not None:
            calibration["work_volume"] = robot.volume
        return tracker(calibration)

    camera = CameraRun(bench.model,(LABEL,),phase,hook,scene="manipulation",publish=publish,tracker=placed,
                       visuals=bench.visuals,recognition_sensor=sensor,pose=pose,backdrop=place.kitchen)
    if robot.replaced is not None:
        camera.sensor.replaced = sensor.replaced = robot.replaced
    return camera
