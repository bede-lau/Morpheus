"""Native corner following, independent of the scan importer and path planner."""
import math
import xml.etree.ElementTree as ET

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st

from pipeline.training.learning import Program, train
from pipeline.training.environment import Environment
from pipeline.training.physics import ASSETS, World
from pipeline.training.steering import Route
from pipeline.training.trial import Trial, _sweep_evidence, evaluate


def segment_distance(a, b, point):
    x, y = b[0] - a[0], b[1] - a[1]
    dot = (point[0] - a[0]) * x + (point[1] - a[1]) * y
    t = min(1., max(0., dot / max(1e-12, x*x + y*y)))
    return math.dist(point, (a[0] + t*x, a[1] + t*y))


class Corridor:
    kind, arm, table = "scan", False, .67

    def __init__(self, shape="S"):
        self.path = [[0., 0.], [1.4, 0.], [1.4, 1.45]]
        self.posts = [[.68, .68]]
        if shape == "S":
            self.path.append([2.8, 1.45])
            self.posts.append([2.15, .76])
        self.goals = {"home": self.path[0], "desk": self.path[-1]}
        self.calls = []

    def xy(self, point):
        return [4. - point[1], 2. + point[0]]

    def add_geometry(self, world):
        for i, (x, y) in enumerate(self.posts):
            ET.SubElement(world, "geom", type="cylinder", name=f"room_post_{i}",
                          pos=f"{x} {y} .65", size=".12 .65")

    def validate(self, request, steps):
        assert all(s in self.goals or s == "wait1" for s in steps)

    def clear(self, a, b):
        return all(segment_distance(a, b, post) >= .12 + .45 for post in self.posts)

    def route(self, start, label):
        self.calls.append((start, label))
        path = self.path if label == "desk" else self.path[::-1]
        if math.dist(start, path[-1]) < .15:
            return [start, path[-1]]
        i = min(range(len(path) - 1), key=lambda i: segment_distance(path[i], path[i+1], start))
        return [start, *path[i+1:]]


@given(st.floats(-math.pi, math.pi), st.floats(-1, 1), st.floats(-1, 1),
       st.sampled_from(["g1", "go2"]))
def test_heading_wrap_and_command_bounds(yaw, speed, turn, robot):
    room, point = Corridor(), np.array([.1, -.05])
    route = Route(room, point, "desk")
    assert route.features(point, yaw) == pytest.approx(route.features(point, yaw + math.tau))
    v, omega, lateral = route.commands(robot, point, yaw, [speed, turn], 1.)
    assert abs(v) <= .44 and abs(omega) <= .9 and abs(lateral) <= .28
    assert route.distance(point) > math.dist(point, room.goals["desk"])


@pytest.mark.parametrize("path", [
    [], [[0., 0.], [float("nan"), 1.]], [[.2, 0.], [2.8, 1.45]],
    [[0., 0.], [1.4, 0.]], [[0., 0.], [2.8, 1.45]],
])
def test_invalid_replans_rejected(path):
    room = Corridor()
    room.route = lambda *_: path
    with pytest.raises(ValueError):
        Route(room, np.zeros(2), "desk")


@pytest.fixture(scope="module", params=["go2", "g1"])
def walker(request):
    robot = request.param
    if not (ASSETS / robot / ("motion.pt" if robot == "g1" else "policy.onnx")).exists():
        pytest.skip("Prepare the pinned native locomotion models")
    torch.set_num_threads(1)
    program = Program(1.55, .6, .05, 32, 6, .0003,
                      dict(progress=6., distance=-.2, effort=-.02, settled=.3))
    actor = train(robot, program, 7, lambda _: None, lambda: None,
                  steps=["desk", "home"], targets={"desk": 1.4, "home": 0.})
    return robot, actor, program


@pytest.mark.parametrize("shape,seed", [("L", 124), ("S", 125)])
def test_native_detour_hold_and_return(walker, shape, seed):
    robot, actor, program = walker
    room = Corridor(shape)
    world = World(robot, "scan", room=room)
    steps = ["desk", "wait1", "home"]
    trial = Trial(world, actor, program, steps, seed)
    assert len(world.room_geoms) == len(room.posts)
    assert not room.clear(*room.goals.values())
    assert trial.frame()["path"] == room.path
    assert trial.frame()["targetXY"] == room.xy(room.goals["desk"])
    assert trial.remaining_distance() > trial.error
    assert trial.tick(allow_step=lambda: False) is False and world.d.time == 0.
    corners = set()
    nudged_at_corner = False
    for tick in range(7500):
        if trial.status != "running":
            break
        if tick == 90:
            trial.change("nudge", 1 if seed % 2 else -1)
            assert world.impulse
        if tick == 110:
            trial.change("slower")
        if (not nudged_at_corner and trial.action == "home"
                and math.dist(trial.point(), room.path[-2]) < .15):
            trial.change("nudge", -1 if seed % 2 else 1)
            nudged_at_corner = True
        before = trial.point().copy()
        trial.tick()
        assert math.dist(trial.point(), before) < .04
        assert room.clear(before, trial.point())
        for i, point in enumerate(room.path[1:-1]):
            if math.dist(trial.point(), point) <= .12:
                corners.add((trial.action, i))
    assert trial.status == "passed", trial.report()
    assert nudged_at_corner
    assert corners == {(action, i) for action in ["desk", "home"] for i in range(len(room.path) - 2)}
    assert any(r["cause"] == "post-nudge pose" and math.dist(r["from_xy"], [0, 0]) > .1
               for r in trial.replans)
    assert [c["action"] for c in trial.completed] == steps
    for row in trial.completed:
        assert row["goal"] == room.goals[row["destination"]]
        assert math.dist(row["actual"], row["goal"]) <= .145
        assert not row["contact"]
    assert trial.completed[1]["hold"] == 1.


@pytest.mark.parametrize("intervene", [False, True])
def test_blocked_replan_stops_before_next_step(walker, intervene):
    robot, actor, program = walker
    room = Corridor()
    world = World(robot, "scan", room=room)
    trial = Trial(world, actor, program, ["desk"], 124)
    for _ in range(70):
        trial.tick()
    now = world.d.time
    room.posts.append([1., 0.])
    if intervene:
        trial.change("nudge")
    trial.tick()
    assert trial.status == "failed" and world.d.time == now
    assert not world.command.any() and not world.d.ctrl.any() and not world.impulse
    assert not trial.completed


def test_stalled_policy_cannot_pass_on_controller_drift(walker):
    robot, _, program = walker
    world = World(robot, "scan", room=Corridor())
    trial = Trial(world, lambda _: torch.zeros(2), program, ["desk"], 124)
    for _ in range(750):
        if trial.status != "running":
            break
        trial.tick()
    assert trial.status == "failed" and not trial.completed
    assert [replan["cause"] for replan in trial.replans] == ["no progress"]
    assert "wider route" in trial.reason


def test_native_scan_planner_slalom(walker):
    """Alternating dividers force turns around a measured wall and unknown floor."""
    robot, actor, program = walker
    room = Environment(robot, dict(
        version=2, units="m", name="Slalom", scaleConfirmed=True, headingDegrees=90,
        bounds=[0., 0., 6., 4.], start=[.75, 1.9], stops={"desk": [5.3, 1.9]},
        obstacles=[[1.65, 0., 1.85, 2.35, 1.6]], unknown=[[3.9, 1.65, 4.1, 4.]]))
    assert not room.clear(room.goals["home"], room.goals["desk"])
    world = World(robot, "scan", room=room)
    trial = Trial(world, actor, program, ["desk", "wait1", "home"], 2141)
    assert len(trial.frame()["path"]) >= 4
    for tick in range(6000):
        if trial.status != "running":
            break
        if tick == 90:
            trial.change("nudge")
        if tick == 110:
            trial.change("slower")
        before = trial.point().copy()
        trial.tick()
        assert room.clear(before, trial.point())
    assert trial.status == "passed", trial.report()
    assert trial.phase == "return"
    assert trial.completed[0]["goalXY"] == pytest.approx([5.3, 1.9])
    assert trial.completed[-1]["goalXY"] == pytest.approx(room.origin)


def test_verified_sweep_uses_measured_ticks(walker, monkeypatch):
    robot, actor, program = walker
    room = Corridor("L")
    world = World(robot, "scan", room=room)
    row = evaluate(world, actor, program, ["desk"], 109, "combined")
    assert row["status"] == "passed" and row["sweepClear"]
    assert row["sweptTicks"] == round(row["seconds"] / .02)
    assert row["traveledM"] > math.dist(*room.goals.values())

    # Make only the historical path invalid after a successful terminal hold.
    original = Trial.tick

    def invalidate_after_hold(self, **options):
        original(self, **options)
        if self.status == "passed":
            room.posts.append([.7, 0.])

    monkeypatch.setattr(Trial, "tick", invalidate_after_hold)
    row = evaluate(world, actor, program, ["desk"], 109, "combined")
    assert row["completed"] and row["status"] == "failed" and not row["sweepClear"]
    assert row["sweptTicks"] < round(row["seconds"] / .02)


@pytest.mark.parametrize("trace,seconds", [
    ([[0., 0.], [.6, 0.]], .02),
    ([[0., 0.], [.01, 0.]], .04),
    ([[0., 0.], [float("nan"), 0.]], .02),
])
def test_sweep_rejects_jumps_missing_ticks_and_invalid_poses(trace, seconds):
    assert not _sweep_evidence(Corridor(), trace, seconds, lambda: None)["sweepClear"]
