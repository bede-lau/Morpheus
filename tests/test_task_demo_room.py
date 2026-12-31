import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline.training import task_demo_room, task_sequence
from pipeline.training.task_world import SimulatedWorld


def execute(folder, *, seed=None):
    place = task_demo_room.place()
    items = place.variation(seed)["semantic_objects"]
    room = SimulatedWorld(items, station=place, record=True)
    plan = None
    if seed is not None:
        saved = task_sequence.load(folder / "original.json")
        assert saved["status"] == "done" and saved["room"] == room.room
        plan = saved["plan"]
    path = folder / ("original.json" if seed is None else "replayed.json")
    run = task_sequence.start(task_demo_room.PROMPT, room, path, plan=plan)
    assert run.status == "ready", run.record["stop"]
    initial = run.record["objects"]["sponge"]["position"]
    observed = []
    act = room.act

    def watch(step, seen):
        observed.append((seen.t, seen.objects["sponge"]["position"]))
        return act(step, seen)

    room.act = watch
    if seed is None:

        def nudge(record):
            if record["steps"][0]["state"] != "verified":
                return
            run.listen = None
            sponge = room.bench.model.body("prop_2").id
            room.data.xfrc_applied[sponge, 0] = -0.55
            room._wait(0.05)
            room.data.xfrc_applied[sponge, 0] = 0.0
            room._wait(0.3)

        run.listen = nudge
    final = run.go()
    assert final["status"] == "done", (final["stop"], room.attempts)
    assert len(room.frames) > 0
    assert [row["step"] for row in room.attempts] == [1, 2]
    for row in room.attempts:
        evidence = row["evidence"]
        assert row["how"] == "lifted" and row["ok"] and row["commands"] > 0
        assert evidence["carried"] and evidence["released"] and evidence["relation"]
        assert evidence["settle_m"] < 0.003
    assert all(room.grader.finished(run.plan, room.data))
    assert observed[0][0] < final["steps"][0]["verified_t"] < observed[1][0]
    assert observed[1][1] == pytest.approx(final["steps"][1]["start"])
    if seed is None:
        assert np.linalg.norm(np.subtract(initial, observed[1][1])) > 0.01
    return {
        "initial_sponge": initial,
        "steps": final["steps"],
        "attempts": room.attempts,
        "observed": observed,
        "frames": len(room.frames),
    }


def test_physical_demo_and_fresh_process_changed_layout_replay(tmp_path):
    first = execute(tmp_path)
    second = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=420,
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
    )
    assert second.returncode == 0, second.stderr
    replay = json.loads(second.stdout)
    assert (
        np.linalg.norm(np.subtract(first["initial_sponge"], replay["initial_sponge"]))
        > 0.003
    )
    (tmp_path / "evidence.json").write_text(
        json.dumps({"original": first, "replay": replay})
    )


@pytest.mark.parametrize("case", ["absent", "ambiguous", "wrong_colour", "missing_destination"])
def test_demo_refuses_unresolved_objects_before_motion(tmp_path, case):
    place = task_demo_room.place()
    items = list(place.items)
    if case == "absent":
        items.pop(0)
    elif case == "ambiguous":
        items.append(dict(items[0], xy=(1.29, .78), ident="other"))
    elif case == "wrong_colour":
        items[0] = dict(items[0], rgba=(.89, .07, .18, 1.))
    else:
        items.pop(3)
    room = SimulatedWorld(items, station=place)
    run = task_sequence.start(task_demo_room.PROMPT, room, tmp_path / "run.json")
    assert run.status == "refused"
    assert run.record["stop"]["code"] == ("ambiguous" if case == "ambiguous" else "absent")
    assert room.commands == 0 and not room.attempts


def test_demo_refuses_missing_view_without_commands(tmp_path):
    place = task_demo_room.place()
    room = SimulatedWorld(place.items, station=place, hook=lambda frame: None)
    run = task_sequence.start(task_demo_room.PROMPT, room, tmp_path / "blind.json")
    assert run.status == "refused"
    assert run.record["stop"]["code"] in task_sequence.NEVER_RESUMED
    assert room.commands == 0 and not room.attempts


def test_replay_uses_pose_at_frame_time_without_advancing_live_physics():
    import copy

    import mujoco as mj

    from pipeline.training.kitchen_manipulation_physics import WRIST

    place = task_demo_room.place()
    world = SimulatedWorld(place.items, station=place, record=True)
    model, data = world.bench.model, world.data
    # Between controller updates mj_step integrates qpos before refreshing
    # body and geometry transforms. The moving mug and wrist expose the lag.
    data.qvel[model.jnt_dofadr[model.body_jntadr[world.bench.props[0]]]] = 0.15
    data.qvel[model.joint(WRIST).dofadr[0]] = 1.0
    mj.mj_step(model, data)
    before = copy.copy(data)
    expected = copy.copy(data)
    mj.mj_forward(model, expected)
    assert not np.array_equal(expected.xpos, before.xpos)

    published = []
    world.on_frame = published.append
    world._keep("park")
    for field in ("qpos", "qvel", "xpos", "xquat", "geom_xpos", "geom_xmat", "ctrl", "qacc_warmstart"):
        np.testing.assert_array_equal(getattr(data, field), getattr(before, field))
    assert data.time == before.time
    assert published == world.frames
    assert published == [world.bench.frame(expected, 0, 1, "park", before.time)]


if __name__ == "__main__":
    print(json.dumps(execute(Path(sys.argv[1]), seed=907)))
