import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pipeline.training import task_primitives
from pipeline.training.discovery_service import DiscoveryJobs, register_discovery
from pipeline.training.task_demo_room import PROMPT


def import_room(folder, *, visible_table=True, mug="blue mug", color=(0.18, 0.39, 0.83),
                second_blue_cylinder=False, diameter=0.058):
    if not (Path(__file__).resolve().parents[1] / ".morpheus/assets/g1/robot/g1_12dof.xml").is_file():
        pytest.skip("needs the G1 simulation model")
    jobs = DiscoveryJobs(folder)
    scan_folder = jobs.rooms.folder / "scans"
    scan_folder.mkdir(parents=True)
    points = np.asarray(
        [
            (x, y, 0.74)
            for x in np.linspace(-0.33, 0.33, 134)
            for y in np.linspace(-0.4, 0.4, 161)
        ],
        dtype="<f4",
    )
    pixels = np.zeros(
        len(points),
        dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)],
    )
    pixels["p"], pixels["s"], pixels["c"], pixels["q"] = (
        points,
        0.006,
        [160, 162, 166, 255],
        [255, 128, 128, 128],
    )
    # The scan must visually distinguish the tabletop from the otherwise identical grey fixtures.
    if visible_table:
        table = (np.abs(points[:, 0] + 0.05) < 0.07) & (np.abs(points[:, 1] - 0.08) < 0.07)
        pixels["p"][table, 2] = 0.785
        pixels["c"][table] = [120, 76, 39, 255]
    source = scan_folder / "cell.splat"
    source.write_bytes(pixels.tobytes())
    source = jobs.rooms.add_scan(source, source.name)

    def distance(axis, metres):
        end = [0.0, 0.0, 0.0]
        end[axis] = metres
        return {"a": [0.0, 0.0, 0.0], "b": end, "metres": metres}

    def box(ident, position, size, **extra):
        return dict(id=ident, position=position, size=size, type="box", **extra)

    def prop(label, xy, shape, size, mass, color):
        return {
            "id": label.replace(" ", "-"),
            "label": label,
            "position": [*xy, 0.74 + size[2] / 2],
            "dimensions": size,
            "shape": shape,
            "massKg": mass,
            "rgba": [*color, 1],
            "friction": [1, 0.01, 0.001],
            "reviewed": True,
        }

    return jobs.rooms.create(
        {
            "source": dict(
                source, fileName="cell.splat", axes={"up": "z"}, synthetic=True
            ),
            "calibration": {
                "base": np.eye(4).ravel().tolist(),
                "references": [distance(0, 1.0), distance(1, 1.2)],
                "check": distance(2, 0.9),
            },
            "environment": {
                "reviewed": True,
                "colliders": [
                    box("floor", [0, 0, -0.04], [5, 5, 0.08], role="floor"),
                    box("counter", [0, 0, 0.71], [0.66, 0.8, 0.06], role="surface"),
                    box(
                        "fixture-a",
                        [-0.02, -0.09, 0.7625],
                        [0.125, 0.125, 0.045],
                        name="Sink",
                    ),
                    box(
                        "fixture-b",
                        [-0.05, 0.08, 0.7625],
                        [0.14, 0.14, 0.045],
                        name="Table",
                    ),
                ],
            },
            "objects": [
                prop(
                    mug,
                    (0.05, -0.31),
                    "cylinder",
                    (diameter, diameter, 0.061),
                    0.10,
                    color,
                ),
                prop(
                    "sponge",
                    (0.05, 0.23),
                    "box",
                    (0.085, 0.054, 0.030),
                    0.035,
                    (0.83, 0.77, 0.23),
                ),
                prop(
                    "distractor",
                    (-0.17, 0.29),
                    "cylinder" if second_blue_cylinder else "box",
                    (0.050, 0.050 if second_blue_cylinder else 0.044, 0.046),
                    0.065,
                    color if second_blue_cylinder else (0.20, 0.66, 0.31),
                ),
            ],
        }
    )


async def execute(folder, room, digest, seed):
    jobs = DiscoveryJobs(folder)
    app = web.Application()
    register_discovery(app, "/api/training", jobs, asyncio.Lock(), lambda: jobs.active)
    async with TestClient(TestServer(app)) as client:
        response = await client.post(
            "/api/training/discovery",
            json={
                "room": room,
                "task": PROMPT,
                "room_digest": digest,
                "seed": seed,
                "robot": "g1",
            },
        )
        assert response.status == 202, await response.text()
        result = await response.json()
        await jobs.task
        result = jobs.read(result["id"])
    checkpoint = json.loads(
        (folder / "tasks" / f"{result['id']}-first.json").read_text()
    )
    assert result["status"] == "passed", (
        result.get("error"),
        result.get("stop"),
        result["revalidation"],
    )
    assert [s["state"] for s in result["steps"]] == ["verified", "verified"]
    assert result["matched_by"] == dict(
        zip(
            ("blue mug", "sink", "sponge", "table"),
            ("rgbd_description",) * 4,
        )
    )
    assert result["commanded_control_steps"] > 0 and result["frames"]
    assert checkpoint["steps"][0]["verified_t"] < checkpoint["steps"][1]["verified_t"]
    return {
        **{
            k: result[k]
            for k in ("source", "steps", "revalidation", "commanded_control_steps")
        },
        "frames": len(result["frames"]),
        "sponge_start": checkpoint["steps"][1]["start"],
    }


def test_imported_primitives_persist_and_replay(tmp_path):
    record = import_room(tmp_path)
    first = asyncio.run(execute(tmp_path, record["id"], record["digest"], 0))
    assert first["source"] == "vision_policy"
    replay = subprocess.run(
        [sys.executable, __file__, str(tmp_path), record["id"], record["digest"]],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
    )
    assert replay.returncode == 0, replay.stderr
    second = json.loads(replay.stdout)
    assert second["source"] == "saved_policy"
    assert (
        np.linalg.norm(np.subtract(first["sponge_start"], second["sponge_start"]))
        > 0.002
    )
    (tmp_path / "evidence.json").write_text(
        json.dumps({"initial": first, "replay": second})
    )


@pytest.mark.parametrize("label, color, suggested", [
    ("mug", (.8, .2, .2), False),
    ("blue mug", (.8, .2, .2), False),
    ("blue mug", (.18, .39, .83), True),
    ("mug", (.18, .39, .83), True),
    ("cup", (.18, .39, .83), False),
    ("red mug", (.18, .39, .83), False),
])
def test_example_needs_a_compatible_blue_mug(tmp_path, label, color, suggested):
    from pipeline.training.discovery_service import public_room

    record = import_room(tmp_path, mug=label, color=color)
    examples = public_room(record["id"], DiscoveryJobs(tmp_path).rooms)["step_examples"]
    assert (PROMPT in examples) == suggested


def test_example_withheld_if_the_reviewed_mug_does_not_fit_the_gripper(tmp_path):
    from pipeline.training.discovery_service import public_room

    record = import_room(tmp_path, mug="mug", diameter=0.096)
    room = public_room(record["id"], DiscoveryJobs(tmp_path).rooms)
    assert room["check"]["ready"] and PROMPT not in room["step_examples"]


def test_example_withheld_if_the_camera_cannot_distinguish_two_blue_cylinders(tmp_path):
    from pipeline.training.discovery_service import public_room

    record = import_room(tmp_path, mug="mug", second_blue_cylinder=True)
    assert PROMPT not in public_room(record["id"], DiscoveryJobs(tmp_path).rooms)["step_examples"]


def test_landmark_names_alone_cannot_select_indistinguishable_objects(tmp_path):
    from pipeline.training import room_manipulation, task_sequence
    from pipeline.training.task_world import SimulatedWorld

    record = import_room(tmp_path, visible_table=False)
    record, area = DiscoveryJobs(tmp_path).rooms.ready_cell(record["id"], record["digest"])
    place = room_manipulation.workplace(record, area=area)
    assert {"sink", "table"} <= place.landmarks.keys()
    world = SimulatedWorld(place.items, station=place)
    run = task_sequence.start(PROMPT, world, tmp_path / "indistinguishable.json")
    assert run.status == "refused" and run.record["stop"]["code"] in ("absent", "ambiguous")
    assert not world.commands


def test_support_contact_and_distance_cutoff_in_the_simulator():
    import mujoco as mj
    from pipeline.training.task_grader import TaskGrader
    from pipeline.training.task_plan import parse

    model = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="table" type="box" size=".2 .2 .02"/>
      <geom name="sink" type="box" size=".1 .1 .02" pos="2 0 0"/>
      <body pos="0 0 .0399"><freejoint/><geom name="item" type="box" size=".04 .03 .02"/></body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    bench = SimpleNamespace(model=model, parts={1: [model.geom("item").id]}, props=[1],
                            supports={model.geom("table").id})
    grader = TaskGrader(bench, [{"category": "sponge"}], landmarks={"table": ["table"], "sink": ["sink"]})
    assert grader.true(parse("Put the sponge on the table").steps[0], data)
    assert not grader.true(parse("Put the sponge beside the sink").steps[0], data)


def test_tabletop_cannot_be_a_handheld_sponge():
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 18), np.linspace(-0.1, 0.1, 18))
    face = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.02)))
    wide = SimpleNamespace(
        grasp_cloud=(face, 0.0),
        surface_rgb=np.tile([205, 185, 52], (x.size, 1)),
        large=False,
    )
    assert task_primitives.select(task_primitives.description("sponge"), [wide]) == (None, "absent")


def test_missing_and_duplicate_primitive_evidence():
    spec = task_primitives.description("blue mug")
    assert task_primitives.select(spec, []) == (None, "absent")
    angle = np.arange(60) * np.pi / 30
    face = np.stack(
        (0.04 * np.cos(angle), 0.04 * np.sin(angle), np.full(len(angle), 0.05)), axis=1
    )
    blue = SimpleNamespace(
        grasp_cloud=(face, 0.0),
        surface_rgb=np.tile([50, 110, 220], (60, 1)),
        large=False,
    )
    green = SimpleNamespace(
        grasp_cloud=(face, 0.0),
        surface_rgb=np.tile([50, 220, 90], (60, 1)),
        large=False,
    )
    assert task_primitives.select(spec, [blue, green])[0] is blue.grasp_cloud
    assert task_primitives.select(spec, [blue, blue]) == (None, "ambiguous")


if __name__ == "__main__":
    print(
        json.dumps(
            asyncio.run(execute(Path(sys.argv[1]), sys.argv[2], sys.argv[3], 908))
        )
    )
