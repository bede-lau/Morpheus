"""Check capture arguments, chronology and measured masks without a renderer."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/render-two-gaps.py"))


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("camera", api["VIEWS"])
def test_forward_camera_motion(camera, n):
    path = api["offsets"](camera, n)
    assert len(path) == 65
    assert np.all(np.diff(path) > 1e-5)
    assert path[39] < path[40] < path[56] < path[-1]
    assert not np.allclose(path[40:], path[38:13:-1])


@pytest.mark.parametrize("camera", api["VIEWS"])
def test_oblique_sweeps_are_smooth_bounded_and_separate(camera):
    offsets = api["offsets"]
    original = np.concatenate([offsets(camera, n) for n in (0, 1)])
    extent = original.max()
    for n in (0, 1):
        path = offsets(camera, n, route="oblique")
        assert len(path) == 65
        assert np.max(np.abs(path)) <= 0.9 * extent
        assert np.all(np.diff(path) > 1e-5)
        assert np.max(np.abs(np.diff(path, n=2))) < 0.001 * extent
        assert np.min(np.abs(path[:, None] - original)) > 0.001 * extent


@pytest.mark.parametrize("route", ["default", "oblique"])
def test_swap_and_restore_preserve_third_slot_and_pose(route):
    initial = np.arange(21, dtype=float).reshape((3, 7))
    poses = initial.copy()
    for t in range(65):
        api["arrange"](t, poses, initial, route=route)
        slots = [1, 0, 2] if 29 <= t < 50 else [0, 1, 2]
        if route == "oblique":
            assert np.max(np.abs(poses[:, 0] - initial[slots, 0])) <= 0.00251
            assert not np.array_equal(poses[:, 0], initial[slots, 0])
        else:
            assert np.array_equal(poses[:, 0], initial[slots, 0])
        assert np.array_equal(poses[:, 2:], initial[:, 2:])
        for i, start in enumerate((4, 9, 14)):
            expected = t >= start and (i == 2 or not (23 <= t < 29 or 50 <= t < 56))
            assert api["visible"](t, i) == expected
            assert (abs(poses[i, 1] - initial[slots[i], 1]) < 0.01) == expected


@pytest.fixture
def fake_camera(monkeypatch):
    calls = []

    def fixture(args):
        calls.append(args)
        for t in range(len(args.motion)):
            rgb = np.full((8, 31, 3), t, dtype=np.uint8)
            masks = np.zeros((3, 8, 31), bool)
            for i in range(3):
                if api["visible"](t, i):
                    left = (t + i * 10) % 25
                    masks[i, 2:5, left : left + 3] = True
            yield rgb, masks

    monkeypatch.setattr(
        runpy, "run_path", lambda _: {"robot": fixture, "kitchen": fixture}
    )

    def snapshot(rgb):
        def save(path, **kwargs):
            assert int(path.stem) == rgb[0, 0, 0]
            path.touch()

        return SimpleNamespace(save=save)

    monkeypatch.setattr(api["Image"], "fromarray", snapshot)
    return calls


@pytest.mark.parametrize("route", ["default", "oblique"])
def test_cli_captures_actual_masks_once_per_timestamp(tmp_path, fake_camera, route):
    api["main"](
        [
            "--root",
            str(tmp_path),
            *(["--route", route] if route != "default" else []),
            "--objects",
            *list("abcdef"),
            "--textures",
            "--views",
            "go2",
            "pantry",
            "iiwa",
            "so101",
            "panda",
            "--sets",
            "1",
            "--robosuite",
            "robot",
            "--panda",
            "panda",
            "--so101",
            "arm",
        ]
    )
    assert len(fake_camera) == 5
    for args in fake_camera:
        folder = tmp_path / f"{args.scene}-1"
        truth = json.loads((folder / "truth.json").read_text())
        assert len(list(folder.glob("*.png"))) == 65
        assert truth["objects"] == list("def") and args.textures
        assert truth["independent_trajectory"] and "replay" not in truth
        assert truth["return_frame"] == 29 and truth["second_return_frame"] == 56
        assert truth["camera_offsets"] == list(args.camera_offsets)
        assert truth.get("route", "default") == route
        assert np.array_equal(
            args.camera_offsets, api["offsets"](args.scene, 1, route=route)
        )
        initial = np.zeros((3, 3))
        poses = initial.copy()
        args.arrange(18, poses, initial)
        assert bool(poses[:, 0].any()) == (route == "oblique")
        assert len(truth["frames"]) == 65
        for t, boxes in enumerate(truth["frames"]):
            for i, box in enumerate(boxes):
                left = (t + i * 10) % 25
                assert box == ([left, 2, left + 3, 5] if api["visible"](t, i) else None)
    with pytest.raises(FileExistsError):
        api["render"](tmp_path, None, "go2", 1)


@pytest.mark.parametrize("bad", ["hidden", "extra", "short", "mask"])
def test_damaged_capture_never_publishes_truth(tmp_path, monkeypatch, bad):
    def camera(args):
        masks = np.zeros((3, 2, 2), bool)
        if bad == "hidden":
            masks[0, 0, 0] = True
        if bad == "extra":
            masks = masks[:2]
        if bad == "mask":
            masks = masks[:, :, :1]
        if bad != "short":
            yield np.zeros((2, 2, 3), np.uint8), masks

    monkeypatch.setattr(runpy, "run_path", lambda _: {"robot": camera})
    with pytest.raises((RuntimeError, ValueError)):
        api["render"](tmp_path, None, "go2", 0)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("view", ["panda", "so101", "iiwa"])
def test_missing_camera_assets_rejected(view, tmp_path):
    with pytest.raises(SystemExit):
        api["main"](["--root", str(tmp_path), "--views", view])


def test_invalid_route_cannot_silently_use_default(tmp_path):
    with pytest.raises(SystemExit):
        api["main"](["--root", str(tmp_path), "--views", "go2", "--route", "missing"])
    with pytest.raises(ValueError, match="Unknown camera route"):
        api["render"](tmp_path, None, "go2", 1, route="missing")
    assert not list(tmp_path.iterdir())


def _request(frame, ident=1):
    return {"id": ident, "start": 0, "frame": frame, "box": [1, 2, 3, 4]}


def test_detail_plan_routes_all_profiles_without_changing_native(tmp_path, monkeypatch):
    root, archive = tmp_path / "regenerated", tmp_path / "archive"
    routed = []

    def sensor(args):
        frames = getattr(args, "detail_frames", ())
        routed.append((args.scene, frames))
        assert args.textures and args.arrange.keywords["route"] == "oblique"
        if frames:
            assert args.rgbd_folder != root / f"{args.scene}-0"
            assert not (root / f"{args.scene}-0").exists()
        for t in range(65):
            rgb = np.full((8, 31, 3), t, dtype=np.uint8)
            masks = np.zeros((3, 8, 31), bool)
            for i in range(3):
                if api["visible"](t, i):
                    masks[i, 2:5, 3 * i : 3 * i + 3] = True
            if t in frames:
                high = np.full((24, 93, 3), t + 1, np.uint8)
                Image.fromarray(high).save(args.rgbd_folder / f"detail-{t}.png")
            yield rgb, masks

    monkeypatch.setattr(
        runpy, "run_path", lambda _: {"robot": sensor, "kitchen": sensor}
    )
    args = [
        "--views",
        *api["VIEWS"],
        "--sets",
        "0",
        "--so101",
        "arm",
        "--panda",
        "panda",
        "--robosuite",
        "robots",
        "--textures",
        "--route",
        "oblique",
    ]
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                f"{camera}-0": []
                if camera == "go2"
                else [_request(8), _request(8, 2), _request(12)]
                for camera in api["VIEWS"]
            }
        )
    )
    api["main"](["--root", str(archive), *args])
    api["main"](["--root", str(root), *args, "--detail-plan", str(plan)])
    assert len(api["VIEWS"]) == 10
    assert routed == [(camera, ()) for camera in api["VIEWS"]] + [
        (camera, () if camera == "go2" else (8, 12)) for camera in api["VIEWS"]
    ]
    for camera in api["VIEWS"]:
        folder = root / f"{camera}-0"
        native = archive / folder.name
        assert all(
            (folder / p.name).read_bytes() == p.read_bytes() for p in native.iterdir()
        )
        assert sorted(p.name for p in folder.glob("detail-*.png")) == (
            [] if camera == "go2" else ["detail-12.png", "detail-8.png"]
        )
    with pytest.raises(FileExistsError):
        api["main"](["--root", str(root), *args, "--detail-plan", str(plan)])


@pytest.mark.parametrize(
    "data",
    [
        "{",
        "null",
        '{"go2-0":[],"go2-0":[]}',
        "{}",
        '{"go2-1":[]}',
        *[
            json.dumps({"go2-0": items})
            for items in (
                0,
                [_request(65)],
                [_request(-1)],
                [_request(True)],
                [_request(1.0)],
                [_request(1), _request(1)],
                [_request(t) for t in range(1, 26)],
                [{"frame": 3}],
                [{**_request(3), "box": [0, 0, float("nan"), 4]}],
            )
        ],
    ],
)
def test_invalid_detail_plans_publish_nothing(tmp_path, monkeypatch, data):
    plan, root = tmp_path / "plan.json", tmp_path / "capture"
    plan.write_text(data)
    monkeypatch.setattr(
        runpy, "run_path", lambda _: pytest.fail("invalid plan loaded renderer")
    )
    with pytest.raises(SystemExit):
        api["main"](
            [
                "--root",
                str(root),
                "--views",
                "go2",
                "--sets",
                "0",
                "--detail-plan",
                str(plan),
            ]
        )
    assert not root.exists()


def test_missing_requested_detail_never_publishes(tmp_path, fake_camera):
    with pytest.raises(FileNotFoundError, match="detail-8.png"):
        api["render"](tmp_path, None, "go2", 0, detail_frames=(8,))
    assert not list(tmp_path.iterdir())
