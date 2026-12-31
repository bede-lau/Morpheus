"""Render one moving prop in a single simulated RGB camera, with evaluator-only labels.

No policy or hardware. A scripted translation, a two-frame disappearance and
a return test identity loss independently of any manipulation policy.
"""

import argparse
import json
import runpy
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Lateral displacement in metres. None moves the object outside the camera.
MOTION = (
    0.0,
    0.004,
    0.009,
    0.015,
    0.021,
    None,
    None,
    -0.018,
    -0.012,
    -0.006,
    0.0,
    0.005,
)


def _registered(args, t, rgb, depth, transform, fx, fy, cx, cy):
    """Save only camera observations. No target masks or simulator object poses."""
    np.savez(
        args.rgbd_folder / f"{t}.npz",
        rgb=rgb,
        depth=depth,
        intrinsics=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]),
        world_from_camera=transform,
    )


def _kitchen_inspection(camera, data, mount, pose, focal):
    """A second virtual eye. Leave the original sensor and scene intact."""
    eye = camera.offset_eye(0)
    eye._mount_transform = np.linalg.inv(mount) @ pose
    eye.projection = (
        focal,
        focal,
        (eye.width - 1) / 2,
        (eye.height - 1) / 2,
        *eye.projection[4:],
    )
    # A moved virtual eye also changes the rays used to exclude points
    # inside the manipulation volume during kitchen compositing.
    fx, fy, cx, cy, gx, gy = eye.projection
    eye.rays = (
        np.stack(np.broadcast_arrays((gx - cx) / fx, (gy - cy) / fy, 1.0), axis=-1)
        @ eye._mount_transform[:3, :3].T
    )
    frame = eye.capture(data, step=1, phase="search")
    if (
        frame.backdrop.get("fallback")
        or frame.backdrop.get("status") != "registered_scan"
    ):
        raise RuntimeError("The inspection requires a registered kitchen scan.")
    if not frame.backdrop.get("registered_kitchen"):
        # The optical crop may be completely filled by the foreground.
        # The caller can request a wider view from this same pose.
        return None
    return frame.rgb.copy()


def _robot_inspection(model, data, renderer, camera_name, pose, focal, height):
    """Re-render the frozen scene without advancing or commanding the robot."""
    i = model.camera(camera_name).id
    fovy = model.cam_fovy[i]
    position = data.cam_xpos[i].copy()
    rotation = data.cam_xmat[i].copy()
    try:
        model.cam_fovy[i] = 2 * np.rad2deg(np.arctan(height / (2 * focal)))
        data.cam_xpos[i] = pose[:3, 3]
        data.cam_xmat[i] = (pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])).ravel()
        renderer.update_scene(data, camera=camera_name)
        return renderer.render().copy()
    finally:
        model.cam_fovy[i] = fovy
        data.cam_xpos[i] = position
        data.cam_xmat[i] = rotation


def kitchen(args):
    from pipeline.training import local_props
    from pipeline.training import semantic_lift as lift
    from pipeline.training.vision_camera import HeadCamera

    grade = runpy.run_path(str(ROOT / "scripts/grade-camera-selection.py"))
    names = ["local-" + name for name in args.props]
    objects = lift.semantic_scene.scene(
        lift._seed(args.seed), categories=names, layout=args.scene
    )
    bench = lift.ManipulationBench(
        lift.goals(""), {"semantic_objects": objects, "object": {}, "hinge": {}}
    )
    data, _ = bench.reset()
    settings = {"kitchen": True, "manipulating": True, "visuals": bench.visuals}
    if getattr(args, "textures", False):
        settings["surface_maps"] = {
            f"prop_{i}": local_props.surface_map(
                name, objects[i]["local_mesh"].revision
            )
            for i, name in enumerate(names)
        }
    # Earlier simulation backends rendered the recognition sensor at a fixed 4x.
    scale = lift.recognition_scale() if hasattr(lift, "recognition_scale") else 4
    sensor = HeadCamera(bench.model, scale=scale, **settings)
    detail = None
    joint = data.joint(f"prop_free_{args.index}")
    origin = joint.qpos.copy()
    arrange = getattr(args, "arrange", None)
    if arrange:
        poses = [data.joint(f"prop_free_{i}").qpos for i in range(len(args.props))]
        initial = np.array(poses)
    offsets = getattr(args, "camera_offsets", None)
    for t, delta in enumerate(getattr(args, "motion", MOTION)):
        joint.qpos[:] = origin
        joint.qpos[1] += 5.0 if delta is None else delta
        if arrange:
            arrange(t, poses, initial)
        mj.mj_forward(bench.model, data)
        shift = (
            offsets[t]
            if offsets is not None
            else (0.012 * np.sin(0.7 * t) if args.camera_motion else None)
        )
        camera = sensor.offset_eye(shift) if shift is not None else sensor
        frame = camera.capture(data, step=t, phase="search")
        if t in getattr(args, "detail_frames", ()):
            if detail is None:
                detail = HeadCamera(
                    bench.model, scale=3 * sensor.pixel_scale, **settings
                )
            high = detail.offset_eye(shift) if shift is not None else detail
            if not np.allclose(high._mount_transform, camera._mount_transform):
                raise ValueError("Mismatched inspection camera")
            _save_detail(
                args, t, high.capture(data, step=t, phase="search").rgb, frame.rgb
            )
        if not frame.backdrop.get("registered_kitchen"):
            raise RuntimeError("A registered kitchen scan is required.")
        if t in getattr(args, "rgbd_frames", ()):
            mount = np.eye(4)
            mount[:3, :3] = data.xmat[camera.mount].reshape(3, 3)
            mount[:3, 3] = data.xpos[camera.mount]
            probe = getattr(args, "inspect_rgbd", None)
            if probe is not None:
                # Terminal inspection exposes registered observations and
                # a virtual capture callback. No masks or object state.
                yield (
                    frame.rgb,
                    probe(
                        frame.rgb,
                        frame.depth,
                        mount @ camera._mount_transform,
                        *camera.projection[:4],
                        capture=partial(_kitchen_inspection, camera, data, mount),
                    ),
                )
                return
            _registered(
                args,
                t,
                frame.rgb,
                frame.depth,
                mount @ camera._mount_transform,
                *camera.projection[:4],
            )
        if arrange:
            yield (
                frame.rgb,
                [
                    grade["render_target_mask"](
                        camera, data, frame, bench.model, bench.props[i]
                    )
                    for i in range(len(args.props))
                ],
            )
            continue
        mask = grade["render_target_mask"](
            camera, data, frame, bench.model, bench.props[args.index]
        )
        yield frame.rgb, mask


def arm(args):
    # Reuse the checksum-verified simulator, without loading the ACT checkpoint.
    ev = runpy.run_path(str(ROOT / "scripts/evaluate-so101-act.py"))
    env = ev["make_env"](args.so101.absolute(), 1)
    try:
        env.cameras = {"front": "front"}
        env.reset(seed=2931)
        state = env.unwrapped._world.data.qpos.copy()
    finally:
        env.close()
    spec = mj.MjSpec.from_file(str(args.so101 / "so101_tabletop.xml"))
    robot = mj.MjSpec.from_file(str(args.so101 / "robotstudio_so101/so101.xml"))
    spec.attach(robot, site="so101_mount", prefix="")
    return spec, state


def _save_detail(args, t, rgb, base):
    h, w = base.shape[:2]
    if rgb.shape != (3 * h, 3 * w, 3) or rgb.dtype != np.uint8:
        raise ValueError("Mismatched inspection resolution")
    Image.fromarray(rgb).save(args.rgbd_folder / f"detail-{t}.png", compress_level=1)


def _material(spec, name, surface):
    """GLB corners have independent UV indices, including at mesh seams."""
    uv, image = surface
    h, w = image.shape[:2]
    spec.add_texture(
        name=name,
        type=mj.mjtTexture.mjTEXTURE_2D,
        height=h,
        width=w,
        nchannel=3,
        data=image.ravel(),
    )
    material = spec.add_material(name=name, specular=0.05, emission=0.15)
    material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = name
    coords, indices = np.unique(uv.reshape(-1, 2), axis=0, return_inverse=True)
    return {"usertexcoord": coords.ravel(), "userfacetexcoord": indices.ravel()}


def robot(args):
    from pipeline.training.local_props import load

    dog = args.scene == "go2"
    stretch = args.scene == "stretch"
    panda = args.scene == "panda"
    wrist = getattr(args, "wrist", None)
    camera_name = "eye_in_hand" if panda or wrist else "front"
    if wrist:
        joint_pose, centre, spacing, prop_scale, _ = wrist
        spec = mj.MjSpec.from_file(str(args.robosuite / args.scene / "robot.xml"))
    elif panda:
        spec = mj.MjSpec.from_file(str(args.panda))
    elif stretch:
        spec = mj.MjSpec.from_file(str(ROOT / ".morpheus/assets/stretch/stretch.xml"))
        # A downward-tilted illustrative RGB mount at the navigation camera.
        spec.body("head_nav_cam").add_camera(
            name="front",
            pos=[0, 0, 0.10],
            xyaxes=[-1, 0, 0, 0, 0.61, 0.792],
            fovy=52,
        )
    elif dog:
        spec = mj.MjSpec.from_file(str(ROOT / ".morpheus/assets/go2/go2.xml"))
        # A simulated forward camera, offset from the base and pitched down.
        spec.body("base").add_camera(
            name="front",
            pos=[0.31, 0, 0.08],
            xyaxes=[0, -1, 0, 0.55, 0, 0.835],
            fovy=55,
        )
    if dog or stretch or panda or wrist:
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1], rgba=[0.27, 0.34, 0.36, 1]
        )
        spec.worldbody.add_light(pos=[0.35, -0.5, 1.6], dir=[0, 0.25, -1])
    else:
        spec, state = arm(args)
    rng = np.random.default_rng(args.seed)
    slots = rng.permutation(3)
    if not wrist:
        prop_scale = 0.128 if dog or stretch else 0.078
        if args.scene == "so101" and getattr(args, "miniature", False):
            prop_scale /= 3
    for i, name in enumerate(args.props):
        mesh = load("local-" + name)
        texture = {}
        appearance = {"rgba": [0.65, 0.65, 0.65, 1]}
        if getattr(args, "textures", False):
            from pipeline.training.local_props import surface_map

            material = f"camera_prop_{i}"
            texture = _material(
                spec, material, surface_map("local-" + name, mesh.revision)
            )
            appearance = {"material": material}
        v, faces = np.unique(
            mesh.triangles.reshape(-1, 3) * prop_scale,
            axis=0,
            return_inverse=True,
        )
        spec.add_mesh(
            name="test_" + name,
            uservert=v.flatten().tolist(),
            userface=faces.flatten().tolist(),
            **texture,
            inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        xyz = (
            [0.85, (slots[i] - 1) * 0.23, 0.001]
            if dog
            else [0.234, (slots[i] - 1) * 0.128, 0.001]
        )
        if stretch:
            xyz = [1.12, (slots[i] - 1) * 0.32, 0.001]
        elif panda:
            xyz = [0.44, (slots[i] - 1) * 0.17, 0.001]
        elif wrist:
            xyz = [centre[0], centre[1] + (slots[i] - 1) * spacing, 0.001]
        body = spec.worldbody.add_body(name=f"fixture_{i}", pos=xyz, mocap=True)
        body.add_geom(
            name=f"mesh_{i}",
            meshname="test_" + name,
            type=mj.mjtGeom.mjGEOM_MESH,
            **appearance,
            euler=[0, 0, float(rng.uniform(-55, 55))],
            contype=0,
            conaffinity=0,
        )
    if args.occlude:
        cover = spec.worldbody.add_body(name="occluder", mocap=True, pos=[0, 0, -5])
        cover.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.008, 0.073 if dog else 0.044, 0.105 if dog else 0.062],
            rgba=[0.31, 0.42, 0.32, 1],
            contype=0,
            conaffinity=0,
        )
    model = spec.compile()
    data = mj.MjData(model)
    if wrist:
        data.qpos[:] = joint_pose
    elif panda:
        data.qpos[:] = [0, -0.5, 0, -2, 0, 1.5, np.pi / 4]
    elif dog or stretch:
        data.qpos[:] = model.key("home").qpos
    else:
        data.qpos[:] = state
        for name in ("red_cube", "green_cube", "yellow_cube", "blue_cube", "box"):
            body = model.body(name)
            if body.jntnum[0]:
                data.qpos[model.jnt_qposadr[body.jntadr[0]] + 2] = -1.0
            else:
                model.body_pos[body.id, 2] = -1.0
    index = model.body(f"fixture_{args.index}").mocapid[0]
    y = data.mocap_pos[index, 1]
    arrange = getattr(args, "arrange", None)
    if arrange:
        poses = [
            data.mocap_pos[model.body(f"fixture_{i}").mocapid[0]]
            for i in range(len(args.props))
        ]
        initial = np.array(poses)
    offsets = getattr(args, "camera_offsets", None)
    camera = model.camera(camera_name)
    initial_y = float(camera.pos[1])
    previous_position = None
    with ExitStack() as stack:
        if getattr(args, "detail_frames", ()):
            model.vis.global_.offwidth = max(1920, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(1440, model.vis.global_.offheight)
            detail = stack.enter_context(mj.Renderer(model, 1440, 1920))
        renderer = stack.enter_context(mj.Renderer(model, 480, 640))
        for t, delta in enumerate(getattr(args, "motion", MOTION)):
            if wrist and offsets is not None:
                # Swing the base joint, keeping the optical mount rigid.
                data.qpos[0] = joint_pose[0] + offsets[t]
                limited = model.jnt_limited.astype(bool)
                if np.any(data.qpos[limited] < model.jnt_range[limited, 0]) or np.any(
                    data.qpos[limited] > model.jnt_range[limited, 1]
                ):
                    raise RuntimeError("Camera sweep exceeds a joint limit")
            elif offsets is not None:
                camera.pos[1] = initial_y + offsets[t]
            if args.occlude:
                # Move a physical screen across the line of sight. Keep the target in the scene.
                delta = delta or 0.0
                screen = model.body("occluder").mocapid[0]
                lateral = (1.0 if dog else 0.6) * (
                    0.0 if t in (5, 6) else 0.08 if t == 4 else -0.08 if t == 7 else 5.0
                )
                data.mocap_pos[screen] = [
                    0.58 if dog else 0.367,
                    0.5 * y + lateral,
                    0.2 if dog else 0.118,
                ]
            data.mocap_pos[index, 1] = y + (
                5.0 if delta is None else delta * (1.6 if dog else 1.0)
            )
            if arrange:
                arrange(t, poses, initial)
            mj.mj_forward(model, data)
            if offsets is not None:
                # World-mounted and base-mounted cameras have different parent frames.
                position = data.cam_xpos[camera.id].copy()
                if (
                    previous_position is not None
                    and np.linalg.norm(position - previous_position) < 1e-5
                ):
                    raise RuntimeError("Camera did not move")
                previous_position = position
            renderer.update_scene(data, camera=camera_name)
            rgb = renderer.render().copy()
            if t in getattr(args, "detail_frames", ()):
                detail.update_scene(data, camera=camera_name)
                _save_detail(args, t, detail.render(), rgb)
            if t in getattr(args, "rgbd_frames", ()):
                renderer.enable_depth_rendering()
                try:
                    depth = renderer.render().copy()
                finally:
                    renderer.disable_depth_rendering()
                transform = np.eye(4)
                transform[:3, :3] = data.cam_xmat[camera.id].reshape(3, 3) @ np.diag(
                    [1.0, -1.0, -1.0]
                )
                transform[:3, 3] = data.cam_xpos[camera.id]
                h, w = depth.shape
                focal = h / (
                    2 * np.tan(np.deg2rad(float(model.cam_fovy[camera.id])) / 2)
                )
                probe = getattr(args, "inspect_rgbd", None)
                if probe is not None:
                    yield (
                        rgb,
                        probe(
                            rgb,
                            depth,
                            transform,
                            focal,
                            focal,
                            (w - 1) / 2,
                            (h - 1) / 2,
                            capture=partial(
                                _robot_inspection,
                                model,
                                data,
                                renderer,
                                camera_name,
                                height=h,
                            ),
                        ),
                    )
                    return
                _registered(
                    args,
                    t,
                    rgb,
                    depth,
                    transform,
                    focal,
                    focal,
                    (w - 1) / 2,
                    (h - 1) / 2,
                )
            renderer.enable_segmentation_rendering()
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            if arrange:
                yield (
                    rgb,
                    [
                        (seg[:, :, 0] == model.geom(f"mesh_{i}").id)
                        & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
                        for i in range(len(args.props))
                    ],
                )
                continue
            yield (
                rgb,
                (seg[:, :, 0] == model.geom(f"mesh_{args.index}").id)
                & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scene", choices=["tabletop", "pantry", "so101", "go2"], required=True
    )
    p.add_argument("--props", nargs=3, required=True)
    p.add_argument("--index", type=int, choices=range(3), required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--so101", type=Path, help="Pinned LeRobot environment snapshot directory"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--occlude",
        action="store_true",
        help="Pass a screen between the prop and robot camera",
    )
    p.add_argument(
        "--camera-motion",
        action="store_true",
        help="Translate the G1 camera during capture",
    )
    args = p.parse_args()
    if args.occlude and args.scene not in ("so101", "go2"):
        p.error("Screen occlusion requires SO-101 or Go2")
    if args.camera_motion and args.scene not in ("tabletop", "pantry"):
        p.error("Moving camera fixture requires G1")
    if args.scene == "so101" and not args.so101:
        p.error("SO-101 requires --so101")
    args.output.mkdir(parents=True, exist_ok=False)
    render = kitchen if args.scene in ("tabletop", "pantry") else robot
    frames = []
    for t, (rgb, mask) in enumerate(render(args)):
        y, x = np.nonzero(mask)
        if bool(len(x)) != (MOTION[t] is not None):
            raise RuntimeError(f"Unexpected visibility at frame {t}")
        box = (
            [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
            if len(x)
            else None
        )
        name = f"{t:03d}.png"
        Image.fromarray(rgb).save(args.output / name)
        frames.append({"image": name, "timestamp": t / 10, "box": box})
    seq = {"name": args.scene + "-" + args.query, "query": args.query, "frames": frames}
    (args.output / "manifest.json").write_text(
        json.dumps({"sequences": [seq]}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
