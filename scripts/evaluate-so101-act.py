#!/usr/bin/env python3
"""Offline CPU baseline for the pinned SO-101 tabletop ACT checkpoint."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from types import ModuleType

import numpy as np

POLICY_REPO = "lerobot/so101_sim_blue_cube_act"
POLICY_REV = "70994b065a496ac5ce895daeb2b286a50ceaafe4"
ENV_REPO = "lerobot/so101-tabletop-mujoco"
ENV_REV = "e68145d8bd793c27fa2c13e31369a616895c5acb"
POLICY_DIGEST = "4e637879903144c70e8da4633981d34cfeda8b4a1c461bd5eff8f04ca358be59"
ENV_DIGEST = "2577deb4a2be5cce5bd9f83280a84e90c944fb2be6f06f3373f879ca524c4186"
POLICY_FILES = (
    "config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
FPS = 30
EPISODE_STEPS = 3600
CAMERAS = ("front", "wrist")
IMAGE_SHAPE = (480, 640, 3)
TARGET = "blue_cube"
BLOCKS = ("red_cube", "green_cube", TARGET, "yellow_cube")
SETTLE_STEPS = 15
LINEAR_LIMIT_M_S = 0.01
ANGULAR_LIMIT_RAD_S = 0.1


def offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import constants

    if not constants.HF_HUB_OFFLINE:
        raise RuntimeError("Set HF_HUB_OFFLINE=1 before importing huggingface_hub.")


def verify_snapshot(root, revision, expected, files):
    if root.name != revision or not root.is_dir():
        raise ValueError(f"Expected a local snapshot directory named {revision}: {root}")
    manifest = hashlib.sha256()
    for name in sorted(files):
        with (root / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.update(f"{name} {digest}\n".encode("utf-8"))
    if manifest.hexdigest() != expected:
        raise ValueError(f"Snapshot content does not match pinned revision {revision}: {root}")


def make_env(root, steps):
    files = ("env.py", "so101_tabletop.xml", "robotstudio_so101/so101.xml", "textures/wood.png")
    meshes = tuple(p.relative_to(root).as_posix() for p in
                   (root / "robotstudio_so101/assets").glob("*.stl"))
    verify_snapshot(root, ENV_REV, ENV_DIGEST, (*files, *meshes))
    name = "_so101_pinned_env"
    source = root / "env.py"
    module = ModuleType(name)
    module.__file__ = str(source)
    sys.modules[name] = module
    try:
        exec(compile(source.read_bytes(), str(source), "exec"), module.__dict__)
        module.repo_root = lambda: root
        return module.SO101Env(episode_length=steps, **module.DEFAULTS)
    finally:
        sys.modules.pop(name, None)


def policy_observation(observation):
    state = np.asarray(observation["agent_pos"])
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Expected six finite joint positions.")
    result = {"observation.state": state.astype(np.float32, copy=True)}
    for name in CAMERAS:
        rgb = np.asarray(observation["pixels"][name])
        if rgb.shape != IMAGE_SHAPE or rgb.dtype != np.uint8:
            raise ValueError(f"Expected {name} RGB uint8 image of shape {IMAGE_SHAPE}.")
        result[f"observation.images.{name}"] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return result


class ACT:
    def __init__(self, root, threads):
        verify_snapshot(root, POLICY_REV, POLICY_DIGEST, POLICY_FILES)
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action

        torch.set_num_threads(threads)
        self.torch = torch
        config = PreTrainedConfig.from_pretrained(root, local_files_only=True, cli_overrides=["--device=cpu"])
        config.pretrained_backbone_weights = None  # All parameters come from the ACT checkpoint.
        self.policy = ACTPolicy.from_pretrained(root, config=config, local_files_only=True, strict=True)
        self.policy.eval()
        self.pre = PolicyProcessorPipeline.from_pretrained(
            root, "policy_preprocessor.json", local_files_only=True,
            overrides={"device_processor": {"device": "cpu"}},
        )
        self.post = PolicyProcessorPipeline.from_pretrained(
            root, "policy_postprocessor.json", local_files_only=True,
            to_transition=policy_action_to_transition, to_output=transition_to_policy_action,
        )

    def reset(self, seed):
        self.torch.manual_seed(seed)
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def __call__(self, observation):
        with self.torch.inference_mode():
            tensors = {key: self.torch.from_numpy(value) for key, value in observation.items()}
            return self.post(self.policy.select_action(self.pre(tensors))).squeeze(0).numpy()

    def will_generate_chunk(self):
        return self.policy.config.temporal_ensemble_coeff is not None or not self.policy._action_queue


def blue_cube_in_box(cube, center, rotation):
    local = (np.asarray(cube) - center) @ rotation
    return bool(np.all(np.abs(local[:2]) < 0.045) and 0 <= local[2] < 0.06)


def sample_placement(world):
    import mujoco

    model, data = world.model, world.data
    block_ids = {model.body(name).id: name for name in BLOCKS}
    jaws = {model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
    touched = set()
    for contact in data.contact:
        if contact.exclude or contact.dist > 0 or contact.geom1 < 0 or contact.geom2 < 0:
            continue
        a, b = (model.geom_bodyid[g] for g in (contact.geom1, contact.geom2))
        if a in block_ids and b in jaws:
            touched.add(block_ids[a])
        elif b in block_ids and a in jaws:
            touched.add(block_ids[b])
    target, box = model.body(TARGET).id, world.box_body
    velocity = np.empty(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, target, velocity, 0)
    placed = blue_cube_in_box(data.xpos[target], data.xpos[box], data.xmat[box].reshape(3, 3))
    return placed, touched, np.linalg.norm(velocity[3:]), np.linalg.norm(velocity[:3])


class PlacementVerifier:
    def __init__(self, env):
        self.env = env
        self.first_placement = self.first_release = self.first_settled = None
        self.placed = self.released = self.settled = self.target_touched = False
        self.quiet_steps = 0
        self.wrong_contacts = {"steps": 0, "first_step": None, "per_object": {
            name: {"steps": 0, "first_step": None} for name in BLOCKS if name != TARGET
        }}

    def observe(self, step):
        self.placed, touched, linear, angular = sample_placement(self.env.unwrapped._world)
        target_contact = TARGET in touched
        self.target_touched |= target_contact
        self.released = self.placed and self.target_touched and not target_contact
        quiet = (self.placed and not target_contact and linear < LINEAR_LIMIT_M_S
                 and angular < ANGULAR_LIMIT_RAD_S)
        self.quiet_steps = self.quiet_steps + 1 if quiet else 0
        self.settled = self.quiet_steps >= SETTLE_STEPS
        if self.placed and self.first_placement is None:
            self.first_placement = step
        if self.released and self.first_release is None:
            self.first_release = step
        if self.settled and self.first_settled is None:
            self.first_settled = step
        wrong = touched - {TARGET}
        if wrong:
            self.record_contact(self.wrong_contacts, step)
        for name in wrong:
            self.record_contact(self.wrong_contacts["per_object"][name], step)

    @staticmethod
    def record_contact(counts, step):
        counts["steps"] += 1
        if counts["first_step"] is None:
            counts["first_step"] = step

    def report(self):
        return {
            "blue_cube_in_box_final": self.placed,
            "blue_cube_first_in_box_step": self.first_placement,
            "target_release": {"first_step": self.first_release, "released_in_box_final": self.released},
            "target_settling": {"first_step": self.first_settled, "settled_in_box_final": self.settled},
            "wrong_object_contacts": self.wrong_contacts,
        }


def latency_summary(samples):
    if not samples:
        return {"count": 0, "mean": None, "p50": None, "p95": None}
    return {"count": len(samples), "mean": float(np.mean(samples)),
            "p50": float(np.percentile(samples, 50)), "p95": float(np.percentile(samples, 95))}


def rollout(env, policy, seed, steps):
    if steps < 1:
        raise ValueError("A rollout must have at least one step.")
    started = perf_counter()
    observation, _ = env.reset(seed=seed)
    policy.reset(seed)
    verifier = PlacementVerifier(env)
    latency = []
    by_kind = {"chunk_generation": [], "queued_action": []}
    reward_sum = peak_reward = 0.0
    reward = 0.0
    terminated = truncated = False
    for step in range(1, steps + 1):
        kind = "chunk_generation" if policy.will_generate_chunk() else "queued_action"
        before = perf_counter()
        action = np.asarray(policy(policy_observation(observation)), dtype=np.float32)
        elapsed = 1000 * (perf_counter() - before)
        latency.append(elapsed)
        by_kind[kind].append(elapsed)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("ACT must return six finite joint targets.")
        observation, reward, terminated, truncated, info = env.step(action)
        verifier.observe(step)
        reward_sum += reward
        peak_reward = max(peak_reward, reward)
        if terminated or truncated:
            break
    return {
        "seed": seed, "steps": step, "terminated": bool(terminated), "truncated": bool(truncated),
        "elapsed_wall_s": perf_counter() - started, "nominal_control_s": step / FPS,
        **verifier.report(),
        "four_block": {"final_reward": float(reward), "peak_reward": float(peak_reward),
                       "return": float(reward_sum), "final_count": int(info["cubes_in_box"]),
                       "success": bool(info["is_success"])},
        "inference_ms": {"per_step": latency, **latency_summary(latency),
                         **{kind: latency_summary(samples) for kind, samples in by_kind.items()}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Pinned local policy snapshot directory")
    parser.add_argument("--env", type=Path, required=True, help="Pinned local environment snapshot directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=EPISODE_STEPS, help="Use fewer steps only for a smoke test")
    parser.add_argument("--threads", type=int, default=2, help="CPU Torch intra-op threads")
    parser.add_argument("--json", type=Path, required=True, help="Write the result JSON here")
    args = parser.parse_args()
    if not 1 <= args.steps <= EPISODE_STEPS or args.threads < 1 or any(s < 0 for s in args.seeds):
        parser.error("Use 1–3600 steps, at least one CPU thread, and nonnegative seeds.")

    offline()
    policy = ACT(args.policy.absolute(), args.threads)
    env = make_env(args.env.absolute(), args.steps)
    report = {
        "no_hardware": True, "device": "cpu", "hf_hub_offline": True,
        "platform": platform.platform(), "mujoco_gl": os.environ.get("MUJOCO_GL", "default"),
        "versions": {"python": platform.python_version(), **{p: version(p) for p in
                     ("torch", "torchvision", "lerobot", "mujoco", "numpy", "gymnasium", "huggingface-hub")}},
        "policy": {"repo": POLICY_REPO, "revision": POLICY_REV, "manifest_sha256": POLICY_DIGEST,
                   "n_action_steps": policy.policy.config.n_action_steps},
        "environment": {"repo": ENV_REPO, "revision": ENV_REV, "manifest_sha256": ENV_DIGEST},
        "limits": {"steps_per_episode": args.steps, "fps": FPS, "cpu_threads": args.threads,
                   "nominal_episode_s": args.steps / FPS, "wall_time_limit_s": None},
        "settling_criteria": {"consecutive_steps": SETTLE_STEPS,
                              "linear_speed_below_m_s": LINEAR_LIMIT_M_S,
                              "angular_speed_below_rad_s": ANGULAR_LIMIT_RAD_S},
        "episodes": [],
    }
    try:
        for seed in args.seeds:
            result = rollout(env, policy, seed, args.steps)
            report["episodes"].append(result)
            print(f"seed={seed} steps={result['steps']} blue_final={result['blue_cube_in_box_final']} "
                  f"reward={result['four_block']['final_reward']:.2f} "
                  f"mean_ms={result['inference_ms']['mean']:.2f}", flush=True)
    finally:
        env.close()
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
