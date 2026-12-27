"""Local actuator calibration in native MuJoCo. This bench never commands hardware."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "src/catalog/index.json").read_text())
MODELS = {item["id"]: item for item in CATALOG["models"]}
TASK = "axis-step-v1"
VALIDATION = np.linspace(0.50, 1.0, 21)
HELD_OUT = tuple(np.random.default_rng(32105).uniform(0.5, 1.0, 6))


def model_path(item, root=None):
    base = Path(
        root or os.getenv("MORPHEUS_MENAGERIE") or ROOT / ".morpheus/qa/menagerie"
    )
    path = base / item["xml"]
    if (
        not root
        and not os.getenv("MORPHEUS_MENAGERIE")
        and not path.exists()
        and item["id"] == "so101"
    ):
        path = ROOT / ".morpheus/assets/so101/so101.xml"
    return path


def _profile(item):
    return {
        "id": item["id"],
        "category": item["category"],
        "xml": item["xml"],
        "task": "pick-place" if item["id"] == "so101" else item["task"],
        "status": "blocked",
        "reason": "",
        "joints": [],
    }


def _collective(m):
    """Detect free bodies with a hover keyframe and common vertical site thrust."""
    if (
        m.nkey
        and m.njnt == 1
        and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
        and m.actuator_ctrllimited.all()
        and (m.actuator_trntype == int(mj.mjtTrn.mjTRN_SITE)).all()
    ):
        return np.flatnonzero(m.actuator_gear[:, 2] == 1).tolist()
    return []


def _bounds(m, a):
    if m.actuator_ctrllimited[a]:
        return m.actuator_ctrlrange[a]
    # Simulation-only probe envelopes for unbounded unit motors and slide servos.
    if (
        m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT
        and m.actuator_gear[a, 0] == 1
        and m.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED
    ):
        gain = m.actuator_gainprm[a, 0]
        joint = m.actuator_trnid[a, 0]
        if m.actuator_biastype[a] == mj.mjtBias.mjBIAS_NONE and gain == 1:
            return (-0.10, 0.10)
        if (
            m.jnt_type[joint] == mj.mjtJoint.mjJNT_SLIDE
            and gain > 0
            and m.actuator_biasprm[a, 1] == -gain
        ):
            return (-0.05, 0.05)
    return None


def _axes(m):
    collective = _collective(m)
    if collective:
        yield collective[0], 0
        return
    for actuator in range(m.nu):
        if _bounds(m, actuator) is None:
            continue
        kind = m.actuator_trntype[actuator]
        index = m.actuator_trnid[actuator, 0]
        if kind == mj.mjtTrn.mjTRN_JOINT:
            joints = [index]
        elif kind == mj.mjtTrn.mjTRN_TENDON:
            start = m.tendon_adr[index]
            joints = [
                m.wrap_objid[i]
                for i in range(start, start + m.tendon_num[index])
                if m.wrap_type[i] == mj.mjtWrap.mjWRAP_JOINT
            ]
        else:
            continue
        for j in joints:
            if int(m.jnt_type[j]) in (
                int(mj.mjtJoint.mjJNT_HINGE),
                int(mj.mjtJoint.mjJNT_SLIDE),
            ):
                yield actuator, j


def _load(path):
    if not path.is_file():
        raise ValueError("Install the pinned Menagerie MJCF and its assets.")
    model = mj.MjModel.from_xml_path(str(path))
    if not model.nu:
        raise ValueError("Passive model without actuators.")
    if not list(_axes(model)):
        raise ValueError("Needs a different transmission or muscle activation adapter.")
    return model


def _joint_name(m, j):
    if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
        return "altitude"
    return m.joint(j).name or f"joint-{j}"


def audit(root=None):
    rows = []
    for item in MODELS.values():
        row = _profile(item)
        try:
            m = _load(model_path(item, root))
            row.update(
                status="candidate",
                joints=sorted({_joint_name(m, j) for _, j in _axes(m)}),
            )
        except (ValueError, OSError) as exc:
            row["reason"] = str(exc).splitlines()[0]
        rows.append(row)
    return rows


class Bench:
    """Isolate short joint responses from balance and ground-support controllers."""

    def __init__(self, m):
        self.m = m
        self.collective = _collective(m)
        if not self.collective:
            m.opt.gravity[:] = 0
        self.steps = round(0.060 / m.opt.timestep)
        if not 4 <= self.steps <= 1000:
            raise ValueError("Unsupported integration timestep.")
        self.d = d = mj.MjData(m)
        if m.nkey:
            mj.mj_resetDataKeyframe(m, d, 0)
        d.qvel[:] = 0
        mj.mj_forward(m, d)
        # Solve for the zero-force command at the reset angle of affine position servos.
        for a in range(m.nu):
            gain = m.actuator_gainprm[a, 0]
            if (
                m.actuator_biastype[a] == mj.mjtBias.mjBIAS_AFFINE
                and m.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED
                and gain
            ):
                bias = m.actuator_biasprm[a]
                d.ctrl[a] = -(bias[0] + bias[1] * d.actuator_length[a]) / gain
            if (
                not m.actuator_ctrllimited[a]
                and m.actuator_biastype[a] == mj.mjtBias.mjBIAS_NONE
            ):
                d.ctrl[a] = 0
            bounds = _bounds(m, a)
            if bounds is not None:
                d.ctrl[a] = np.clip(d.ctrl[a], *bounds)
        self.ctrl = d.ctrl.copy()
        self.start = d.qpos.copy()
        self.state = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(m, d, self.state, mj.mjtState.mjSTATE_INTEGRATION)

    def measure(self, a, j, pulses):
        """Execute two bounded pulses and sample the last 20 ms and terminal speed."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, self.state, mj.mjtState.mjSTATE_INTEGRATION)
        offset = 2 if self.collective else 0
        addr = m.jnt_qposadr[j] + offset
        window = round(0.020 / m.opt.timestep)
        samples = []
        for pulse, ticks in (
            (pulses[0], self.steps),
            (pulses[1], self.steps - window),
            (pulses[1], window),
        ):
            for motor in self.collective or [a]:
                d.ctrl[motor] = np.clip(self.ctrl[motor] + pulse, *_bounds(m, motor))
            mj.mj_step(m, d, nstep=int(ticks))
            if (
                d.warning.number.any()
                or not np.isfinite(d.qpos).all()
                or not np.isfinite(d.qvel).all()
            ):
                raise ValueError("Unstable native integration.")
            if m.jnt_limited[j]:
                lo, hi = m.jnt_range[j]
                if not lo - 1e-4 <= d.qpos[addr] <= hi + 1e-4:
                    raise ValueError("Measured joint left its range.")
            samples.append(d.qpos[addr] - self.start[addr])
        return np.array(samples[1:]), float(d.qvel[m.jnt_dofadr[j] + offset])

    def probe(self, joint=None):
        """Choose a real, repeatable motion with a detectable response above drift."""
        m = self.m
        for a, j in _axes(m):
            if joint and joint != _joint_name(m, j):
                continue
            unit = "rad" if m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE else "m"
            small, large = (0.02, 0.24) if unit == "rad" else (0.001, 0.015)
            try:
                quiet, _ = self.measure(a, j, (0.0, 0.0))
            except ValueError:
                continue
            lo, hi = _bounds(m, a)
            for room in sorted(
                [hi - self.ctrl[a], lo - self.ctrl[a]], key=abs, reverse=True
            ):
                if abs(room) < 1e-8:
                    continue
                for scale in (0.06, 0.006, 0.0006, 0.4):
                    amplitude = room * scale
                    try:
                        response, _ = self.measure(a, j, [amplitude, amplitude])
                    except ValueError:
                        continue
                    span = float(response[-1])
                    if small <= abs(span) <= large and np.max(abs(quiet)) < 0.1 * abs(
                        span
                    ):
                        return {
                            "actuator": int(a),
                            "joint": int(j),
                            "name": _joint_name(m, j),
                            "unit": unit,
                            "span": span,
                            "amplitude": float(amplitude),
                            "motors": self.collective or [int(a)],
                            "bounds": list(map(float, (lo, hi))),
                            "gravity": m.opt.gravity.tolist(),
                            "pulseSteps": self.steps,
                        }
        raise ValueError(
            "No repeatable bounded response above neutral drift for this joint selection."
        )


def trial(bench, axis, gains, fraction):
    """Reward guides search. Independent position and speed gates decide acceptance."""
    target = float(axis["span"] * fraction)
    command = np.asarray(gains)
    if command.ndim == 2:
        # Interpolate calibrated commands to compensate for frictional dead zones.
        command = command[0] * (2 - 2 * fraction) + command[1] * (2 * fraction - 1)
    else:
        command = command * fraction
    pulses = axis["amplitude"] * command
    try:
        travel, speed = bench.measure(axis["actuator"], axis["joint"], pulses)
    except ValueError as exc:
        return {"target": target, "passed": False, "reward": -100.0, "reason": str(exc)}
    error = float(np.max(abs(travel - target)))
    drift = abs(speed) * 0.02
    return {
        "target": target,
        "actual": float(travel[-1]),
        "speed": speed,
        "error": error,
        "reward": -(error + drift) / abs(target),
        "passed": bool(error <= 0.2 * abs(target) and drift <= 0.1 * abs(target)),
    }


def fit(bench, axis, seed=17, *, initial=None, targets=(0.55, 0.95)):
    """Cross-entropy method over a two-gain policy conditioned on requested travel."""
    rng = np.random.default_rng(seed)
    if initial is None:
        mean, std = np.zeros(2), np.full(2, 1.4)
        generations, population, elite_count, floor = 5, 12, 4, 0.035
    else:
        mean, std = np.asarray(initial), np.full(2, 0.35)
        generations, population, elite_count, floor = 4, 10, 3, 0.02
    best, score = mean.copy(), -np.inf
    history = []
    for _ in range(generations):
        samples = rng.normal(mean, std, (population, 2)).clip(-4.0, 4.0)
        scores = [
            np.mean([trial(bench, axis, gains, f)["reward"] for f in targets])
            for gains in samples
        ]
        order = np.argsort(scores)
        if scores[order[-1]] > score:
            score, best = float(scores[order[-1]]), samples[order[-1]].copy()
        history.append(score)
        elite = samples[order[-elite_count:]]
        mean, std = elite.mean(0), np.maximum(floor, elite.std(0))
    return best.tolist(), history


def _rank(bench, axis, gains):
    rows = [trial(bench, axis, gains, f) for f in VALIDATION]
    return sum(t["passed"] for t in rows), min(t["reward"] for t in rows)


PULSE_SECONDS = (0.060, 0.150, 0.240)


def train(path, joint=None, seed=17):
    bench = Bench(_load(path))
    # Use separate calibration and selection amplitudes to choose the pulse duration.
    best = None
    for duration in PULSE_SECONDS:
        bench.steps = round(duration / bench.m.opt.timestep)
        try:
            axis = bench.probe(joint)
        except ValueError:
            continue
        gains, history = fit(bench, axis, seed)
        rank = _rank(bench, axis, gains)
        if rank[0] < len(VALIDATION):
            endpoints = []
            for f in (0.5, 1.0):
                fitted, _ = fit(bench, axis, seed, initial=gains, targets=(f,))
                endpoints.append([v * f for v in fitted])
            adjusted = _rank(bench, axis, endpoints)
            if adjusted > rank:
                gains, rank = endpoints, adjusted
        if best is None or rank > best[0]:
            best = rank, axis, gains, history
        if rank[0] == len(VALIDATION) and rank[1] >= -0.18:
            break
    if best is None:
        raise ValueError("No measurable bounded motion for this joint selection.")
    rank, axis, gains, history = best
    # A fresh native world evaluates the frozen policy on previously unseen amplitudes.
    verifier = Bench(_load(path))
    verifier.steps = axis["pulseSteps"]
    tests = [trial(verifier, axis, gains, f) for f in HELD_OUT]
    baseline = [trial(verifier, axis, (0.0, 0.0), f) for f in HELD_OUT]
    passed = (
        rank[0] == len(VALIDATION)
        and all(t["passed"] for t in tests)
        and not any(t["passed"] for t in baseline)
    )
    return {
        "status": "verified" if passed else "failed",
        "axis": axis,
        "gains": gains,
        "history": history,
        "validationPassed": rank[0],
        "validationTotal": len(VALIDATION),
        "seed": seed,
        "tests": tests,
        "baseline": baseline,
        "joints": [axis["name"]],
        "reason": "" if passed else "Position, speed or neutral checks failed.",
    }


def replay(path, policy, fraction):
    """Re-run a saved policy at a requested fraction of its calibrated range."""
    if policy["status"] != "verified" or not 0.5 <= fraction <= 1.0:
        raise ValueError("Use a verified policy and a fraction between 0.5 and 1.")
    bench = Bench(_load(Path(path)))
    axis = policy["axis"]
    if axis["pulseSteps"] not in {
        round(t / bench.m.opt.timestep) for t in PULSE_SECONDS
    }:
        raise ValueError("Unsupported pulse duration.")
    bench.steps = int(axis["pulseSteps"])
    calibrated = bench.probe(axis["name"])
    if calibrated != axis:
        raise ValueError(
            "Model response differs from the calibrated axis. Retrain on this MJCF."
        )
    gains = np.asarray(policy["gains"], dtype=float)
    if (
        gains.shape not in ((2,), (2, 2))
        or not np.isfinite(gains).all()
        or np.max(abs(gains)) > 4
    ):
        raise ValueError("Invalid policy parameters.")
    return trial(bench, calibrated, gains, fraction)


def sweep(root=None, joint=None, seed=17, model=None):
    for item in [MODELS[model]] if model else MODELS.values():
        row = _profile(item)
        try:
            row.update(train(model_path(item, root), joint, seed))
        except (ValueError, OSError) as exc:
            row["reason"] = str(exc).splitlines()[0]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("audit", "train", "sweep", "import"))
    parser.add_argument(
        "model", nargs="?", help="Model ID for train or trusted local MJCF for import"
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--joint")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a nonnegative seed.")
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("Write the report to a .json file.")
    if args.operation == "train" and args.model not in MODELS:
        parser.error("Specify a catalog ID listed by audit.")
    if args.operation == "import" and not args.model:
        parser.error("Specify a trusted local MJCF.")
    if args.operation in ("audit", "sweep") and args.model:
        parser.error("Use train to select a model.")
    if args.operation == "audit":
        rows = audit(args.root)
    elif args.operation == "import":
        try:
            rows = [dict(id="custom", **train(Path(args.model), args.joint, args.seed))]
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    else:
        rows = list(sweep(args.root, args.joint, args.seed, args.model))
    data = {
        "task": TASK,
        "catalogRevision": CATALOG["revision"],
        "mujoco": mj.__version__,
        "models": rows,
    }
    result = json.dumps(data, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
    if args.operation in ("train", "import") and rows[0]["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
