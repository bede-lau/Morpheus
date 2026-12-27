"""What ties a bundle to a real rig and a trained scorer: the receiver's facts, packing, the probe and loading.

    python -m pipeline.training.bundle_model commission --robot so101 --scene scene.json STORE
    python -m pipeline.training.bundle_model pack --robot so101 --weights grasp.pt --version 1 --scene scene.json \\
        --promotion promotion.json OUT
    python -m pipeline.training.bundle_model inspect BUNDLE

The sender turns a trained checkpoint into plain numbers. The receiver reads only those numbers.
"""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from . import policy_bundle as B
from .policy_interface import MAX_AGE

# The files that decide what a command will be, given the same weights and pictures.
CONTROL_CODE = ("policy_interface.py","policy_rig.py","so101_rig.py","so101_bench.py","robots.py","grasp_policy.py","grasp_model.py","grasp_model_v1.py",
                "policy_perception.py","policy_runner.py","sensor_integrity.py")
STANDINS = "stand-in until issue {0} delivers its record"
PROBE_ROWS,PROBE_ERROR = 6,2e-3
PROBE_SECONDS = 120


def code_digest():
    here = Path(__file__).parent
    return B.sha256(B.canonical({n:B.sha256((here/n).read_bytes()) for n in CONTROL_CODE}))


def rig_digest(rig):
    """Every number of the rig that the policy plans with."""
    facts = dict(asdict(rig),type=type(rig).__name__,mirrored=rig.mirrored,depth=str(rig.depth),rise=rig.rise)
    return B.sha256(json.dumps(facts,sort_keys=True,default=float).encode())


def _joints(robot, model, ctrl, rig):
    """The actuators in the order commands are written, with units, range and the fastest change the runner makes."""
    import mujoco as mj
    rows = []
    for i in ctrl:
        joint = model.joint(int(model.actuator_trnid[i,0]))
        slides = joint.type[0]==mj.mjtJoint.mjJNT_SLIDE
        name = model.actuator(int(i)).name
        if robot=="so101":
            from .so101_rig import JOINT_SPEED
            rate = JOINT_SPEED
        else:
            rate = (rig.jaw_speed if name.startswith("jaw") else rig.speed if name.startswith("manip")
                    else rig.yaw_speed if "yaw" in name and name.startswith("semantic") else 0.)
        rows.append(dict(name=name,unit="m" if slides else "rad",low=float(joint.range[0]),high=float(joint.range[1]),
                         max_rate=float(rate)))
    return rows


def receiver_profile(name, scene_revision, station="kitchen"):
    """The facts one robot at one station checks bundles against. Written once, when a receiver is commissioned."""
    from . import robots
    from .kitchen_manipulation_physics import STATIONS
    from .vision_camera import calibration

    robot = robots.get(name)
    # Any small object will do: only the robot is read.
    thing = dict(shape="box",size=(.02,.02,.02),pos=(1.07,.86),mass=.1)
    bench = robot.bench(dict(object=thing,hinge={},station=station))
    cal = calibration(pose=robot.pose(STATIONS[station]))
    camera = {k:cal[k] for k in ("width","height","fx","fy","cx","cy","depth_min","depth_max","rate_hz")}
    rate = 1/(bench.frame_steps*bench.dt)
    return B.check_profile(dict(
        robot=dict(name=name,rig=rig_digest(robot.rig),joints=_joints(name,bench.model,bench.ctrl,robot.rig)),
        control=dict(rate_hz=round(rate,6),write_hz=round(1/bench.dt,6),heartbeat_timeout_s=.15,max_arrival_age_s=MAX_AGE,
                     max_observation_age_s=round(1/rate+MAX_AGE+.005,6),fresh_frames=3),
        runtime=dict(python=".".join(platform.python_version_tuple()[:2]),numpy=version("numpy"),torch=version("torch"),
                     mujoco=version("mujoco"),code=code_digest()),
        task=dict(kinds=["hold","move"],station=station),
        scene=dict(revision=scene_revision),
        camera=dict(camera,detail_scale=4,T_base_camera=[float(v) for v in cal["T_mount_camera"]])))


# Weights ----------------------------------------------------------------------
def _flat(states):
    return {f"{i}.{name}":np.asarray(value) for i,state in enumerate(states) for name,value in state.items()}


def _rig(profile):
    from . import robots
    try:
        rig = robots.get(profile["robot"]["name"]).rig
    except ValueError as exc:
        raise B.Refused("wrong_robot",str(exc)) from None
    if rig_digest(rig)!=profile["robot"]["rig"]:
        raise B.Refused("rig_mismatch")
    return rig


def _model(weights, digest, rig):
    """A scorer from plain numbers. A name, shape or type the network does not expect is refused."""
    import torch
    from . import grasp_model
    tensors = B.tensors_from_bytes(weights)
    unit = tensors.pop("unit",None)
    version = tensors.pop("version",np.array(1))  # Original bundles used the two-input scorer.
    states = {}
    for name,value in tensors.items():
        member,_,key = name.partition(".")
        states.setdefault(member,{})[key] = torch.from_numpy(value.copy())
    try:
        if unit is None or unit.shape!=() or sorted(states)!=sorted(str(i) for i in range(len(states))) or not 1<=len(states)<=16:
            raise RuntimeError("members")
        if version.shape!=() or not np.isclose(float(unit),grasp_model.unit(rig)):
            raise RuntimeError("incompatible hand scale or model version")
        members = [states[str(i)] for i in range(len(states))]
        if version==1:
            if rig.name!="g1-supported-hand":
                raise RuntimeError("first-generation weights require the G1 hand")
            from . import grasp_model_v1
            return grasp_model_v1.GraspModel(members,digest,float(unit))
        if version!=grasp_model.VERSION:
            raise RuntimeError("unknown model version")
        return grasp_model.GraspModel(members,digest,rig)
    except (RuntimeError,ValueError) as exc:
        raise B.Refused("bad_weights",str(exc)[:200]) from None


def load_model(bundle):
    """The scorer inside a checked bundle."""
    return _model(bundle.members[B.WEIGHTS],bundle.manifest["model"]["weights_sha256"],_rig(bundle.manifest))


def _scores(model, maps, scalars):
    torch = model.torch
    with torch.inference_mode():
        return torch.stack([torch.sigmoid(m(torch.from_numpy(maps.copy()),torch.from_numpy(scalars.copy())))
                            for m in model.members]).numpy()


def probe(bundle):
    """Whether the policy gives here the answers it gave where it was packed. Catches a different or broken runtime."""
    recorded = B.tensors_from_bytes(bundle.members[B.PROBE])
    model = load_model(bundle)
    try:
        scores = _scores(model,recorded["maps"],recorded["scalars"])
        error = float(np.max(np.abs(scores-recorded["scores"])))
    except (KeyError,ValueError,RuntimeError) as exc:
        raise B.Refused("probe_failed",str(exc)[:200]) from None
    if not error<=PROBE_ERROR:
        raise B.Refused("probe_failed",f"Answers differ by {error:.4f}.")


def probe_apart(bundle):
    """``probe`` in a process of its own, so that a crash or a hang in the learning framework cannot take the receiver along."""
    data = B.pack({k:v for k,v in bundle.manifest.items() if k!="files"},bundle.members)
    try:
        done = subprocess.run([sys.executable,"-m","pipeline.training.bundle_model","probe"],input=data,capture_output=True,
                              timeout=PROBE_SECONDS,cwd=Path(__file__).resolve().parents[2])
        reply = json.loads(done.stdout)
        if done.returncode==0 and reply=={"ok":True}:
            return
        code,detail = reply["code"],reply["detail"]
    except (subprocess.TimeoutExpired,ValueError,KeyError,TypeError) as exc:
        code,detail = "probe_failed",type(exc).__name__
    raise B.Refused(code if code in B.REFUSALS else "probe_failed",detail)


# Packing ----------------------------------------------------------------------
def build(profile, checkpoint, *, name, version, previous=None, scene, promotion, report=None, now=None, days=30):
    """Bytes of a bundle for a receiver with these facts. ``previous`` is the bytes of the version it replaces.

    ``promotion`` is the record of ``checkpoint``, or a function from the digest of that file to one.
    """
    import torch
    source = Path(checkpoint).read_bytes()
    from . import grasp_model
    rig = _rig(profile)
    saved = torch.load(io.BytesIO(source),map_location="cpu",weights_only=True)
    default_rig = "g1-supported-hand" if saved.get("version")==1 else None
    if saved.get("rig",default_rig)!=rig.name:
        raise B.Refused("wrong_robot")
    if saved.get("version") not in (1,grasp_model.VERSION):
        raise B.Refused("bad_weights","Unknown scorer version.")
    tensors = _flat(saved["members"])
    tensors["version"] = np.array(saved["version"],np.int64)
    tensors["unit"] = np.array(saved.get("unit",grasp_model.unit(rig)),np.float32)
    weights = B.tensors_to_bytes(tensors)
    model = _model(weights,"",rig)
    rng = np.random.default_rng(37)
    maps = rng.uniform(-1.2,1.2,(PROBE_ROWS,*_shape())).astype(np.float32)
    inputs = 2 if model.version==1 else grasp_model.SCALARS
    scalars = rng.uniform(0.,2.,(PROBE_ROWS,inputs)).astype(np.float32)
    probe_data = B.tensors_to_bytes(dict(maps=maps,scalars=scalars,scores=_scores(model,maps,scalars)))
    digest = B.sha256(weights)
    records = {B.SCENE:B.canonical(scene),B.PROMOTION:B.canonical(promotion(B.sha256(source)) if callable(promotion) else promotion)}
    now = int(time.time()) if now is None else now
    old = None if previous is None else B.read(previous)
    manifest = dict(json.loads(json.dumps(profile)),format=B.FORMAT,simulation_only=True,name=name,version=version,
                    created=now,expires=now+days*86400,
                    model=dict(weights_sha256=digest,source_sha256=B.sha256(source),training=report or {}),
                    evidence=dict(promotion=B.PROMOTION,sha256=B.sha256(records[B.PROMOTION])),
                    previous=None if old is None else dict(version=old.version,sha256=old.sha256))
    manifest["scene"]["record"] = B.SCENE
    data = B.pack(manifest,{B.WEIGHTS:weights,B.PROBE:probe_data,**records})
    B.read(data)
    return data


def _shape():
    from .grasp_model import SHAPE
    return SHAPE


def standin_scene(station="kitchen"):
    """Not evidence. Takes the place of issue 34's calibrated scene record."""
    from .kitchen_manipulation_physics import STATIONS
    facts = asdict(STATIONS[station])
    return dict(standin=True,note=STANDINS.format(34),kind="calibrated-room",station=station,
                digest=B.sha256(json.dumps(facts,sort_keys=True).encode()),support_height_m=facts["counter"])


def standin_promotion(robot, how="promoted"):
    """Not evidence. Takes the place of issue 35's promotion record."""
    return lambda digest: dict(standin=True,note=STANDINS.format(35),how=how,robot=robot,weights=dict(sha256=digest))


def standin_checkpoint(robot, scene_revision):
    """Not evidence. Takes the place of issue 36's task checkpoint: the cup is where it belongs, the lift is still to do."""
    return dict(standin=True,note=STANDINS.format(36),task="Move the cup, then pick up the lemon",status="interrupted",robot=robot,
                scene_revision=scene_revision,next="2",
                steps=[dict(id="1",kind="move",verified=True),dict(id="2",kind="hold",verified=False)])


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="do",required=True)
    commission = commands.add_parser("commission")
    pack = commands.add_parser("pack")
    for p in (commission,pack):
        p.add_argument("--robot",required=True)
        p.add_argument("--station",default="kitchen")
        p.add_argument("--scene",help="scene record; leave out for a stand-in")
    commission.add_argument("store")
    pack.add_argument("--weights",required=True)
    pack.add_argument("--report",help="the trainer's JSON report")
    pack.add_argument("--promotion",help="promotion record; leave out for a stand-in")
    pack.add_argument("--version",type=int,required=True)
    pack.add_argument("--previous",help="the bundle this one replaces")
    pack.add_argument("out")
    commands.add_parser("inspect").add_argument("bundle")
    commands.add_parser("probe")
    args = parser.parse_args()
    try:
        if args.do=="probe":
            probe(B.read(sys.stdin.buffer.read(B.MAX_BYTES+1)))
            print(json.dumps(dict(ok=True)))
            return
        if args.do=="inspect":
            with open(args.bundle,"rb") as f:
                bundle = B.read(f.read(B.MAX_BYTES+1))
            print(json.dumps(dict(sha256=bundle.sha256,manifest=bundle.manifest),indent=2))
            return
        record = lambda path: json.loads(Path(path).read_text())
        scene = record(args.scene) if args.scene else standin_scene(args.station)
        profile = receiver_profile(args.robot,scene["digest"],args.station)
        if args.do=="commission":
            store = Path(args.store)
            store.mkdir(parents=True,exist_ok=True)
            with open(store/"receiver.json","x") as f:      # facts are never replaced silently
                json.dump(profile,f,indent=2)
            return
        previous = Path(args.previous).read_bytes() if args.previous else None
        data = build(profile,args.weights,name=f"grasp-{args.robot}",version=args.version,previous=previous,scene=scene,
                     promotion=record(args.promotion) if args.promotion else standin_promotion(args.robot),
                     report=record(args.report) if args.report else None)
        temp = Path(args.out+".new")
        temp.write_bytes(data)
        os.replace(temp,args.out)
        print(json.dumps(dict(sha256=B.sha256(data),bytes=len(data))))
    except B.Refused as exc:
        print(json.dumps(dict(ok=False,code=exc.code,detail=exc.detail)))
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
