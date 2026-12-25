"""Train the grasp scorer on procedural shapes and measured lifts. No catalogue prop is used."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import time
from typing import Callable

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")

import numpy as np

from . import grasp_model
from .policy_interface import Rig, Setpoint

SEEDS = 40_000_000      # training scenes only; evaluation never draws from this range
ROUNDED = .35
STEP = 1.2/127
PER_OBJECT = 14


@dataclass(frozen=True)
class Robot:
    """One robot as training sees it. The policy itself is only ever given the ``rig``.

    ``bench(items)`` returns a simulation with the members ManipulationBench has: model, q, ctrl, props, parts, jaws,
    palm, hand, reset() and signals(). ``arrange(items, rng)`` puts the objects where the hand can reach or raises
    ValueError. ``size`` scales the training shapes to the jaw.
    """
    rig: Rig
    bench: Callable
    camera: Callable        # bench -> full-resolution RGB-D sensor
    command: Callable       # Setpoint -> the argument of bench.signals
    to_base: Callable       # world position -> robot base frame
    arrange: Callable
    volume: str = "manipulation"
    size: float = 1.
    carry: Callable = lambda x,y: (x,y+.05)     # where a held object is carried to in a labelled grasp


def g1():
    from .kitchen_manipulation_physics import ManipulationBench
    from .policy_rig import G1, command, to_base
    from .semantic_scene import _fits, _footprints, _place
    from .vision_camera import HeadCamera

    def arrange(items, rng):
        boxes = _footprints(items)
        if not _fits(items,boxes):
            _place(items,boxes,rng)

    return Robot(G1,lambda items:ManipulationBench([dict(type="lift")],dict(semantic_objects=items,object={},hinge={}),
                                                   wrist_yaw=True),
                 lambda bench:HeadCamera(bench.model,kitchen=False,manipulating=True,scale=4),command,to_base,arrange)


def so101():
    from . import so101_bench as arm
    from .so101_rig import SO101
    from .vision_camera import HeadCamera

    return Robot(SO101,lambda items:arm.So101Bench(dict(semantic_objects=items)),
                 lambda bench:HeadCamera(bench.model,manipulating=True,visuals=bench.skin_visuals,scale=4,
                                         pose=arm.camera_pose(bench.place)),
                 arm.So101Bench.command,arm.to_base,arm.arrange,"so101",SO101.opening/grasp_model.OPENING,arm.carry)


ROBOTS = {"g1":g1,"so101":so101}


def shape(rng, rounded=0.):
    """One free-standing composite of primitives, 3-14 cm across. ``rounded`` is the extra share of ellipsoids."""
    from .semantic_scene import _piece,_flat_rest,_ring

    kind = rng.choice(("box","cylinder","ellipsoid","stack","ring","handle","cross"))
    if rounded and rng.random()<rounded:
        kind = "ellipsoid"
    a,b,h = rng.uniform(.018,.070),rng.uniform(.014,.050),rng.uniform(.013,.060)
    if kind=="box":
        parts = [_piece("box",(a,b,h),(0,0,h))]
    elif kind=="cylinder":
        parts = [_piece("cylinder",(b,h),(0,0,h))]
    elif kind=="ellipsoid":
        parts = _flat_rest([_piece("ellipsoid",(a,b,h),(0,0,h))])
    elif kind=="stack":
        top = rng.uniform(.010,.035)
        r = rng.uniform(.35,.95)
        parts = [_piece(rng.choice(("box",)),(a,b,h*.6),(0,0,h*.6)),
                 _piece("box",(a*r,b*r,top),(rng.uniform(-.3,.3)*a,0,h*1.2+top),.8)]
    elif kind=="ring":
        r = rng.uniform(.020,.042)
        t = rng.uniform(.004,.011)
        z = rng.uniform(.010,.034)
        parts = _ring(r,(t,z),z)
    elif kind=="handle":
        parts = [_piece("cylinder",(b,h),(0,0,h)),
                 _piece("box",(rng.uniform(.010,.022),.006,h*.6),(b+.010,0,h),.8)]
    else:
        parts = [_piece("box",(a,.4*b,h),(0,0,h)),_piece("box",(.4*b,a*.8,h*.8),(rng.uniform(-.4,.4)*a,0,h*.8),.8)]
    return kind,parts


def scene(seed, rounded=0., robot=None):
    robot = robot or g1()
    rng = np.random.default_rng(seed)
    items = []
    for i in range(int(rng.integers(1,5))):
        kind,parts = shape(rng,rounded)
        items.append(dict(category=f"shape {i}",kind=str(kind),xy=(float(rng.uniform(1.0,1.3)),float(rng.uniform(.6,1.06))),
                          yaw=float(rng.uniform(-math.pi,math.pi)),scale=robot.size*float(rng.uniform(.9,1.1)),
                          mass=float(rng.uniform(.05,.18)),friction=float(rng.uniform(.7,1.4)),
                          rgba=(*map(float,rng.uniform(.2,.9,3)),1.),parts=parts))
    robot.arrange(items,rng)
    return items


def _touch(bench, data, target, wrench):
    """Finger forces on the target, whether anything else supports it, and whether the hand hit a neighbour."""
    import mujoco as mj

    parts = {geom:i for i,body in enumerate(bench.props) for geom in bench.parts[body]}
    force,supported,hit = [0.,0.],False,False
    for k,(a,b) in enumerate(data.contact.geom):
        for geom,other in ((a,b),(b,a)):
            prop = parts.get(geom)
            if prop is None:
                continue
            if prop!=target:
                hit |= other in bench.sides or other in bench.body_geoms
            elif other in bench.sides:
                mj.mj_contactForce(bench.model,data,k,wrench)
                force[bench.sides[other]] += max(0.,float(wrench[0]))
            else:
                supported = True
    return force,supported,hit


def rollout(bench, grasp, target, rng, robot):
    """Label one grasp: a clean lift that keeps the object still in the hand through a carry and a hold.

    A small pose error stands in for camera and tracking error. Creep in the hand counts as failure because
    it becomes a drop over a longer hold.
    """
    import mujoco as mj
    from .kitchen_manipulation_physics import PAD_FORCE

    command,shut,k = robot.command,robot.rig.jaw_max,grasp_model.unit(robot.rig)
    x,y,z,yaw = map(float,np.asarray(grasp)+rng.normal(0,(.0025*k,.0025*k,.0015*k,.02)))
    data,_ = bench.reset()
    now = command(Setpoint((x,y,z+.10),yaw,0.))
    if not robot.rig.mirrored:
        yaw = robot.rig.wind((x,y,z,yaw))
        now = command(Setpoint((x,y,z+.10),yaw,0.))
    data.qpos[bench.q] = bench.signals(now)
    data.ctrl[bench.ctrl] = bench.signals(now)
    mj.mj_forward(bench.model,data)
    body = bench.props[target]
    start = data.xpos[list(bench.props)].copy()
    wrench = np.empty(6)
    gripped = None
    chunk = 5
    lift,aside = .13 if robot.rig.mirrored else robot.rig.rise,robot.carry(x,y)
    for goal,ticks in ((Setpoint((x,y,z),yaw,0.),60),(Setpoint((x,y,z),yaw,shut),85),
                       (Setpoint((x,y,z+lift),yaw,shut),110),(Setpoint((*aside,z+lift),yaw,shut),50),
                       (Setpoint((*aside,z+lift),yaw,shut),190)):
        finish = command(goal)
        for i in range(chunk,ticks+1,chunk):
            for _ in range(chunk):      # a bench may limit joint speed on every physics step
                bench.drive(data,now+(finish-now)*i/ticks)
                mj.mj_step(bench.model,data)
            _,_,hit = _touch(bench,data,target,wrench)
            if hit or data.warning.number.any():
                return False
        now = finish
        mj.mj_forward(bench.model,data)
        rise = data.xpos[body][2]-start[target][2]
        relative = data.xpos[body]-data.xpos[bench.hand]
        if goal.jaw and gripped is None:
            gripped = relative.copy()
        elif goal.jaw and (rise<.08 or np.linalg.norm(relative-gripped)>.025*k):
            return False
        if ticks==50:
            gripped = relative.copy()
    force,supported,_ = _touch(bench,data,target,wrench)
    others = np.delete(data.xpos[list(bench.props)]-start,target,axis=0)
    return bool(min(force)>=PAD_FORCE and not supported and np.linalg.norm(relative-gripped)<.010*k
                and (not len(others) or np.linalg.norm(others,axis=1).max()<.012))


_miner = _robot = None


def _start(robot, path=None):
    global _miner,_robot
    _robot = ROBOTS[robot]()
    if path:
        import torch
        torch.set_num_threads(1)
        _miner = grasp_model.load(path)


def examples(seed, robot=None):
    from .policy_perception import make_target
    from .semantic_perception import discover_candidates
    from .vision_perception import WORK_VOLUMES

    robot = robot or _robot or g1()
    rig = robot.rig
    try:
        items = scene(seed,ROUNDED if _miner is not None else 0.,robot)
    except ValueError:
        return None
    rng = np.random.default_rng(seed+7)
    bench = robot.bench(items)
    data,_ = bench.reset()
    camera = robot.camera(bench)
    frame = camera.capture(data,step=0,phase="train")
    calibration = dict(camera.calibration,pixel_scale=4,work_volume=WORK_VOLUMES[robot.volume])
    found = discover_candidates(frame.rgb,frame.depth,calibration)
    maps,scalars,labels,kinds,objects = [],[],[],[],[]
    for i,item in enumerate(items):
        at = robot.to_base((*item["xy"],0.))
        near = [(math.dist(c.estimate.pos_base[:2],at[:2]),c) for c in found]
        if not near or min(near,key=lambda n:n[0])[0]>.035:
            continue
        c = min(near,key=lambda n:n[0])[1]
        points = c.grasp_cloud[0]+rng.normal(0,rng.uniform(0,.0015),c.grasp_cloud[0].shape)
        target = make_target((c.grasp_cloud[0],c.grasp_cloud[1]),c.estimate.pos_base,frame.depth,calibration,rig,rig.home)
        target = replace(target,points=points)
        grasps = grasp_model.candidates(target,rig)
        if not len(grasps):
            continue
        usable = grasps[grasp_model.clear(grasps,target,rig)]
        pick = usable[rng.permutation(len(usable))[:PER_OBJECT-2]]
        if _miner is not None and len(usable):
            # Label what the previous scorer likes best: its mistakes there are the ones that reach the robot.
            best = np.argsort(-_miner.score(target,usable))[:24]
            pick = usable[np.unique(np.concatenate((rng.permutation(best)[:PER_OBJECT//2],
                                                    rng.permutation(len(usable))[:PER_OBJECT//2-2])))]
        blocked = grasps[rng.permutation(len(grasps))[:2]]
        chosen = np.concatenate((pick,blocked))
        for grasp in chosen:
            outcome = rollout(bench,grasp,i,rng,robot)
            m,s = grasp_model.features(target,[grasp],grasp_model.unit(rig))
            maps.append(m[0]); scalars.append(s[0]); labels.append(outcome); kinds.append(item["kind"]); objects.append(seed*10+i)
    if not labels:
        return None
    return (np.array(maps,np.float16),np.array(scalars,np.float32),np.array(labels),np.array(kinds),np.array(objects))


def recipe(robot):
    """Digest of everything that changes the meaning of a stored example, so an old dataset is never reused."""
    from hashlib import sha256
    from inspect import getsource
    from .policy_perception import make_target, without_hand

    parts = (grasp_model.frame,grasp_model.candidates,grasp_model.clear,grasp_model._maps,grasp_model.features,
             make_target,without_hand,_touch,rollout,scene,shape)
    constants = (grasp_model.SHAPE,float(grasp_model.ALONG[0]),float(grasp_model.ACROSS[0]),grasp_model.YAWS,
                 PER_OBJECT,robot.size,robot.rig)
    return sha256("".join(map(getsource,parts)).encode()+repr(constants).encode()).hexdigest()


def generate(count, workers, out, first=SEEDS, miner=None, robot="g1"):
    parts = []
    start = time.time()
    with ProcessPoolExecutor(workers,initializer=_start,initargs=(robot,miner and str(miner))) as pool:
        for k,row in enumerate(pool.map(examples,range(first,first+count),chunksize=8)):
            if row is not None:
                parts.append(row)
            if k%200==199:
                print(f"{k+1}/{count} scenes, {sum(len(p[2]) for p in parts)} grasps, {time.time()-start:.0f} s",flush=True)
    data = [np.concatenate(column) for column in zip(*parts)]
    np.savez_compressed(out,maps=data[0],scalars=data[1],labels=data[2],kinds=data[3],objects=data[4],
                        recipe=recipe(ROBOTS[robot]()),scenes=count)
    return data


def fit(data, *, members=3, epochs=14, seed=0, mirrored=True, start=None):
    """``start`` holds the networks of another robot to adapt instead of training from nothing."""
    import torch
    from torch.nn import functional as F

    maps,scalars,labels,_,objects = data
    scenes = objects//10
    holdout = scenes%10==0
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    scale = STEP
    M,S,Y = torch.from_numpy(maps),*(torch.from_numpy(np.asarray(v,np.float32)) for v in (scalars,labels))
    train,test = np.flatnonzero(~holdout),np.flatnonzero(holdout)
    states,scores = [],[]
    for member in range(members):
        torch.manual_seed(seed+member)
        rng = np.random.default_rng(seed+member)
        net = grasp_model.network().to(device)
        if start is not None:
            net.load_state_dict(start[member%len(start)])
        steps = epochs*math.ceil(len(train)/256)
        optimizer = torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,3e-3 if start is None else 1e-3,total_steps=steps)
        for _ in range(epochs):
            order = rng.permutation(train)
            for k in range(0,len(order),256):
                at = order[k:k+256]
                m,s,y = M[at].to(device).float()*scale,S[at].to(device),Y[at].to(device)
                if mirrored and rng.random()<.5:
                    m = m.flip(3)      # the jaws are symmetric
                loss = F.binary_cross_entropy_with_logits(net(m,s),y*.96+.02)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
        net = net.eval().cpu()
        print(f"member {member+1}/{members} trained",flush=True)
        states.append(net.state_dict())
        with torch.inference_mode():
            scores.append(torch.cat([torch.sigmoid(net(M[test[k:k+1024]].float()*scale,S[test[k:k+1024]])) for k in range(0,len(test),1024)]).numpy())
    p = np.mean(scores,axis=0)-np.std(scores,axis=0)
    truth = labels[test].astype(bool)
    best = {}
    for value,ok,ident in zip(p,truth,objects[test]):
        if ident not in best or value>best[ident][0]:
            best[ident] = value,ok
    liftable = {i for i,ok in zip(objects[test],truth) if ok}
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(len(p))
    auc = (ranks[truth].mean()-(truth.sum()-1)/2)/max(1,(~truth).sum())
    report = dict(train=len(train),test=len(test),positive=float(labels.mean()),auc=float(auc),
                  test_objects=len(best),top_choice=float(np.mean([ok for _,ok in best.values()])),
                  top_choice_when_possible=float(np.mean([best[i][1] for i in liftable])))
    return states,report


def _pack(maps):
    """Heights as int8 keep the set in memory. The rounding is under a millimetre, below the sensor noise."""
    packed = np.empty(maps.shape,np.int8)
    for k in range(0,len(maps),8192):
        packed[k:k+8192] = np.rint(np.clip(maps[k:k+8192].astype(np.float32),-1.2,1.2)/STEP)
    return packed


def _round(out, count, workers, first, miner, robot):
    if not out.is_file():
        generate(count,workers,out,first,miner,robot)
    saved = np.load(out)
    if "recipe" not in saved or str(saved["recipe"])!=recipe(ROBOTS[robot]()):
        raise SystemExit(f"{out} was generated by a different recipe. Move it away to generate a new one.")
    return [_pack(saved["maps"]),*(saved[k] for k in ("scalars","labels","kinds","objects"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes",type=int,default=6000,help="Scenes with random grasps")
    parser.add_argument("--mined",type=int,default=3000,help="Scenes that also label the first scorer's favourite grasps")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--data",type=Path,default=grasp_model.ROOT,help="Folder for the reusable datasets")
    parser.add_argument("--robot",choices=sorted(ROBOTS),default="g1")
    parser.add_argument("--start",type=Path,help="Weights of another robot to adapt instead of training from nothing")
    args = parser.parse_args()
    start = args.start and grasp_model.load(args.start).states()
    rig = ROBOTS[args.robot]().rig
    args.data.mkdir(parents=True,exist_ok=True)
    first,final = args.data/"round-1.pt",grasp_model.path(rig)
    data = _round(args.data/"grasp-data-1.npz",args.scenes,args.workers,SEEDS,None,args.robot)
    if not first.is_file():
        grasp_model.save(*fit(data,mirrored=rig.mirrored,start=start),first,rig)
    if args.mined:
        more = _round(args.data/"grasp-data-2.npz",args.mined,args.workers,SEEDS+args.scenes,first,args.robot)
        data = [np.concatenate(pair) for pair in zip(data,more)]
        del more
    states,report = fit(data,mirrored=rig.mirrored,start=start)
    # Networks from both rounds disagree in useful ways, so the final scorer keeps them all.
    states = grasp_model.load(first).states()+states
    report.update(members=len(states),scenes=args.scenes,mined=args.mined,first_seed=SEEDS)
    grasp_model.save(states,report,final,rig)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
