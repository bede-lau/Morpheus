"""Train the grasp scorer on procedural shapes and measured holds. No catalogue prop is used.

Shape, width, mass, balance, friction and clutter vary with the seed. Every example is one simulated grasp, and
``--rollouts`` fixes how many there are, so two trainers can be compared at equal cost. Finished parts are kept on disk
and a stopped run carries on from them.
"""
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

SEEDS = 61_500_000      # training scenes only; evaluation never draws from this range
STEP = 1.2/127
PER_OBJECT = 14
NEAR_MISSES = 2         # of those: grasps beside a good one or too close to a neighbour
PART = 60               # scenes per file on disk
CREEP = .020            # every held object sinks a little in this simulator: 4-15 mm in this hold for sound grips
RECYCLE = 8              # parts per worker before it is replaced
STALL = 1200             # seconds to wait for one part before giving up
SHAPES = dict(box=.14,cylinder=.09,ellipsoid=.28,stack=.09,ring=.08,handle=.08,cross=.07,neck=.08,cased=.09)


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
    carry: Callable | None = None       # where a held object is carried to in a labelled grasp; 12 cm sideways if not given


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


def shape(rng):
    """One free-standing composite of primitives, 3-15 cm across. Some are too wide for the hand on purpose."""
    from .semantic_scene import _piece,_flat_rest,_ring

    kind = str(rng.choice(list(SHAPES),p=np.array(list(SHAPES.values()))/sum(SHAPES.values())))
    # Half extents. The narrow side decides whether the hand fits, so it covers the whole opening evenly.
    b = rng.uniform(.013,.056)
    a = min(.074,b*rng.uniform(1.,2.6))
    h = rng.uniform(.013,.068)
    if kind=="box":
        parts = [_piece("box",(a,b,h),(0,0,h))]
    elif kind=="cylinder":
        parts = [_piece("cylinder",(b,h),(0,0,h))]
    elif kind=="ellipsoid":
        # A wide or flat one cannot be held at all and teaches nothing, so most are the size of a fruit.
        b,h = rng.uniform(.013,.047),rng.uniform(.018,.055)
        parts = _flat_rest([_piece("ellipsoid",(min(.072,b*rng.uniform(1.,2.4)),b,h),(0,0,h))])
    elif kind=="stack":
        low,top = h*rng.uniform(.3,.7),rng.uniform(.010,.035)
        r = rng.uniform(.35,.95)
        parts = [_piece("box",(a,b,low),(0,0,low)),_piece("box",(a*r,b*r,top),(rng.uniform(-.3,.3)*a,0,2*low+top),.8)]
    elif kind=="ring":
        r,t,z = rng.uniform(.020,.046),rng.uniform(.004,.011),rng.uniform(.010,.034)
        parts = _ring(r,(t,z),z)
    elif kind=="handle":
        parts = [_piece("cylinder",(b,h),(0,0,h)),_piece("box",(rng.uniform(.010,.022),.006,h*.6),(b+.010,0,h),.8)]
    elif kind=="cross":
        parts = [_piece("box",(a,.4*b,h),(0,0,h)),_piece("box",(.4*b,a*.8,h*.8),(rng.uniform(-.4,.4)*a,0,h*.8),.8)]
    elif kind=="neck":
        low,top = rng.uniform(.018,.045),rng.uniform(.008,.022)
        parts = [_piece("cylinder",(b,low),(0,0,low)),_piece("cylinder",(b*rng.uniform(.35,.7),top),(0,0,2*low+top),.8)]
    else:
        # Openwork: the camera sees slats and gaps, the hand meets the solid outline around them.
        solid = _piece("box",(a,b,h),(0,0,h))
        t = rng.uniform(.004,.009)
        across,up = rng.uniform(-1,1),rng.uniform(.25,.75)
        parts = [dict(solid,invisible=True,mass_share=.9),
                 *(dict(_piece("box",size,xyz,shade),mass_share=.1/5) for size,xyz,shade in (
                     ((a,t,h*up),(0,b-t,h*up),1.),((a,t,h*up),(0,t-b,h*up),1.),((t,b,h),(across*(a-t),0,h),.8),
                     ((a,b,t),(0,0,2*h*up-t),.9),((a*.5,b*.5,t),(0,0,2*h-t),.7)))]
    return kind,parts


def scene(seed, robot=None):
    robot = robot or g1()
    rng = np.random.default_rng(seed)
    items = []
    for i in range(int(rng.integers(1,5))):
        kind,parts = shape(rng)
        items.append(dict(category=f"shape {i}",kind=str(kind),xy=(float(rng.uniform(1.0,1.3)),float(rng.uniform(.6,1.06))),
                          yaw=float(rng.uniform(-math.pi,math.pi)),scale=robot.size*float(rng.uniform(.9,1.1)),
                          mass=float(rng.uniform(.04,.22)),friction=float(rng.uniform(.7,1.4)),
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


def vary(bench, items, rng):
    """Change what no camera can see: grip, surface friction and where the weight sits.

    The contact uses the larger friction of its two surfaces, so only a change to the pads makes a grip weaker.
    """
    model = bench.model
    model.geom_friction[list(bench.sides),0] = rng.uniform(1.1,1.6)
    fixed = model.geom_bodyid==0
    model.geom_friction[fixed,0] *= rng.uniform(.6,1.1)
    for body,item in zip(bench.props,items):
        size = np.max([np.add(np.abs(p["xyz"][:2]),(p["size"][0],p["size"][0] if p["shape"]=="cylinder" else p["size"][1]))
                       for p in item["parts"]],axis=0)*item["scale"]
        model.body_ipos[body,:2] += rng.uniform(-.2,.2,2)*size


def rollout(bench, grasp, target, rng, robot):
    """Try one grasp. Returns whether it lasted, whether it held while nothing pushed, and whether a neighbour was disturbed.

    It holds when the fingers alone carry the object sideways and keep it for a second. It lasts when it then also
    survives three pushes for two seconds, without creeping far or turning in the hand. Round objects seldom last, so
    the first answer is what tells their better grips from the worse ones. A small pose error stands in for camera
    and tracking error.
    """
    import mujoco as mj
    from .kitchen_manipulation_physics import PAD_FORCE

    command,shut,k = robot.command,robot.rig.jaw_max,grasp_model.unit(robot.rig)
    x,y,z,yaw = map(float,np.asarray(grasp)+rng.normal(0,(.0025*k,.0025*k,.0015*k,.02)))
    data,_ = bench.reset()
    if not robot.rig.mirrored:
        yaw = robot.rig.wind((x,y,z,yaw))
    now = command(Setpoint((x,y,z+(.10*k if robot.rig.mirrored else .10)),yaw,0.))
    data.qpos[bench.q] = bench.signals(now)
    data.ctrl[bench.ctrl] = bench.signals(now)
    mj.mj_forward(bench.model,data)
    body,props = bench.props[target],list(bench.props)
    start = data.xpos[props].copy()
    wrench = np.empty(6)
    weight = 9.81*float(bench.model.body_mass[body])
    pushes = rng.normal(size=(3,3))
    pushes *= weight*rng.uniform(.3,.8,(3,1))/np.linalg.norm(pushes,axis=1,keepdims=True)
    side = (-.12 if y>(robot.rig.low[1]+robot.rig.high[1])/2 else .12)*k
    up = z+(.125*k if robot.rig.mirrored else robot.rig.rise)
    aside = robot.carry(x,y) if robot.carry else (x,y+side)
    chunk,calm = 5,False
    gripped = turned = None
    moments = held = 0
    for name,goal,ticks in (("descend",Setpoint((x,y,z),yaw,0.),60),("close",Setpoint((x,y,z),yaw,shut),130),
                            ("lift",Setpoint((x,y,up),yaw,shut),110),("carry",Setpoint((*aside,up),yaw,shut),90),
                            ("calm",Setpoint((*aside,up),yaw,shut),200),("push",Setpoint((*aside,up),yaw,shut),400)):
        finish = command(goal)
        ramp = 90 if name=="close" else ticks
        for i in range(chunk,ticks+1,chunk):
            if name=="push":
                turn,at = divmod(i,130)
                data.xfrc_applied[body,:3] = pushes[turn] if turn<3 and 30<at<=60 else 0.
            for _ in range(chunk):      # a bench may limit joint speed on every physics step
                bench.drive(data,now+(finish-now)*min(1.,i/ramp))
                mj.mj_step(bench.model,data)
            force,supported,hit = _touch(bench,data,target,wrench)
            if hit or data.warning.number.any():
                return False,calm,bool(hit)
            if name in ("carry","calm","push"):
                moments += 1
                held += min(force)>=PAD_FORCE and not supported
                if i%25==0 and data.xpos[body][2]-start[target][2]<.08*k:
                    return False,calm,False
        now = finish
        mj.mj_forward(bench.model,data)
        relative = data.xpos[body]-data.xpos[bench.hand]
        if name=="close":
            gripped = relative.copy()
        elif name=="lift":
            if data.xpos[body][2]-start[target][2]<.08*k or np.linalg.norm(relative-gripped)>=.025*k:
                return False,False,False
            gripped,turned = relative.copy(),data.xquat[body].copy()
        elif name=="calm":
            others = np.delete(data.xpos[props]-start,target,axis=0)
            disturbed = bool(len(others) and np.linalg.norm(others,axis=1).max()>=.012*k)
            calm = bool(held>=.9*moments and not disturbed)
            if not calm:
                return False,False,disturbed
    others = np.delete(data.xpos[props]-start,target,axis=0)
    disturbed = bool(len(others) and np.linalg.norm(others,axis=1).max()>=.012*k)
    tilt = 2*math.acos(min(1.,abs(float(data.xquat[body]@turned))))
    lasting = held>=.95*moments and np.linalg.norm(relative-gripped)<CREEP*k and tilt<.35 and not disturbed
    return bool(lasting),True,disturbed


_miner = _robot = None


def _start(robot, path=None):
    global _miner,_robot
    _robot = ROBOTS[robot]()
    if path:
        import torch
        torch.set_num_threads(1)
        _miner = grasp_model.load(path,_robot.rig)


def examples(seed, robot=None):
    from .policy_perception import make_target
    from .semantic_perception import discover_candidates
    from .vision_perception import WORK_VOLUMES

    robot = robot or _robot or g1()
    rig = robot.rig
    try:
        items = scene(seed,robot)
    except ValueError:
        return None
    rng = np.random.default_rng(seed+7)
    k = grasp_model.unit(rig)
    bench = robot.bench(items)
    data,_ = bench.reset()
    camera = robot.camera(bench)
    frame = camera.capture(data,step=0,phase="train")
    calibration = dict(camera.calibration,pixel_scale=4,work_volume=WORK_VOLUMES[robot.volume])
    found = discover_candidates(frame.rgb,frame.depth,calibration)
    vary(bench,items,rng)
    maps,scalars,labels,kinds,objects = [],[],[],[],[]
    for i,item in enumerate(items):
        at = robot.to_base((*item["xy"],0.))
        near = [(math.dist(c.estimate.pos_base[:2],at[:2]),c) for c in found]
        if not near or min(near,key=lambda n:n[0])[0]>.045*k:
            continue
        c = min(near,key=lambda n:n[0])[1]
        points = c.grasp_cloud[0]+rng.normal(0,rng.uniform(0,.0015),c.grasp_cloud[0].shape)
        target = make_target((c.grasp_cloud[0],c.grasp_cloud[1]),c.estimate.pos_base,frame.depth,calibration,rig,rig.home)
        target = replace(target,points=points)
        grasps = grasp_model.candidates(target,rig)
        if not len(grasps):
            continue
        if len(grasps)>400:
            grasps = grasps[rng.permutation(len(grasps))[:400]]
        free = grasp_model.clear(grasps,target,rig)
        usable,count = grasps[free],PER_OBJECT-NEAR_MISSES
        pick = usable[rng.permutation(len(usable))[:count]]
        if _miner is not None and len(usable):
            # Label what the previous scorer likes best: its mistakes there are the ones that reach the robot.
            best = np.argsort(-_miner.score(target,usable))[:24]
            pick = usable[np.unique(np.concatenate((rng.permutation(best)[:count//2],
                                                    rng.permutation(len(usable))[:count-count//2])))]
        # Beside a usable grasp, or down onto a neighbour.
        beside = usable[rng.permutation(len(usable))[:NEAR_MISSES]]
        beside = beside+rng.uniform(-1,1,beside.shape)*(.015*k,.015*k,.010*k,.25)
        beside[:,2] = np.maximum(beside[:,2],target.support+.016*k)
        misses = np.concatenate((beside,grasps[~free]))
        for grasp in np.concatenate((pick,misses[rng.permutation(len(misses))[:NEAR_MISSES]])):
            outcome = rollout(bench,grasp,i,rng,robot)
            m,s = grasp_model.features(target,[grasp],rig)
            maps.append(_pack(m)[0]); scalars.append(s[0]); labels.append(outcome); kinds.append(item["kind"]); objects.append((seed-SEEDS)*10+i)
    if not labels:
        return None
    return np.array(maps),np.array(scalars,np.float32),np.array(labels,bool),np.array(kinds),np.array(objects)


def recipe(robot):
    """Digest of everything that changes the meaning of a stored example, so an old dataset is never reused."""
    from hashlib import sha256
    from inspect import getsource
    from .policy_perception import make_target, without_hand

    parts = (grasp_model.frame,grasp_model.candidates,grasp_model.clear,grasp_model._maps,grasp_model.features,
             grasp_model._faces,grasp_model._grip,make_target,without_hand,_touch,rollout,vary,scene,shape,examples)
    constants = (grasp_model.SHAPE,float(grasp_model.ALONG[0]),float(grasp_model.ACROSS[0]),grasp_model.YAWS,
                 grasp_model.RISES,PER_OBJECT,NEAR_MISSES,CREEP,sorted(SHAPES.items()),robot.size,robot.rig)
    return sha256("".join(map(getsource,parts)).encode()+repr(constants).encode()).hexdigest()


def _part(first):
    rows = [r for r in map(examples,range(first,first+PART)) if r is not None]
    return [np.concatenate(column) for column in zip(*rows)] if rows else None


def generate(folder, rollouts, workers, first, miner=None, robot="g1"):
    """Exactly ``rollouts`` labelled grasps, in seed order. Files that are already there are used and never rewritten."""
    folder.mkdir(parents=True,exist_ok=True)
    mark = dict(recipe=recipe(ROBOTS[robot]()),miner=grasp_model.load(miner,ROBOTS[robot]().rig).digest if miner else None,first=first)
    about = folder/"about.json"
    if about.is_file() and json.loads(about.read_text())!=mark:
        raise SystemExit(f"{folder} was generated by a different recipe. Move it away to generate a new one.")
    about.write_text(json.dumps(mark))
    file = lambda i: folder/f"{i:05d}.npz"
    parts,total,i = [],0,0
    spent = 0.
    pool = None
    waiting = {}
    started = 0
    try:
        while total<rollouts:
            if not file(i).is_file():
                if pool is not None and i not in waiting:       # this pool has done its share: fresh workers give back memory
                    pool.shutdown()
                    pool = None
                if pool is None:
                    pool,started = ProcessPoolExecutor(workers,initializer=_start,initargs=(robot,miner and str(miner))),0
                for j in range(i,i+workers+1):
                    # max_tasks_per_child would hang for ever on Python 3.12 once every worker has retired.
                    if j not in waiting and not file(j).is_file() and started<RECYCLE*workers:
                        waiting[j] = pool.submit(_part,first+j*PART)
                        started += 1
                began = time.time()
                data = waiting.pop(i).result(timeout=STALL)
                spent += time.time()-began
                temp = folder/"part.tmp.npz"
                np.savez_compressed(temp,seconds=time.time()-began,**(dict(zip(COLUMNS,data)) if data else {}))
                temp.replace(file(i))
            saved = np.load(file(i))
            if "labels" in saved:
                parts.append([saved[k] for k in COLUMNS])
                total += len(parts[-1][2])
            i += 1
            if i%20==0:
                print(f"{folder.name}: {i*PART} scenes, {total}/{rollouts} rollouts, {spent:.0f} s of new work",flush=True)
    except BaseException:
        for process in list((pool and pool._processes or {}).values()):
            process.kill()
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    data = [np.concatenate(column)[:rollouts] for column in zip(*parts)]
    return data,dict(rollouts=len(data[2]),scenes=i*PART,first_seed=first,data_digest=_digest(data),miner=mark["miner"],seconds=round(sum(float(np.load(file(j))["seconds"]) for j in range(i))))


COLUMNS = ("maps","scalars","labels","kinds","objects")


def _misordered(logits, truth, objects):
    """Loss for each pair of grasps on one object where the one that held is not rated above the one that did not.

    The policy compares grasps on one object only. Which object is easier does not matter to it.
    """
    import torch
    from torch.nn import functional as F

    same,total = objects[:,None]==objects[None],0.
    for c in range(truth.shape[1]):
        pairs = same&(truth[:,None,c]>truth[None,:,c])
        total = total+(F.softplus(logits[None,:,c]-logits[:,None,c])*pairs).sum()/pairs.sum().clamp(min=1)
    return total


def fit(data, *, members=3, epochs=14, seed=0, device=None, mirrored=True, start=None):
    """``start`` holds the networks of another robot to adapt instead of training from nothing."""
    import torch
    from torch.nn import functional as F

    maps,scalars,labels,kinds,objects = data
    scenes = objects//10
    holdout = scenes%10==0
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    M,S,Y = torch.from_numpy(maps),*(torch.from_numpy(np.asarray(v,np.float32)) for v in (scalars,labels[:,:2]))
    train,test = np.flatnonzero(~holdout),np.flatnonzero(holdout)
    swap,sign = list(grasp_model.MIRROR[0]),torch.tensor(grasp_model.MIRROR[1],dtype=torch.float32,device=device)
    mean,spread = S[train].mean(0),S[train].std(0).clamp(min=.02)
    group = np.unique(objects,return_inverse=True)[1]
    G,own = torch.from_numpy(group),[np.flatnonzero(group==i) for i in np.unique(group[train])]
    states,scores = [],[]
    for member in range(members):
        torch.manual_seed(seed+member)
        rng = np.random.default_rng(seed+member)
        net = grasp_model.network()
        if start is not None:
            net.load_state_dict(start[member%len(start)])
        net.mean.copy_(mean)
        net.spread.copy_(spread)
        net = net.to(device)
        steps = epochs*math.ceil(len(train)/256)
        optimizer = torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,3e-3 if start is None else 1e-3,total_steps=steps)
        for _ in range(epochs):
            order = np.concatenate([own[i] for i in rng.permutation(len(own))])     # grasps on one object stay together
            for k in range(0,len(order),256):
                at = order[k:k+256]
                m,s,y = M[at].to(device).float()*STEP,S[at].to(device),Y[at].to(device)
                if mirrored and rng.random()<.5:
                    m,s = m.flip(3),s[:,swap]*sign
                z = net(m,s)
                loss = F.binary_cross_entropy_with_logits(z,y*.96+.02,reduction="none").mean(0).sum()+_misordered(z,y,G[at].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
        net = net.eval().cpu()
        print(f"member {member+1}/{members} trained",flush=True)
        states.append(net.state_dict())
        with torch.inference_mode():
            scores.append(torch.cat([torch.sigmoid(net(M[test[k:k+1024]].float()*STEP,S[test[k:k+1024]])).mean(1) for k in range(0,len(test),1024)]).numpy())
    p = np.mean(scores,axis=0)-np.std(scores,axis=0)
    lasting,truth = labels[test,0].astype(bool),labels[test,1].astype(bool)
    best = {}
    for value,ok,ident,kind,last in zip(p,truth,objects[test],kinds[test],lasting):
        if ident not in best or value>best[ident][0]:
            best[ident] = value,ok,kind,last
    liftable = {i for i,ok in zip(objects[test],truth) if ok}
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(len(p))
    auc = (ranks[truth].mean()-(truth.sum()-1)/2)/max(1,(~truth).sum())
    report = dict(train=len(train),test=len(test),lasting=float(labels[:,0].mean()),held=float(labels[:,1].mean()),
                  disturbed=float(labels[:,2].mean()),auc=float(auc),
                  test_objects=len(best),top_choice=float(np.mean([b[1] for b in best.values()])),top_choice_lasting=float(np.mean([b[3] for b in best.values()])),
                  top_choice_when_possible=float(np.mean([best[i][1] for i in liftable])),
                  top_choice_when_possible_by_shape={str(k):[int(sum(best[i][1] for i in liftable if best[i][2]==k)),
                                                     sum(best[i][2]==k for i in liftable)] for k in np.unique(kinds)})
    return states,report


def _pack(maps):
    """Heights as int8 keep the set in memory. The rounding is under a millimetre, below the sensor noise."""
    return np.rint(np.clip(maps,-1.2,1.2)/STEP).astype(np.int8)


def _digest(data):
    """One digest over every example that was used."""
    from hashlib import sha256
    total = sha256()
    for column in data:
        total.update(np.ascontiguousarray(column).tobytes())
    return total.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts",type=int,default=304_000,help="Simulated grasps in all, over both rounds")
    parser.add_argument("--mined",type=float,default=.5,help="Share of them that also tries the first scorer's favourite grasps")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--data",type=Path,default=grasp_model.ROOT/"training",help="Folder for the reusable datasets")
    parser.add_argument("--out",type=Path,help="Where the weights go; the installed place by default")
    parser.add_argument("--robot",choices=sorted(ROBOTS),default="g1")
    parser.add_argument("--start",type=Path,help="Weights of another robot to adapt instead of training from nothing")
    args = parser.parse_args()
    start = args.start and grasp_model.load(args.start).states()
    rig = ROBOTS[args.robot]().rig
    # New weights never land on the file in use by the G1. Promotion decides about that.
    final = args.out or (grasp_model.ROOT/"grasp-v2.pt" if args.robot=="g1" else grasp_model.path(rig))
    second = round(args.rollouts*args.mined)
    began = time.time()
    data,made = generate(args.data/"round-1",args.rollouts-second,args.workers,SEEDS,None,args.robot)
    rounds = [made]
    first = args.data/f"round-1-{args.rollouts-second}.pt"
    fitting = 0.
    if not first.is_file():
        t = time.time()
        grasp_model.save(*fit(data,mirrored=rig.mirrored,start=start),first,rig)
        fitting += time.time()-t
    if second:
        # Far from the first round's seeds whatever its size, so that a larger budget never repeats a scene.
        more,made = generate(args.data/f"round-2-{args.rollouts-second}",second,args.workers,SEEDS+250_000,first,args.robot)
        rounds.append(made)
        data = [np.concatenate(pair) for pair in zip(data,more)]
        del more
    t = time.time()
    states,report = fit(data,mirrored=rig.mirrored,start=start)
    # Networks from both rounds disagree in useful ways, so the final scorer keeps them all.
    states = grasp_model.load(first,rig).states()+states
    fitting += time.time()-t
    report.update(members=len(states),rounds=rounds,rollouts=len(data[2]),simulation_seconds=sum(r["seconds"] for r in rounds),
                  fitting_seconds=round(fitting),run_seconds=round(time.time()-began),workers=args.workers,robot=args.robot,
                  recipe=recipe(ROBOTS[args.robot]()))
    grasp_model.save(states,report,final,rig)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
