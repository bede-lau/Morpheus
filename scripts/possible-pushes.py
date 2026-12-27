#!/usr/bin/env python3
"""Which push requests could be carried out at all, by trying them in the simulator without the robot's eyes or caution.

The hand and its speeds are the robot's. Up to TRIES hand positions around the object's true shape are carried out from the
same start, with no camera, no safety margins and no look on the way. The benchmark's own grader judges each: the object
must move far enough to the asked side, stay on the counter, come to rest, and nothing else may be touched or moved.
"possible" means that one of them worked. Otherwise none did, which is strong evidence but not proof.
For the evaluator only: it says nothing about what the robot can do.

    python scripts/possible-pushes.py --out possible.jsonl
"""
import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import time

import numpy as np

TRIES = 30
DISTANCE = .115                 # m, in the middle of what the robot plans

_spec = importlib.util.spec_from_file_location("benchmark_task_sequence",Path(__file__).with_name("benchmark-task-sequence.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def shape(model, data, geom, rng, n=400):
    """Points all over one collision shape, in the world."""
    import mujoco as mj
    size,kind,d = model.geom_size[geom],mj.mjtGeom(int(model.geom_type[geom])),rng.normal(size=(n,3))
    if kind==mj.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[geom]
        first,count = model.mesh_faceadr[m],model.mesh_facenum[m]
        a,b,c = np.moveaxis(model.mesh_vert[model.mesh_vertadr[m]+model.mesh_face[first:first+count]],1,0)
        area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
        i,(u,v) = rng.choice(count,n,p=area/area.sum()),rng.random((2,n))
        u,v = np.where(u+v>1,1-u,u)[:,None],np.where(u+v>1,1-v,v)[:,None]
        p = a[i]+u*(b[i]-a[i])+v*(c[i]-a[i])
    elif kind==mj.mjtGeom.mjGEOM_BOX:
        p = d/np.abs(d).max(axis=1)[:,None]*size
    elif kind==mj.mjtGeom.mjGEOM_CYLINDER:
        wall,turn = rng.random(n)<.6,rng.random(n)*math.tau
        r = size[0]*np.where(wall,1.,np.sqrt(rng.random(n)))
        p = np.column_stack((r*np.cos(turn),r*np.sin(turn),size[1]*np.where(wall,rng.uniform(-1,1,n),np.sign(d[:,2]))))
    elif kind in (mj.mjtGeom.mjGEOM_ELLIPSOID,mj.mjtGeom.mjGEOM_SPHERE):
        p = d/np.linalg.norm(d,axis=1)[:,None]*(size if kind==mj.mjtGeom.mjGEOM_ELLIPSOID else size[0])
    else:
        raise ValueError(f"No sampling for shape {kind}.")
    return p@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]


def truth(world, index):
    """The target and everything else as they really are, in the robot's frame."""
    from pipeline.training.policy_interface import Target
    from pipeline.training.policy_rig import to_base
    b,rng = world.bench,np.random.default_rng(1)
    whole = [np.concatenate([shape(b.model,world.data,g,rng) for g in b.parts[p]]) for p in b.props]
    whole = [np.array([to_base(q) for q in p]) for p in whole]
    others = [p for i,p in enumerate(whole) if i!=index]
    own,empty = whole[index],np.empty((0,3))
    return Target(own,float(own[:,2].min()),tuple(np.median(own,axis=0)),np.concatenate(others) if others else empty,empty)


def drive(world, goals):
    """Send the hand from goal to goal at the robot's own speeds."""
    import mujoco as mj
    from pipeline.training.policy_interface import Setpoint,limit
    from pipeline.training.policy_rig import G1,command
    ticks,now = world.bench.frame_steps,world.commanded()
    for goal,step in goals:
        for _ in range(400):
            gap = np.subtract(goal.tool,now.tool)
            far = float(np.linalg.norm(gap))
            if far<.0005 and abs(goal.yaw-now.yaw)<.005:
                break
            aim = Setpoint(tuple(np.add(now.tool,gap*min(1.,step/max(far,1e-9)))),goal.yaw,0.,"push")
            following = limit(G1,now,aim,ticks*world.bench.dt)
            start,finish = command(now),command(following)
            for i in range(1,ticks+1):
                world.data.ctrl[world.bench.ctrl] = world.bench.signals(start+(finish-start)*(i/ticks))
                world._each(world.bench,world.data,"push")
                mj.mj_step(world.bench.model,world.data)
            now = following
        mj.mj_forward(world.bench.model,world.data)


def attempt(job):
    import mujoco as mj
    from pipeline.training import grasp_model,task_plan
    from pipeline.training.grasp_policy import LANDS
    from pipeline.training.policy_interface import Setpoint
    from pipeline.training.policy_rig import G1
    from pipeline.training.task_push import PushPolicy
    began = time.time()
    bench.scenes.props(job["props"])
    world = bench.build(dict(job,names="given"))
    step = task_plan.parse(job["text"]).steps[0]
    index = world.grader.index(step.target)
    world._wait(.3)
    target = truth(world,index)
    plan = PushPolicy(None,step.to.side)
    plan.reset(target,G1)
    rows = plan._rows()
    turn = np.cos(rows[:,3])*plan.way[0]+np.sin(rows[:,3])*plan.way[1]
    rows,turn = rows[turn>-.01],turn[turn>-.01]         # the open side of the hand never leads away from the object
    fits = (grasp_model.lands(rows,target,G1)<=LANDS)&grasp_model.clear(rows,target,G1,margin=0.)
    ends = np.array([r[:2]+(DISTANCE+plan._slack(r))*plan.way for r in rows]).reshape(-1,2)
    fits &= np.all((ends>=G1.low[:2])&(ends<=G1.high[:2]),axis=1)
    middle = np.median(target.points[:,:2],axis=0)
    cost = 1.-np.maximum(turn,np.sqrt(np.maximum(0.,1.-turn**2)))+4.*np.linalg.norm(rows[:,:2]-middle,axis=1)
    order = np.flatnonzero(fits)[np.argsort(cost[fits],kind="stable")]
    order = order[np.unique(np.linspace(0,len(order)-1,min(TRIES,len(order))).astype(int))] if len(order) else order
    state = np.empty(mj.mj_stateSize(world.bench.model,mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(world.bench.model,world.data,state,mj.mjtState.mjSTATE_INTEGRATION)
    failed,won = Counter(),None
    for n,i in enumerate(order,1):
        mj.mj_setState(world.bench.model,world.data,state,mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(world.bench.model,world.data)
        x,y,z,yaw = rows[i]
        ex,ey = ends[i]
        bx,by = ends[i]-.008*plan.way
        top = G1.high[2]
        world.grader.firsts[step.id] = world.data.xpos[world.bench.props[index]].copy()
        world.grader.begin(world.data)
        at = lambda *p:Setpoint(tuple(map(float,p)),float(yaw),0.,"push")
        drive(world,((at(*world.commanded().tool[:2],top),.03),(at(x,y,top),.03),(at(x,y,z),.015),(at(ex,ey,z),.004),
                     (at(bx,by,z),.004),(at(bx,by,z+.05),.003),(at(bx,by,top),.03)))
        for _ in range(round(1./world.bench.dt)):
            world._each(world.bench,world.data,"push")
            mj.mj_step(world.bench.model,world.data)
        mj.mj_forward(world.bench.model,world.data)
        ok,code,evidence = world.grader.grade(step,world.data)
        if ok:
            won = n
            break
        failed[code] += 1
    return dict(seed=job["seed"],group=job.get("group"),text=job["text"],station=job["station"],possible=won is not None,
                tried=won or len(order),fitting=int(fits.sum()),failed=dict(failed),seconds=round(time.time()-began,1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set",choices=("pushes","pushes-2"),default="pushes-2")
    parser.add_argument("--first",type=int,default=None)
    parser.add_argument("--count",type=int,default=None)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    kinds = (*bench.KINDS,"book")
    bench.scenes.props(kinds)
    first,count = {"pushes":(66400000,24),"pushes-2":(66410000,96)}[args.set]
    done = {json.loads(l)["seed"] for l in args.out.read_text().splitlines()} if args.out.exists() else set()
    with args.out.open("a") as stream:
        for job in bench.jobs(args.set,args.first or first,args.count or count):
            if job["seed"] in done:
                continue
            row = attempt(dict(job,props=kinds))
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            print(row["seed"],row["station"],row["text"],"|",row["possible"],"tried",row["tried"],"of",row["fitting"],row["failed"],row["seconds"],"s",flush=True)


if __name__=="__main__":
    main()
