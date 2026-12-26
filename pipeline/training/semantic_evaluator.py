"""Physical evaluation of a completed language-lift command stream."""
import math

import mujoco as mj
import numpy as np


def associate(point, starts, base):
    xy = np.asarray(base)-point[:2]
    distances = sorted((math.dist(pos[:2],xy),i) for i,pos in enumerate(starts))
    if distances[0][0]>.07 or len(distances)>1 and distances[1][0]-distances[0][0]<.035:
        return None
    return distances[0][1]


class LiftTelemetry:
    def __init__(self, bench, data):
        self.model = bench.model
        self.props = list(bench.props)
        self.hand = bench.hand
        self.jaws = {geom:i for i,geom in enumerate(bench.jaws)}
        self.palm = bench.palm
        self.parts = {geom:i for i,body in enumerate(self.props) for geom in bench.parts[body]}
        self.starts = data.xpos[self.props].copy()
        self.samples = []
        self.wrench = np.empty(6)

    def sample(self,data,step):
        interactions = {}
        for i,(a,b) in enumerate(data.contact.geom):
            for geom,other in ((a,b),(b,a)):
                prop = self.parts.get(geom)
                if prop is None:
                    continue
                row = interactions.setdefault(prop,[0.,0.,False,False])
                jaw = self.jaws.get(other)
                if jaw is not None:
                    mj.mj_contactForce(self.model,data,i,self.wrench)
                    row[jaw] += max(0.,float(self.wrench[0]))
                    row[3] = True
                else:
                    row[2] = True
                    row[3] |= other==self.palm
        self.samples.append((step,data.xpos[self.props].copy(),tuple(data.xpos[self.hand]),interactions))

    def evaluate(self, point, base, *, height, pad_force):
        selected = associate(point,self.starts,base)
        if selected is None:
            return None
        others = [i for i in range(len(self.props)) if i!=selected]
        phases = {}
        interval,best_interval = [],[]
        closest = 1.
        max_lift = motion = 0.
        bilateral_ticks = unsupported_ticks = 0
        distractor_contact = False
        force = [0.,0.]
        if self.samples:
            steps,poses,hands,contacts = zip(*self.samples)
            poses = np.asarray(poses)
            rises = poses[:,selected,2]-self.starts[selected,2]
            max_lift = float(rises.max(initial=0.))
            closest = min(closest,float(np.linalg.norm(np.asarray(hands)-poses[:,selected],axis=1).min()))
            if others:
                motion = float(np.linalg.norm(poses[:,others]-self.starts[others],axis=2).max())
            for step,rise,contact in zip(steps,rises,contacts):
                left,right,supported,_ = contact.get(selected,(0.,0.,False,False))
                force = [left,right]
                distractor_contact |= any(i!=selected and row[3] for i,row in contact.items())
                bilateral = min(force)>=pad_force
                unsupported_ticks += int(not supported and rise>height)
                bilateral_ticks += int(bilateral)
                if rise>height and bilateral and not supported:
                    interval.append(force)
                    if len(interval)>len(best_interval):
                        best_interval = interval
                else:
                    interval = []
                phases[step] = "lift" if interval else "grasp" if bilateral else "control"
        return dict(selected=selected,closest=closest,max_lift=max_lift,motion=motion,
                    bilateral_ticks=bilateral_ticks,unsupported_ticks=unsupported_ticks,
                    distractor_contact=distractor_contact,force=force,lift_ticks=len(interval),
                    lift_best=len(best_interval),best_interval=best_interval,phases=phases)
