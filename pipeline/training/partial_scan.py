"""Evaluate missing scan bands against a withheld kitchen in MuJoCo.

Only a footprint sweep, not a locomotion trial. The ablation fills gaps with
free space as a deliberately optimistic control. No learned model is implied.
"""
import json
from pathlib import Path
import numpy as np
import mujoco as mj

GRID = Path(__file__).resolve().parents[2]/"output/kitchen/mesh-grid.npz"


def completion(free, occupied, proposed_free):
    """Proposals may change unknown cells only. Return training and verified masks."""
    if not (free.shape == occupied.shape == proposed_free.shape) or np.any(free & occupied):
        raise ValueError("Inconsistent observations.")
    unknown = ~(free | occupied)
    return free | (unknown & proposed_free), free.copy()


def rectangles(mask):
    """Exact decomposition. Merge identical runs in adjacent rows without bridging gaps."""
    active = {}
    for y, row in enumerate(np.vstack([mask, np.zeros(mask.shape[1], bool)])):
        ends = np.flatnonzero(np.diff(np.r_[False, row, False]))
        spans = set(zip(ends[::2], ends[1::2]))
        for span in sorted(set(active)-spans):
            yield (*span, active.pop(span), y)
        for span in spans:
            active.setdefault(span, y)


def rescan_regions(footprint, free, occupied, xs, ys):
    """Bound only the route's unsupported patches, in registered room metres."""
    if np.any(footprint & occupied):
        return dict(status="blocked", regions=[])
    unknown = footprint & ~(free | occupied)
    regions = [[round(float(xs[l]-.025),3), round(float(ys[b]-.025),3),
                round(float(xs[r-1]+.025),3), round(float(ys[t-1]+.025),3)]
               for l,r,b,t in rectangles(unknown)]
    return dict(status="rescan" if regions else "clear", regions=regions)


def boxes_xml(occupied, xs, ys):
    # Same 50 cm swept width as the planner. Extra 1 mm in the planner handles seams.
    geoms = []
    for l, r, b, t in rectangles(occupied):
        x, y = xs[l]+(r-l-1)*.025, ys[b]+(t-b-1)*.025
        geoms.append(f'<geom type="box" pos="{x} {y} .3" size="{(r-l)*.025} {(t-b)*.025} .3"/>')
    return '<mujoco><worldbody>'+''.join(geoms)+(
        '<body><freejoint/><geom type="box" size=".25 .25 .20"/></body></worldbody></mujoco>')


def collision_checker(occupied, xs, ys):
    model = mj.MjModel.from_xml_string(boxes_xml(occupied, xs, ys))
    data = mj.MjData(model)

    def collision(x, end):
        for y in np.linspace(-.91, end, 1+int(np.ceil((end+.91)/.025))):
            data.qpos[:3] = x, y, .22
            mj.mj_forward(model, data)
            if data.ncon:
                return True
        return False
    return collision


def path_endpoints():
    for x in (1.48,1.66,1.84,2.02,2.20,2.38,2.56):
        for end in (-.55,-.26,.2,.55,.95,1.35,1.85,2.18):
            yield x,end


def scenarios(*, include_reference_floor=False):
    with np.load(GRID, allow_pickle=False) as grid:
        xs, ys = grid["xs"], grid["ys"]
        i, j = np.where((ys>=-1.45)&(ys<2.55))[0], np.where((xs>=.8)&(xs<3.2))[0]
        xs, ys = xs[j], ys[i]
        occupied = grid["obstacle"][np.ix_(i,j)]
        floor = grid["floor"][np.ix_(i,j)]
    X,Y = np.meshgrid(xs,ys)
    for obstruction in (False, True):
        truth = occupied.copy()
        if obstruction:
            truth |= (abs(X-2.02)<.17) & (abs(Y-.94)<.14)
        check = collision_checker(truth, xs, ys)
        paths = []
        for x,end in path_endpoints():
            footprint = (abs(X-x)<=.276)&(Y>=-.91-.276)&(Y<=end+.276)
            paths.append((footprint,check(x,end)))
        for missing in (.25,.5):
            cut = round(len(ys)*missing)
            hidden = np.zeros_like(truth)
            start = int(np.argmin(abs(ys-.94)))-cut//2
            hidden[start:start+cut] = True
            blocked, free = truth & ~hidden, floor & ~truth & ~hidden
            case=(xs,ys,truth,hidden,blocked,free,paths,obstruction)
            yield (*case,floor) if include_reference_floor else case


def experiment():
    cases = []
    for xs,ys,truth,hidden,blocked,free,paths,obstruction in scenarios():
        X,Y = np.meshgrid(xs,ys)
        optimistic, verified = completion(free,blocked,np.ones_like(hidden))
        route = (abs(X-2.02)<=.276) & (Y>=-1.186) & (Y<=2.126)
        guidance = rescan_regions(route,free,blocked,xs,ys)
        for policy, allowed in (("observed_only",verified),("assume_free",optimistic)):
            accepted = [hit for footprint,hit in paths if allowed[footprint].all()]
            cases.append(dict(missing=float(hidden.mean()), addedObstacle=obstruction, policy=policy,
                tested=len(paths), accepted=len(accepted), collisions=sum(accepted),
                clearRejected=sum(not hit for _,hit in paths)-accepted.count(False),
                observedChanged=int(np.sum((allowed!=free)&(free|blocked))),
                supportedBoxes=len(list(rectangles(blocked))), aisleCheck=guidance))
    return cases


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
