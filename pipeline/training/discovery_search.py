"""Adaptive cross-entropy search over variable-length actuator targets."""

import numpy as np

from .discovery_goals import violations

MIN_TICKS = 30
MAX_TICKS = 100
MAX_SEGMENTS = 12
LIMITS = (.80, .80, .13, .07, .23)
_FLOOR = np.array([.044, .044, .022, .018, .041, .115])
_PRIOR = np.array([.53, .51, .48, .38, .38, .56])
_BATCH = 16


def _encode(plan):
    encoded = np.zeros((len(plan), 6))
    encoded[:, :5] = np.array(plan)[:, :5]/LIMITS
    encoded[:, 5] = (2*np.array(plan)[:, 5]-MAX_TICKS-MIN_TICKS)/(MAX_TICKS-MIN_TICKS)
    return encoded


def _decode(params):
    params = np.clip(params, -1., 1.)
    return [tuple(map(float,row[:5]*LIMITS))+(int(round((MIN_TICKS+(row[5]+1)*(MAX_TICKS-MIN_TICKS)/2)/10))*10,)
            for row in params]


def _prior(rng, length):
    return rng.normal(0., _PRIOR, (length, 6))


def contact_proposals(bench, start_seed, rng, state=None, *, focus=False):
    """Sample raw waypoints in observed object frames, not action primitives."""
    if state is None:
        data, _, home = bench._reset(start_seed)
        positions = {obj.name: data.qpos[q:q+3].copy() for obj, _, _, q, _ in bench.objects}
    else:
        home = np.array(state["target"])
        positions = {name: np.array(pos) for name,pos in state["objects"].items()}
    active = [obj for obj, *_ in bench.objects if obj.name in bench.active]
    angles = np.arange(8)*np.pi/4
    directions = np.column_stack((np.cos(angles), np.sin(angles)))

    def priority(shifted):
        if not focus:
            valid,error = violations(bench.room,bench.goals,shifted)
            return not valid,error
        unmet = [error for g in bench.goals
                 for valid,error in [violations(bench.room,[g],shifted)] if not valid]
        return len(unmet),sum(unmet)

    def samples(points):
        previous = home.copy()
        for target, ticks in points:
            target = np.array(target)
            target[:2] = np.clip(target[:2],*bench.ws)
            delta = np.clip(target-previous,-np.array(LIMITS[:3]),LIMITS[:3])
            yield (*map(float,delta),0.,0.,ticks)
            previous += delta

    if focus and state is not None and violations(bench.room,bench.goals,positions)[0]:
        for _ in range(16):
            row = _prior(rng,1)*.45
            yield _decode(row)

    for sweep in range(4):
        ranked = []
        for obj in active:
            center = positions[obj.name]
            individual = [g for g in bench.goals if g.get("obj")==obj.name]
            if focus and individual and violations(bench.room,individual,positions)[0]:
                continue
            for d in directions:
                for distance in (.055,.085,.145,.215):
                    p = center[:2]+d*distance
                    shifted = dict(positions, **{obj.name: p})
                    ranked.append((*priority(shifted),rng.random(),obj,p))
        ranked.sort(key=lambda x:x[:3])
        for _,_,_,obj,endpoint in ranked:
            center = positions[obj.name][:2]
            order = rng.permutation(len(directions))
            if focus:
                order = sorted(order,key=lambda i:np.dot(directions[i],endpoint-center))
            for i in order:
                anchor = center+directions[i]*(.075,.095,.115,.068)[sweep]
                for clearance, high in ((.028,True),(.023,False),(.042,True)):
                    z = bench.room.height+clearance
                    points = [((*anchor,z),100),((*endpoint,z),100)]
                    if high:
                        points.insert(0,((*anchor,bench.room.height+.14),100))
                    yield list(samples(points))


def optimize(run, *, rng, budget, warm=None, update=None, proposals=None, extend=None):
    mean, spread = _prior(rng, 3), np.broadcast_to(_PRIOR, (3, 6)).copy()
    best_plan = best_result = None
    batch = []
    prefix = suffixes = None
    prefix_priority = (0.,0.)
    total_steps, stale = 0, 0
    for trial in range(1, budget+1):
        slot = trial % 10
        proposal = None
        if suffixes is not None and slot in (1, 2, 3, 6, 7):
            suffix = next(suffixes, None)
            if suffix is not None and len(prefix)+len(suffix) <= MAX_SEGMENTS:
                proposal = [*prefix, *suffix]
        if proposal is None and proposals is not None and slot not in (0,5) and not (warm and trial==1):
            proposal = next(proposals, None)
        source = "waypoint" if proposal is not None else "mutation"
        if proposal is not None:
            candidate = _encode(proposal)
        elif trial == 1 and warm:
            candidate = _encode(warm)
            mean = candidate.copy()
            spread = np.broadcast_to(_PRIOR, mean.shape).copy()
        elif slot == 5:
            candidate = mean+rng.normal(size=mean.shape)*spread
            source = "cem"
        elif warm and trial % 2 == 0:
            candidate = _encode(warm)
            i = int(rng.integers(len(candidate)))
            candidate[i] += rng.normal(0., [.036, .036, .040, .018, .018, .10])
        elif best_plan is not None and trial % 5 in (0, 1):
            candidate = _encode(best_plan)
            if trial % 5 == 0 and len(candidate) < MAX_SEGMENTS:
                i = int(rng.integers(0,len(candidate)+1))
                candidate = np.concatenate((candidate[:i], _prior(rng, 1), candidate[i:]))
            elif len(candidate)>2 and rng.random()<.24:
                candidate = np.delete(candidate, int(rng.integers(len(candidate))), axis=0)
            else:
                i = int(rng.integers(len(candidate)))
                candidate[i] += rng.normal(0., _PRIOR*.65)
        elif trial % 4 == 0:
            candidate = _prior(rng, int(rng.integers(max(2,len(mean)-1), min(MAX_SEGMENTS,len(mean)+1)+1)))
        else:
            candidate = mean+rng.normal(size=mean.shape)*spread
            source = "cem"
        plan = _decode(candidate)
        outcome = run(plan)
        if extend is not None:
            metrics = outcome["metrics"]
            state = metrics["control_end"]
            priority = (metrics["conditions_improved"], metrics["initial_error"]-metrics["error"])
            if (state is not None and len(plan) <= MAX_SEGMENTS-3 and metrics["contact_steps"]
                    and priority > prefix_priority):
                prefix, prefix_priority = plan, priority
                suffixes = extend(state)
        total_steps += outcome["metrics"]["steps"]
        if best_result is None or outcome["score"] > best_result["score"]:
            if best_result is None or outcome["score"] > best_result["score"]+1e-5:
                stale = 0
            best_plan, best_result = plan, outcome
        outcome["metrics"]["search_source"] = source
        batch.append((outcome["score"], _encode(plan)))
        if update is not None:
            update(trial, best_result, total_steps)
        if outcome["success"]:
            return plan, outcome, trial, total_steps
        if trial % _BATCH == 0:
            elite = sorted((x for x in batch if len(x[1])==len(mean)), key=lambda x: -x[0])[:4]
            batch.clear()
            if elite:
                values = np.stack([x[1] for x in elite])
                mean = .22*mean+.78*values.mean(axis=0)
                spread = np.maximum(_FLOOR, .62*spread+.38*values.std(axis=0))
            stale += 1
            if stale >= 2:
                stale = 0
                if len(mean) < MAX_SEGMENTS:
                    mean = np.vstack((mean, _prior(rng, 1)))
                    spread = np.vstack((spread, _PRIOR))
                spread = np.maximum(_PRIOR*.60, spread)
    return best_plan, best_result, budget, total_steps
