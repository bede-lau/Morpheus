"""Run a plan one step at a time, look between steps, and remember enough to continue after an interruption.

This file knows nothing about cameras, robots or simulators. A ``world`` supplies those. The rules it keeps:
nothing moves until every step has been checked, an attempt is on disk before the arm sets off, only a fresh look
marks a step as done, a step that is done is never done again, and only a wholly verified task can be saved.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile

from . import task_plan

SCHEMA = 1
# Older workers allow resuming unknown stops. Only checkpoints with the new terminal stop
# need a new schema, so an approved rollback can still resume ordinary interrupted tasks.
SNAG_SCHEMA = 2
STEP_REPLANS = 2
TASK_REPLANS = 3
UNCLEAR = .04           # m more that the camera must see after a try that failed or that nobody saw the end of
SAVED_STARTS = 3
MAX_SKILLS = 64
POLICY_KEYS = {"policy","grasp_model"}      # what may differ when an operator lets another policy continue
# A failure that a fresh plan may fix, once a new look shows the target alone, at rest and out of the hand.
RETRY = {"slipped","missed","loose","slip","lift_short","grasp_miss","destination_moved","target_moved","placement_unverified","not_complete"}
# Nothing the robot saw can be trusted, or it touched what it should not have.
NEVER_RESUMED = {"not_confirmed","blind","stale_observation","invalid_observation","distractor_contact","fixture_contact","distractor_motion","unverified_target",
                 "neighbour_moved","unstable","wrong_identity","grader_disagrees","release_uncertain",
                 "carry_lost","carry_unseen","carry_slipping","identity_conflict"}
REASONS = {
    "absent":"I cannot find it in view.",
    "unsure":"I am not sure which object that is.",
    "ambiguous":"More than one object in view could be it.",
    "same_object":"Two of the names seem to mean one object.",
    "unsupported_description":"A camera cannot check that description.",
    "unreachable":"The arm cannot reach there.",
    "no_grasp":"There is no safe way to grasp it.",
    "no_space":"There is no clear space there.",
    "target_lost":"I lost sight of the object I was moving.",
    "reference_lost":"I lost sight of the object that marks the destination.",
    "target_ambiguous":"More than one object could be the one I was moving.",
    "target_covered":"Something kept covering the object.",
    "completed_step_undone":"Something changed a step that was already done. I will not redo it without being asked.",
    "hand_not_empty":"Something is in the hand. Take it out, then ask again.",
    "replan_limit":"It kept failing, so I stopped trying.",
    "timeout":"It took too long.",
    "cancelled":"Stopped by you.",
    **dict.fromkeys(NEVER_RESUMED,"I stopped for safety."),
    "not_confirmed":"It may have tipped over or stopped short, so the camera cannot confirm the move. Check it, then ask again.",
}
STOPS = set(REASONS)|RETRY


@dataclass(frozen=True)
class Seen:
    """One look. ``objects`` maps each name to its status, and when it was ``seen`` to where."""
    t: float
    objects: dict
    detail: object = None       # whatever the world needs to plan from this look


@dataclass(frozen=True)
class Outcome:
    ok: bool
    code: str | None
    reason: str | None
    commands: int
    evidence: dict | None = None


class Fault(RuntimeError):
    """The camera or the room could not be trusted during a look."""
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


class CheckpointError(ValueError):
    TEXT = {"checkpoint_corrupt":"The saved progress is damaged.",
            "checkpoint_schema":"The saved progress comes from another version.",
            "checkpoint_room":"The room changed since this task was saved.",
            "checkpoint_provenance":"The robot's software changed since this task was saved.",
            "checkpoint_policy":"Only an approved version that an operator named may continue this task.",
            "checkpoint_final":"This task has ended and cannot continue."}

    def __init__(self, code):
        super().__init__(self.TEXT[code])
        self.code = code


# Checkpoint ----------------------------------------------------------------------------------------------------------
def _digest(record):
    body = {k:v for k,v in record.items() if k!="sha256"}
    return sha256(json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def seal(record):
    return dict(record,sha256=_digest(record))


def _replace(path, value):
    """Write beside the file, reach the disk, then swap. A crash leaves the old file or the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value,handle,allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


_STATES = {"pending","running","verified","failed"}
_STATUS = {"ready","refused","running","interrupted","stopped","done"}


def _count(value):
    return type(value) is int and value>=0


def load(path):
    """The checkpoint, or CheckpointError. Everything the runner relies on is checked here."""
    try:
        record = json.loads(Path(path).read_text())
    except (OSError,ValueError) as exc:
        raise CheckpointError("checkpoint_corrupt") from exc
    if not isinstance(record,dict) or record.get("sha256")!=_digest(record):
        raise CheckpointError("checkpoint_corrupt")
    if record.get("schema") not in (SCHEMA,SNAG_SCHEMA):
        raise CheckpointError("checkpoint_schema")
    try:
        if record["schema"]==SNAG_SCHEMA:
            assert record["status"]=="stopped" and record["stop"]["code"]=="release_uncertain"
        plan = task_plan.validate(record["plan"],record["text"])
        steps = record["steps"]
        assert len(steps)==len(plan.steps) and record["status"] in _STATUS
        assert all(s["state"] in _STATES and _count(s["tries"]) and _count(s["commands"]) for s in steps)
        assert all(_count(record[k]) for k in ("replans","commands"))
        states = [s["state"] for s in steps]
        done = states.index("pending") if "pending" in states else len(states)
        assert all(s=="pending" for s in states[done:]) and all(s=="verified" for s in states[:max(0,done-1)])
        assert (record["status"]=="done")==(set(states)=={"verified"}) or record["status"]=="running"
        assert isinstance(record["objects"],dict) and set(record["objects"])<=set(plan.names())
    except (KeyError,TypeError,ValueError,AssertionError) as exc:
        raise CheckpointError("checkpoint_corrupt") from exc
    return record


def brief(record):
    """What an update or rollback needs to know about a task, without the robot's memory of the room."""
    states = [s["state"] for s in record["steps"]]
    left = [i+1 for i,s in enumerate(states) if s!="verified"]
    return dict(task=record["id"],status=record["status"],next=left[0] if left else None,robot=record["provenance"].get("rig"),
                scene_revision=record["room"]["revision"],sha256=record["sha256"],
                steps=[dict(id=p["id"],kind=p["action"],verified=s=="verified") for p,s in zip(record["plan"],states)])


# Runner --------------------------------------------------------------------------------------------------------------
class Run:
    def __init__(self, record, world, path, plan):
        self.record,self.world,self.path,self.plan = record,world,Path(path),plan
        self.seen = None
        self.listen = None      # called with the record after every change

    status = property(lambda self:self.record["status"])

    def _write(self, **changes):
        self.record = seal(dict(self.record,**changes))
        _replace(self.path,self.record)
        if self.listen is not None:
            self.listen(self.record)

    def _step(self, i, **changes):
        steps = [dict(s) for s in self.record["steps"]]
        steps[i].update(changes)
        return steps

    def _how(self, step):
        """Says so when a move is carried out as a push, because no lift was possible."""
        return dict(how="pushed") if step.id in getattr(self.world,"pushes",()) else dict(how=None)

    def _stop(self, code, reason=None, status="stopped", i=None, state=None):
        steps = self._step(i,state=state) if state else self.record["steps"]
        schema = SNAG_SCHEMA if code=="release_uncertain" else SCHEMA
        self._write(schema=schema,status=status,steps=steps,stop=dict(code=code,reason=reason or REASONS.get(code,"I stopped."),
                                                        step=None if i is None else i+1))
        return self.record

    def _look(self):
        self.seen = self.world.observe(self.plan.names(),self.record["objects"])
        kept = dict(self.record["objects"])
        for name,item in self.seen.objects.items():
            if item["status"]=="seen":
                kept[name] = {k:item[k] for k in ("position","support","size","points","view")}
        self.record = dict(self.record,objects=kept)
        return self.seen

    def _missing(self, names, lost=False):
        for name in names:
            item = self.seen.objects[name]
            if item["status"]!="seen":
                return item["status"],item.get("reason") or f'"{name}": {REASONS.get(item["status"],"not usable.")}'
        return None

    def check(self):
        """Look once and check every step that is still to do. Issues no command."""
        self._look()
        done = {i+1 for i,s in enumerate(self.record["steps"]) if s["state"]=="verified"}
        names = list(dict.fromkeys(n for s in self.plan.steps if s.id not in done for n in s.names()))
        problem = self._missing(names)
        if problem is None:
            places = {}
            for name in names:
                at = tuple(round(v,3) for v in self.seen.objects[name]["position"])
                if places.setdefault(at,name)!=name:
                    return "same_object",f'"{places[at]}" and "{name}" seem to be the same object.'
            problem = self.world.preflight(self.plan,self.seen,done)
        return problem

    def _holds(self, i, doubt=0.):
        """``doubt`` asks for that many metres more of a move to one side, because the object may have tipped over.
        It then shows another face, and the middle of what shows lies elsewhere."""
        step = self.plan.steps[i]
        more = dict(doubt=doubt) if doubt and step.to is not None and step.to.relation=="direction" else {}
        return self.world.holds(step,self.seen,self.record["steps"][i]["start"],**more)

    def _changed(self, i):
        """0, or how far a move to one side may be misread because the object now shows another height or outline."""
        step = self.plan.steps[i]
        if step.to is None or step.to.relation!="direction" or self.seen.objects[step.target]["status"]!="seen":
            return 0.
        return self.world.changed(step,self.seen,self.record["steps"][i].get("shape"))

    def _shape(self, step):
        """What the object looks like from its own base before its first try."""
        item = self.seen.objects[step.target]
        return [[round(x,4),round(y,4),round(z-item["support"],4)] for x,y,z in item["points"]]

    def _undone(self, before):
        """The first finished step that no longer holds. Its object may since have been moved by a later step."""
        for i in range(before):
            # The step at hand counts once it has been tried, because its result is what this look is for.
            tried = before<len(self.plan.steps) and self.record["steps"][before]["tries"]>0
            later = {s.target for s in self.plan.steps[i+1:before+tried]}
            step = self.plan.steps[i]
            if not later&set(step.names()) and self._holds(i) is not True:
                return i
        return None

    def _park(self):
        out = self.world.park()
        if out.commands:
            self.record = dict(self.record,commands=self.record["commands"]+out.commands)
        return out

    def go(self, check=None):
        """Work through the remaining steps. ``check`` returning False stops between and inside steps."""
        if self.record["status"] not in ("ready","running"):
            return self.record
        self._write(status="running",stop=None)
        for i,step in enumerate(self.plan.steps):
            if self.record["steps"][i]["state"]=="verified":
                continue
            try:
                result = self._do(i,step,check)
            except Fault as fault:
                tried = self.record["steps"][i]["tries"]
                result = self._stop(fault.code,str(fault),i=i,state="failed" if tried else None)
            if result is not None:
                return result
        self._write(status="done")
        return self.record

    def _do(self, i, step, check):
        """One step until the camera shows it done. Returns the final record if the task ended."""
        failure,clean = None,False
        while True:
            if check is not None and not check():
                self._write(status="interrupted")
                return self.record
            if self.seen is None:
                self._look()
            undone = self._undone(i)
            if undone is not None:
                return self._stop("completed_step_undone",f"Step {undone+1} no longer holds. "+REASONS["completed_step_undone"],i=i)
            state = self.record["steps"][i]
            holds = self._holds(i)
            # A try that failed, or that nobody saw the end of, needs a clearer picture. So does a changed shape, always:
            # then the move must be longer than anything that tipping over alone could look like.
            changed = self._changed(i) if state["tries"] else 0.
            doubt = max(changed,0. if clean or not state["tries"] else UNCLEAR)
            unsure = doubt>0 and (holds is True or changed>0) and self._holds(i,doubt=doubt) is not True
            if unsure and (holds is True or failure is None or failure.code in RETRY):
                # It may be there, or it may only have tipped over. Neither call it done nor move it a second time.
                return self._stop("not_confirmed",i=i,state="failed")
            if holds is True:
                self._write(steps=self._step(i,state="verified",verified_t=self.seen.t))
                self.seen = None
                return None
            # Not done. Decide from this picture alone whether the arm may set off.
            if failure is not None and failure.code not in RETRY:
                return self._stop(failure.code,failure.reason,i=i,state="failed")
            if not self.world.hand_empty():
                return self._stop("hand_not_empty",i=i,state="failed" if state["tries"] else None)
            problem = self._missing(step.names())
            if problem is None:
                done = {s.id for s in self.plan.steps if s.id!=step.id}
                problem = self.world.preflight(self.plan,self.seen,done)
            if problem is not None:
                code = problem[0]
                if state["tries"] and code in ("absent","ambiguous","unsure"):
                    target = self.seen.objects[step.target]["status"]!="seen"
                    code = ("target_lost" if code=="absent" else "target_ambiguous") if target else "reference_lost"
                return self._stop(code,problem[1],i=i,state="failed" if state["tries"] else None)
            replans = self.record["replans"]
            if state["tries"]:
                if state["tries"]>STEP_REPLANS or replans>=TASK_REPLANS:
                    last = failure or Outcome(False,(state["failures"] or ["interrupted"])[-1],None,0)
                    return self._stop("replan_limit",f"{REASONS['replan_limit']} The last problem: {last.code}.",i=i,state="failed")
                replans += 1
            # On disk before the first command, so that a crash leaves a known question and not a forgotten move.
            self._write(replans=replans,steps=self._step(i,state="running",tries=state["tries"]+1,**self._how(step),
                                                         start=list(self.seen.objects[step.target]["position"])
                                                         if state["start"] is None else state["start"],
                                                         shape=self._shape(step) if state["start"] is None else state.get("shape")))
            out = self.world.act(step,self.seen)
            failure,clean = None if out.ok else out,out.ok
            self.seen = None
            state = self.record["steps"][i]
            codes = state["failures"] if out.ok else [*state["failures"],out.code]
            self.record = dict(self.record,commands=self.record["commands"]+out.commands,
                               steps=self._step(i,commands=state["commands"]+out.commands,failures=codes))
            if not out.ok and out.code=="cancelled":
                self._write(status="interrupted")
                return self.record
            if not out.ok and out.code in NEVER_RESUMED:
                return self._stop(out.code,out.reason,i=i,state="failed")
            if step.action!="hold" or not out.ok:
                if not self.world.hand_empty():
                    return self._stop("hand_not_empty",i=i,state="failed")
                parked = self._park()
                if parked.code=="cancelled":
                    self._write(status="interrupted")
                    return self.record
                if not parked.ok:
                    return self._stop(parked.code,parked.reason,i=i,state="failed")
            self._look()
            if out.ok and self._holds(i) is not True:
                failure = Outcome(False,"not_complete","The camera does not show that this step is done.",0)
                self.record = dict(self.record,steps=self._step(i,failures=[*codes,"not_complete"]))


def start(text, world, path, *, plan=None):
    """Read the request, look, and check every step. The arm has not moved when this returns."""
    parsed = task_plan.parse(text) if plan is None else task_plan.validate(plan,text)
    blank = dict(state="pending",tries=0,start=None,commands=0,failures=[],verified_t=None)
    record = dict(schema=SCHEMA,id=secrets.token_hex(6),text=text,room=dict(world.room),provenance=dict(world.provenance),
                  plan=parsed.to_json(),steps=[dict(blank) for _ in parsed.steps],objects={},status="ready",stop=None,
                  replans=0,commands=0)
    run = Run(record,world,path,parsed)
    try:
        problem = ("hand_not_empty",None) if not world.hand_empty() else run.check()
    except Fault as fault:
        problem = fault.code,str(fault)
    if problem is None:
        run._write(steps=[dict(s,**run._how(step)) for s,step in zip(record["steps"],parsed.steps)])
    else:
        run._stop(*problem,status="refused")
    return run


def _policy_change(old, new, accept_policy, operator, approved):
    """What to note when another policy takes a task over, or CheckpointError. Only the policy and its weights may differ."""
    if accept_policy is None or any(old.get(k)!=new.get(k) for k in (set(old)|set(new))-POLICY_KEYS):
        raise CheckpointError("checkpoint_provenance")
    if (not isinstance(operator,str) or not operator.strip() or accept_policy!=new.get("grasp_model")
            or accept_policy not in approved):
        raise CheckpointError("checkpoint_policy")
    return dict(operator=operator.strip(),before={k:old.get(k) for k in sorted(POLICY_KEYS)},
                after={k:new.get(k) for k in sorted(POLICY_KEYS)})


def resume(path, world, *, accept_policy=None, operator=None, approved=()):
    """Pick a task up in a new process. It looks at every finished step again before the next one starts.

    ``accept_policy`` is the weights digest of the one other policy that an operator allows to continue, for example
    after a rollback. It must be the policy that is installed here and one of the ``approved`` digests.
    """
    record = load(path)
    if record["room"]!=dict(world.room):
        raise CheckpointError("checkpoint_room")
    now = json.loads(json.dumps(dict(world.provenance)))
    change = None if record["provenance"]==now else _policy_change(record["provenance"],now,accept_policy,operator,approved)
    if record["status"] in ("done","refused") or (record["stop"] or {}).get("code") in NEVER_RESUMED:
        raise CheckpointError("checkpoint_final")
    if change is not None:
        record = dict(record,provenance=now,policy_changes=[*record.get("policy_changes",[]),change])
    run = Run(record,world,path,task_plan.validate(record["plan"],record["text"]))
    if not world.hand_empty():
        run._stop("hand_not_empty")
        return run
    parked = run._park()                # the arm may have stopped in front of the camera
    if not parked.ok:
        run._stop(parked.code,parked.reason)
        return run
    run._write(status="ready",stop=None)
    return run


# Skills --------------------------------------------------------------------------------------------------------------
def _key(text):
    return json.dumps(task_plan.compact(task_plan.parse(text)),separators=(",",":"))


def _whole(record):
    return (record["status"]=="done" and record["steps"] and not record.get("policy_changes") and all(s["state"]=="verified" for s in record["steps"])
            and record["sha256"]==_digest(record))


def _skills(path):
    try:
        entries = json.loads(Path(path).read_text())
    except (OSError,ValueError):
        return {}
    return entries if isinstance(entries,dict) else {}


def save_skill(path, record, held, *, memory=None):
    """Keep a task only after all of it was verified, and all of it again from new starts."""
    if not _whole(record) or len(held)<SAVED_STARTS or not all(_whole(h) and h["plan"]==record["plan"] for h in held):
        raise ValueError("Only a task whose every step was verified, here and from three new starts, can be saved.")
    entry = seal({**{k:record[k] for k in ("schema","text","room","provenance","plan")},"memory":memory or {}})
    entries = _skills(path)
    key = _key(record["text"])
    entries.pop(key,None)
    entries[key] = entry
    while len(entries)>MAX_SKILLS:
        entries.pop(next(iter(entries)))
    _replace(path,entries)
    return entry


def load_skill(path, text, world):
    """A saved task for this request in this room that the installed policy can still run, else None."""
    entry = _skills(path).get(_key(text))
    try:
        if (entry["sha256"]!=_digest(entry) or entry["schema"]!=SCHEMA or entry["room"]!=dict(world.room)
                or entry["provenance"]!=json.loads(json.dumps(dict(world.provenance)))):
            return None
        task_plan.validate(entry["plan"],entry["text"])
    except (KeyError,TypeError,ValueError):
        return None
    return entry
