"""Loopback training worker. Persistent reports are read-only after a restart."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from aiohttp import web
import mujoco
import torch

from .agents import Agents, IncompletePlan, compile_program, specifications
from .environment import Environment
from .learning import train
from .native_ppo import refine
from .preflight import preflight
from .physics import ROOT, PROPS, OBJECTS, World, DT
from .plan import CAPABILITIES, EXAMPLES, MAX_REQUEST, verify_request
from .trial import Trial, evaluate
from . import compute, so101, so101_ppo

RUNS = ROOT / ".morpheus/training"
PREFIX = "/api/training"
LINK_TIMEOUT = 10.
BUDGET = 24  # Upper bound on policy candidates per skill search, for a shared laptop.


class Cancelled(Exception):
    pass


def interpret(text, robot=None):
    # Preserve quantities and negations. Unknown requests must never be downgraded.
    cleaned = " ".join(text.lower().split()).rstrip(".!?")
    cleaned = re.sub(r"^(please |can you |could you )+| please$", "", cleaned)
    for op, pattern in {
        "pause": r"pause( the run)?|wait|hold on|stop for a moment",
        "resume": r"resume( the run)?|continue|keep going|go on",
        "slower": r"(go |move |walk |a bit )?slower|slow down( a bit)?|reduce speed",
        "normal": r"(go |resume |back to |return to )?normal speed|speed up|go faster",
        "farther": r"(push (it |the bowl )?(a bit )?(farther|further)|stop (a bit )?(farther|further) away)",
        "cancel": r"cancel( the run)?|stop|end the run",
        "nudge": r"nudge",
    }.items():
        if re.fullmatch(pattern, cleaned):
            if op == "farther" and robot and (cleaned.startswith("push") != (robot == "stretch")):
                raise ValueError("That change does not match this robot’s current skill.")
            return op
    raise ValueError("Use one instruction at a time. Try “slow down”, “pause”, “resume” or “cancel”.")


def skill_request(text):
    """Only pick/carry wording enters skill discovery; navigation keeps the fixed-stop planner."""
    from . import skill_learning
    return skill_learning.looks_like_transfer(text)


def atomic_report(folder, data):
    temp = folder / "report.tmp"
    with temp.open("w") as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(folder / "report.json")


def archived(ident):
    if not re.fullmatch("[a-f0-9]{24}", ident):
        raise web.HTTPNotFound()
    folder = RUNS / ident
    try:
        saved = json.loads((folder / "report.json").read_text())
    except (OSError, ValueError):
        raise web.HTTPNotFound() from None
    if saved.get("active"):
        saved.update(status="interrupted",active=False,qualified=False)
        saved["logs"].append(dict(seconds=0, message="Service restarted. Run interrupted. Start a new training job."))
        atomic_report(folder, saved)
    public = {k:saved.get(k) for k in ("id","robot","request","logs","results","frame","contract","calls","example","version","status",
                                      "skill")}
    if saved["robot"]=="so101":
        public["arm"]=dict(saved.get("arm") or {}, policyAvailable=(folder / "policy.json").is_file())
    return dict(public, active=False, qualified=False, archived=True, room=saved.get("room","lab"),
                environment=saved.get("environment"), physics=saved.get("physics"))


def verified(row, steps, condition, room=None):
    evidence = row.get("completed", [])
    if row.get("status") != "passed" or len(evidence) != len(steps):
        return False
    required = {"clean":[], "text":["slower"], "physical":["nudge"], "combined":["nudge","slower"]}
    if row.get("interventions") != required[condition]:
        return False
    arm = steps[0].startswith("push")
    last = 0
    destination = None
    try:
        scan = getattr(room,"kind",None)=="scan"
        if scan and (row["sweepClear"] is not True or row["sweptTicks"]!=round(row["seconds"]/DT)
                     or not 0 < row["traveledM"] <= 2*row["seconds"]):
            return False
        for i, (action, item) in enumerate(zip(steps, evidence), 1):
            duration = int(action[4:]) if action.startswith("wait") else .5
            if scan:
                if not action.startswith("wait"):
                    destination = action
                if destination is None:
                    return False
                point = room.goals[destination]
                if (item["destination"]!=destination or not math.dist(item["goal"],point)<1e-6
                        or not math.dist(item["goalXY"],room.xy(point))<1e-6
                        or not math.dist(item["measuredXY"],room.xy(item["actual"]))<1e-6):
                    return False
            if (item["step"] != i or item["action"] != action or item["contact"] is not arm
                    or not math.isfinite(item["time"]) or item["time"]-last < duration-1e-6
                    or item["hold"] != duration or len(item["goal"]) != 2 or len(item["actual"]) != 2):
                return False
            error = math.dist(item["goal"],item["actual"])
            if not (error <= (.014 if arm else .145) and abs(error-item["error"]) <= .000006):
                return False
            last = item["time"]
        return row["seconds"] == last and row["condition"] == condition
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


class Job:
    def __init__(self, robot, request, room="lab", environment=None):
        self.room_name = room
        self.room = None
        self.physics = {}
        self.example = so101.EXAMPLE if robot=="so101" else EXAMPLES[robot]
        if room=="kitchen":
            from .kitchen import Kitchen, EXAMPLES as demo_examples
            self.room = Kitchen(robot)
            self.example = demo_examples[robot]
        elif room=="custom":
            self.room = Environment(robot, environment)
            self.example = self.room.example
        elif room!="lab":
            raise ValueError("Unknown training environment.")
        self.id = secrets.token_hex(12)
        self.robot, self.request = robot, request
        self.folder = RUNS / self.id
        self.folder.mkdir(parents=True, mode=0o700)
        if room=="custom":
            (self.folder/"environment.json").write_text(json.dumps(environment,allow_nan=False))
        self.lock = threading.RLock()
        self.status = "checking"
        self.logs, self.results, self.attempts, self.live = [], [], [], []
        self.rejections = []
        self.cancel = threading.Event()
        self.agents = Agents(self.log, self.check)
        self.contract = self.frame = self.program = self.trial = self.live_id = None
        self.started = self.created = self.heartbeat = time.monotonic()
        self.active = True
        self.rate = 1.
        self.qualified = False
        self.skill = None
        self.log("Checking the whole request against this robot’s capabilities.")

    def log(self, message):
        entry = {"seconds":round(time.monotonic()-self.created,1), "message":message}
        with self.lock:
            self.logs.append(entry)
            with (self.folder / "events.jsonl").open("a") as f:
                print(json.dumps(entry), file=f)

    def check(self):
        if self.cancel.is_set():
            raise Cancelled()
        if time.monotonic()-self.started > getattr(self, "timeout", 300):
            if getattr(self, "timeout", 300) > 300:
                raise ValueError("This training worker reached its time limit.")
            raise ValueError("This run reached its five-minute time limit.")

    def snapshot(self):
        with self.lock:
            return dict(id=self.id, robot=self.robot, request=self.request, status=self.status,
                        logs=self.logs[-160:], results=self.results.copy(), frame=self.frame,
                        contract=self.contract, calls=len(self.agents.calls), qualified=self.qualified,
                        active=self.active, room=self.room_name, physics=self.physics.copy(),
                        environment=self.room.info() if self.room_name=="custom" else None,
                        example=self.example, version=mujoco.__version__,
                        liveId=self.live_id, rejected=self.rejections.copy(), skill=self.skill)

    def save(self):
        with self.lock:
            atomic_report(self.folder, {**self.snapshot(), "attempts":self.attempts, "live":self.live,
                        "agents":self.agents.calls, "program":asdict(self.program) if self.program else None})

    def run(self, operation):
        try:
            self.check()
            operation()
            self.check()
        except IncompletePlan as exc:
            self.log(str(exc))
            self.status = "refine"
        except Cancelled:
            if getattr(self, "setup", {}).get("device") in (None, "cpu", "cuda"):
                self.log("Cancelled. No further training or trials will run.")
            else:
                self.log("Stopped locally. Check your provider to confirm remote training has stopped.")
            self.status = "cancelled"
        except Exception as exc:
            self.log(str(exc)[:240] if isinstance(exc, (ValueError, FileNotFoundError)) else
                     f"Run stopped ({type(exc).__name__}). Check the local training service.")
            self.status = "failed"
        finally:
            with self.lock:
                if self.cancel.is_set():
                    self.status = "cancelled"
                    self.qualified = False
                if self.trial is not None:
                    self.trial.w.d.ctrl.fill(0)
                    self.trial.w.d.xfrc_applied.fill(0)
                    self.trial.w.command.fill(0)
                    self.live.append(dict(seed=self.live_seed, **self.trial.report(),
                                          outcome=self.status, rejected=self.rejections.copy()))
                    self.trial = None
                self.active = False
                try:
                    self.save()
                except (OSError, ValueError):
                    self.status = "failed"
                    self.qualified = False
                    self.logs.append(dict(seconds=round(time.monotonic()-self.created,1),
                        message="Could not save a verified report. Check local storage and retrain."))

    def train(self):
        if self.room_name=="kitchen" and self.robot=="g1" and skill_request(self.request):
            self.train_skill()
            return
        custom = self.room_name=="custom"
        if custom:
            try:
                answer = self.room.plan(self.request)
            except ValueError as exc:
                raise IncompletePlan(str(exc)) from exc
        else:
            answer = (self.agents.navigate(self.room, self.request) if self.room and not self.room.arm
                  else self.agents.facilitate(self.robot, self.request))
        self.log(answer["message"])
        if answer["task"] == "refine":
            self.status = "refine"
            return
        if answer.get("task") != "plan" or not answer.get("steps"):
            raise IncompletePlan("An ordered plan is required. No training was started.")
        steps = answer["steps"]
        try:
            if self.room:
                self.room.validate(self.request, steps)
            else:
                verify_request(self.request, self.robot, answer["object"], steps)
        except ValueError as exc:
            raise IncompletePlan(str(exc)) from exc
        self.contract = dict(robot=self.robot, task="plan", object=answer["object"], steps=steps,
                             request=self.request)
        if self.room:
            self.contract["room"]=self.room_name
            self.contract["mapRevision"]=self.room.info()["revision"]
            self.log("Room route checked. "+ " → ".join(steps))
        failures = None
        for attempt in (1,2):
            self.status = "designing"
            if custom:
                # Imported layouts and task text stay local. Apply the same bounds
                # as the language agents, using the reviewed walker defaults.
                scripts = {role: op+str(tuple(v[2] for v in bounds.values()))
                           for role,(op,bounds) in specifications(False).items()}
                self.program = compile_program(scripts, False)
            else:
                self.program = self.agents.design(self.contract, failures)
            self.check()
            self.status = "training"
            self.log("Building the room collision model and robot in MuJoCo." if self.room else
                     "Building the robot and NVIDIA SimReady object in MuJoCo.")
            self.world = World(self.robot, answer["object"], self.program.friction, **({"room":self.room} if self.room else {}))
            self.log("Checking the starting pose, contacts and stability in MuJoCo.")
            self.physics = {"preflight": preflight(self.world, self.program, steps)}
            self.check()
            self.log("Training on randomized starts, transitions and disturbances.")
            seed = 6 + attempt
            self.actor = train(self.robot, self.program, seed, self.log, self.check,
                               steps=steps, failed=failures["trials"] if failures else (),
                               targets=self.room.targets if self.room else None)
            self.log("Comparing native MuJoCo PPO with the starting policy.")
            preview = self.preview if getattr(self.room,"kind",None)=="scan" else None
            self.actor, metrics = refine(self.world, self.actor, self.program, steps, seed, self.log, self.check,
                                         **({"preview":preview} if preview else {}))
            self.physics["native"] = metrics
            self.check()
            path = self.folder / f"policy-{attempt}.pt"
            torch.save({"state":self.actor.state_dict(), "contract":self.contract,
                        "program":asdict(self.program), "seed":seed}, path)
            self.status = "testing"
            self.results = []
            self.log("Checking all steps on four new starts in MuJoCo.")
            first_seed = 10000 + secrets.randbelow(1000000)*4
            for number, condition in enumerate(("clean","physical","text","combined")):
                row = evaluate(self.world, self.actor, self.program, steps, first_seed+number, condition, self.check,
                               **({"preview":self.preview} if self.room else {}))
                if row["status"] == "passed" and not verified(row, steps, condition, self.room):
                    row.update(status="failed",reason="Step evidence did not cover the full plan.")
                self.results.append(row)
                self.log(f"{condition.capitalize()} trial {row['status']} · {row['seconds']}s · {row['reason']}")
                if row["status"] == "fault":
                    self.status = "fault"
                    return
            self.attempts.append(dict(program=asdict(self.program), results=self.results, checkpoint=path.name,
                                      physics=self.physics.copy()))
            self.check()
            failed = [row for row in self.results if row["status"] != "passed"]
            if not failed:
                self.frame = None
                self.qualified = True
                self.status = "ready"
                self.log("All four checks passed. Start a live run to try your own intervention.")
                return
            failures = dict(previous=asdict(self.program), trials=failed)
            self.save()
        self.status = "failed"
        self.log("Two attempts finished without passing every check. Review the failed trials.")

    def train_skill(self):
        """One composable pick-and-carry goal, learned by the real transfer physics."""
        from . import skill_learning as skills
        try:
            name = skills.rig()
            goal = skills.parse(self.request, skills.surfaces(self.room.items),
                                skills.PROXY_SURFACES if name == "proxy" else None)
            physics, search = skills.modules(name)
        except ValueError as exc:
            raise IncompletePlan(str(exc)) from exc
        self.contract = dict(robot=self.robot, task="skill", object=skills.OBJECT, steps=[goal["text"]],
                             request=self.request, room=self.room_name, mapRevision=self.room.info()["revision"],
                             transferRig=name)
        self.status = "training"
        summary = dict(goal=skills.clean({k:goal[k] for k in ("target","destination","offset","source")}),
                       target=skills.clean(goal["target"]), model=skills.model(name))
        self.log(f"Simulation mode: {skills.RIGS[name]['label']}. {skills.RIGS[name]['note']}")
        state = dict(evaluations=[], history=[], validations=[], frames=[], passed=False, seed=0, metrics=None, params=None)

        def publish(status, light):
            with self.lock:
                # While training, polls carry progress only. The finished job carries the
                # full frames, history and validations so the UI can replay it locally.
                self.skill = dict(goal=summary["goal"], target=summary["target"], status=status, budget=BUDGET,
                                  **{k:state.get(k) for k in ("params","metrics","score","reused","passed","reason","store",
                                                              "policy","seed")},
                                  model=summary["model"],
                                  evaluations=len(state["evaluations"]) if light else state["evaluations"],
                                  history=state["history"][-8:] if light else state["history"],
                                  validations=state["validations"], frames=[] if light else state["frames"])
        publish("training", True)

        def progress(message):
            # Every search log line refreshes the lightweight progress shown to the viewer.
            publish("training", True)
            self.log(message)
        store = skills.Store(RUNS / "skills" / name)  # one cache per rig; policies are not interchangeable
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # The search is serial; leave the other cores to MuJoCo and the viewer.
        try:
            def measured(*args, **kwargs):
                result = physics.run(*args, **kwargs)
                publish("training", True)  # every candidate: live count and its measured success
                return result
            state = skills.discover(measured, search.maximize, physics.BOUNDS, physics.INITIAL,
                                    goal, store.load(goal), log=progress, check=self.check, budget=BUDGET,
                                    progress=state)
            publish("testing", True)
            if state["passed"]:
                # Plain JSON policy: readable, portable, and replayable without torch.
                path = self.folder / "skill-policy.json"
                state["policy"] = path.name
                skills.write_json(path, dict(params=state["params"], contract=self.contract, seed=state["seed"],
                                             target=summary["target"], destination=goal["destination"],
                                             offset=goal["offset"], metrics=state["metrics"], rig=name,
                                             model=skills.model(name)))
                state["store"] = store.save(goal, state)
        finally:
            torch.set_num_threads(threads)
        publish("passed" if state["passed"] else "failed", False)
        # job.frame stays None: it is reserved for navigation frames and a skill
        # frame has a different shape. Skill frames live only in skill.frames.
        self.qualified = state["passed"]
        self.status = "passed" if state["passed"] else "failed"
        self.log("Held-out checks passed. The learned skill is saved and reusable. Its frames are ready for local replay."
                 if state["passed"] else "Skill not learned. " + state["reason"])

    def preview(self, frame):
        with self.lock:
            self.frame=frame

    def intervene(self, text, live_id):
        with self.lock:
            if not self.active or live_id != self.live_id:
                raise ValueError("This control belongs to a different run.")
            if text.strip().lower() in ("cancel","stop","end the run","cancel the run"):
                self.status = "cancelling"
                self.cancel.set()
                return
            if self.contract and self.contract.get("task")=="skill":
                raise ValueError("This skill replays from its saved frames. Use Cancel on an active search to stop it.")
            if self.status not in ("running","paused") or self.trial.status != "running":
                raise ValueError("Start a live run before intervening.")
            try:
                op = interpret(text, self.robot)
                if op == "cancel":
                    self.status = "cancelling"
                    self.cancel.set()
                    return
                if op in ("pause","resume"):
                    self.status = "paused" if op == "pause" else "running"
                else:
                    self.trial.change(op)
                    self.frame = self.trial.frame()
            except ValueError as exc:
                self.rejections.append(dict(text=text, reason=str(exc), step=self.trial.index+1))
                self.log(f"Change declined. {exc}")
                raise
            self.log({"pause":"Paused.", "resume":"Resumed.", "nudge":"Applied a short force pulse.",
                      "slower":"Reduced speed.", "normal":"Restored normal speed.",
                      "farther":"Replanned the remaining moves for the new marker."}[op])

    def play(self):
        self.live_seed = 5000000 + secrets.randbelow(1000000)
        trial = Trial(self.world, self.actor, self.program, self.contract["steps"], self.live_seed)
        with self.lock:
            self.check()
            self.trial = trial
            self.log("Live MuJoCo run started. You can intervene now.")
            self.status = "running"
            self.heartbeat = time.monotonic()
        deadline = time.monotonic()
        while True:
            with self.lock:
                self.check()
                now = time.monotonic()
                if now-self.heartbeat > LINK_TIMEOUT:
                    self.status = "fault"
                    self.log("Viewer connection lost. Simulation stopped. Start a fresh run.")
                    return
                if self.status != "paused":
                    before = len(trial.completed)
                    replans = len(trial.replans)
                    trial.tick()
                    self.frame = trial.frame()
                    if len(trial.replans)>replans:
                        self.log("Replanned from the current position · "+trial.replans[-1]["cause"])
                    if len(trial.completed) != before:
                        self.log(f"Verified step {before+1} of {len(trial.steps)} · {trial.steps[before]}")
                        self.save()
                    if trial.status != "running":
                        self.status = "partial" if self.rejections and trial.status == "passed" else trial.status
                        self.log("Original plan finished with rejected changes." if self.status == "partial"
                                 else f"Live trial {trial.status}. {trial.reason}")
                        return
                    deadline = max(deadline + .02 / self.rate, now)
                else:
                    deadline = now + .03
            time.sleep(max(0, deadline-time.monotonic()))


class ArmJob(Job):
    """Same worker, cancellation, reports and live-run controls as the other robots."""
    def __init__(self, request, setup=None, initial=None):
        self.setup = compute.options(setup)
        if initial is not None:
            compute.weights(initial, self.setup["sensor"])
        self.initial_policy = initial
        self.timeout = 300 if self.setup["device"] == "cpu" else compute.LIMIT + 150
        super().__init__("so101", request)
        self.arm = dict(history=[], updates=so101_ppo.UPDATES, batch=so101_ppo.BATCH, setup=self.setup, imported=initial is not None)

    def snapshot(self):
        with self.lock:
            return dict(super().snapshot(), arm=dict(self.arm, policyAvailable=(self.folder / "policy.json").is_file()))

    def train(self):
        if not so101.accepts(self.request):
            raise IncompletePlan("This tabletop supports one cube and one bowl. Try “"+so101.EXAMPLE+"”")
        self.contract = dict(robot="so101",task="pick-place",object="cube",steps=so101.STAGES)
        self.status="training"
        self.log(f"Starting {self.setup['device']} PPO with {self.setup['sensor']} observations.")
        def notify(event):
            with self.lock:
                self.arm = dict(self.arm, **event)
                if "hardware" in event:
                    self.log(f"Connected to {event['hardware']}. Preparing parallel simulations.")
        def report(point,clip):
            with self.lock:
                self.arm = dict(self.arm,history=[*self.arm["history"],point],preview=clip,
                                initial=self.arm.get("initial",clip))
                self.log(f'Update {point["update"]} · {point["placed"]}/{point["trials"]} placed.')
                if point["update"]==so101_ppo.UPDATES:
                    self.status="testing"
                if point["update"]%5==0:
                    self.save()
        self.actor,best,_,rows=compute.train(report, self.check, self.setup,
            initial=self.initial_policy, notify=notify)
        self.check()
        torch.save(dict(state=self.actor.state_dict(),update=best,seed=17,contract=self.contract),
                   self.folder/"so101-ppo.pt")
        table=compute.table_for(self.setup["sensor"])
        so101_ppo.rollout(table,self.actor,so101_ppo.PROBES.start,capture=True)
        count=sum(row["placed"] for row in rows)
        (self.folder/"policy.json").write_text(json.dumps(
            compute.policy(self.actor,self.setup["sensor"]),allow_nan=False))
        with self.lock:
            self.results=rows
            self.arm=dict(self.arm,best=best,preview=dict(**table.result(),frames=table.frames,update=best))
            self.qualified = count>=math.ceil(.8*len(rows))
            self.status="ready" if self.qualified else "failed"
            self.log(f"Checkpoint {best} placed {count}/{len(rows)} on held-out starts. "
                     + ("Ready for a fresh trial." if self.qualified else "Below the 80% practice threshold."))

    def play(self):
        seed=300_000+secrets.randbelow(1_000_000)
        def stream(frame, result):
            self.check()
            if time.monotonic()-self.heartbeat>LINK_TIMEOUT:
                raise ValueError("Viewer disconnected. Simulation stopped.")
            with self.lock:
                self.frame=dict(state=frame,**result)
            time.sleep(.02/self.rate)
        self.log("Running the selected policy on a new cube and bowl position.")
        self.status="running"
        self.heartbeat=time.monotonic()
        table=compute.table_for(self.setup["sensor"], stream=stream)
        so101_ppo.rollout(table,self.actor,seed)
        self.status="passed" if table.success else "failed"
        self.live.append(table.result())
        self.log("Cube placed and settled." if table.success else "The cube missed this trial. Try another start.")

    def intervene(self,text,live_id):
        if text.strip().lower()!="cancel":
            raise ValueError("Use Cancel to stop this SO-101 trial.")
        super().intervene(text,live_id)


@web.middleware
async def local_only(request, handler):
    origin = request.headers.get("Origin")
    if request.host.split(":")[0] not in {"127.0.0.1","localhost"} or (
            origin and (urlsplit(origin).hostname not in {"127.0.0.1","localhost"}
                        or urlsplit(origin).netloc != request.host)):
        raise web.HTTPForbidden()
    if request.method == "POST" and request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    try:
        return await handler(request)
    except (ValueError, RecursionError) as exc:
        return web.json_response({"error":str(exc)}, status=400)


def app(*, arm_only=False):
    service = web.Application(middlewares=[local_only], client_max_size=512*1024)
    creation = asyncio.Lock()
    previews = asyncio.Semaphore(2)
    jobs, tasks = {}, set()
    discovery = None
    if not arm_only:
        from .discovery_service import DiscoveryJobs, register_discovery, run_busy
        from .room_service import RoomStore, register_rooms
        discovery = DiscoveryJobs(ROOT / "output" / "skill-discovery",RoomStore(Path(os.getenv("MORPHEUS_ROOMS",ROOT / "output" / "rooms"))))

    def busy():
        return run_busy(jobs,discovery) if discovery else any(job.active for job in jobs.values())

    def launch(job, operation):
        job.active = True
        try:
            job.save()
        except (OSError, ValueError) as exc:
            job.active = job.qualified = False
            job.status = "failed"
            raise ValueError("Could not save the run. Check available storage.") from exc
        jobs[job.id] = job
        if len(jobs) > 8:
            jobs.pop(next(iter(jobs)))
        task = asyncio.create_task(asyncio.to_thread(job.run, operation))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def shutdown(_):
        if discovery and discovery.active:
            discovery.cancel.set()
        for job in jobs.values():
            if job.active:
                job.cancel.set()
        await asyncio.gather(*list(tasks),return_exceptions=True)
        if discovery:
            await discovery.shutdown()

    service.on_shutdown.append(shutdown)

    async def create(req):
        data = await req.json()
        if not isinstance(data,dict):
            raise ValueError("Expected a task and robot.")
        robot, text = data.get("robot"), data.get("task")
        if (not isinstance(robot,str) or (robot not in CAPABILITIES and robot!="so101") or not isinstance(text,str)
                or not text.strip() or len(text)>MAX_REQUEST or any(0xd800 <= ord(c) <= 0xdfff for c in text)):
            raise ValueError(f"Choose a robot and enter a task of up to {MAX_REQUEST} characters.")
        if busy():
            raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
        room = data.get("room","lab")
        if room not in ("lab","kitchen","custom") or (room!="custom" and "environment" in data):
            raise ValueError("Choose an imported room, the demo kitchen or the practice area.")
        if arm_only and robot!="so101":
            raise web.HTTPForbidden()
        if robot=="so101" and room!="lab":
            raise ValueError("Choose the SO-101 tabletop for this task.")
        async with creation:
            if busy():
                raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
            if robot != "so101" and ("setup" in data or "initial" in data):
                raise ValueError("This robot uses its own native training controller.")
            job = (ArmJob(text, data.get("setup"), data.get("initial")) if robot=="so101"
                   else await asyncio.to_thread(Job, robot, text, room, data.get("environment")))
            launch(job, job.train)
        return web.json_response(job.snapshot(), status=202)

    async def read(req):
        ident = req.match_info["id"]
        job = jobs.get(ident)
        if job and req.headers.get("X-Morpheus-Run") == job.live_id and job.live_id:
            job.heartbeat = time.monotonic()
        return web.json_response(job.snapshot() if job else archived(ident), headers={"Cache-Control":"no-store"})

    async def command(req):
        job = jobs.get(req.match_info["id"])
        if not job:
            raise web.HTTPNotFound()
        data = await req.json()
        if (not isinstance(data, dict) or not isinstance(data.get("text"),str)
                or not 1 <= len(data["text"]) <= 120 or any(0xd800 <= ord(c) <= 0xdfff for c in data["text"])):
            raise ValueError("Enter an intervention of 1–120 characters.")
        text = data["text"]
        if text == "start" and job.contract and job.contract.get("task")=="skill":
            raise ValueError("This skill has no live run. Replay its saved frames instead.")
        if text == "start":
            if job.active or not job.qualified or job.status == "cancelled" or data.get("liveId") != job.live_id:
                raise ValueError("A verified policy must be ready before starting.")
            if busy() or creation.locked():
                raise ValueError("Another run is active.")
            rate = data.get("rate", 1)
            if type(rate) not in (float,int) or rate not in (.25, .5, 1):
                raise ValueError("Choose a supported simulation speed.")
            job.rate = rate
            job.live_id = secrets.token_hex(12)
            job.rejections = []
            job.started = time.monotonic()
            job.status = "starting"
            job.frame = None
            launch(job, job.play)
        else:
            job.intervene(text, data.get("liveId"))
        return web.json_response(job.snapshot())

    async def kitchen(req):
        from .kitchen import Kitchen
        robot=req.match_info["robot"]
        if robot not in CAPABILITIES:
            raise web.HTTPNotFound()
        return web.json_response(Kitchen(robot).info())

    async def asset(req):
        prop = req.match_info["name"]
        if prop not in OBJECTS:
            raise web.HTTPNotFound()
        return web.FileResponse(PROPS / OBJECTS[prop] / "model.glb")

    async def preview_environment(req):
        data = await req.json()
        if not isinstance(data,dict):
            raise ValueError("Expected a robot and a measured room.")
        async with previews:
            room = await asyncio.to_thread(Environment,data.get("robot"),data.get("environment"))
        return web.json_response(room.info())

    async def axis_train(req):
        from . import embodiment
        data = await req.json()
        name = data.get("model") if isinstance(data, dict) else None
        if not isinstance(name, str) or name not in embodiment.MODELS:
            raise ValueError("Select a catalog model for the bench test.")
        if creation.locked() or busy():
            raise ValueError("Wait for the current run to finish.")
        async with creation:
            row = await asyncio.to_thread(lambda: next(embodiment.sweep(model=name)))
        return web.json_response(dict(task=embodiment.TASK, catalogRevision=embodiment.CATALOG["revision"],
                                      mujoco=mujoco.__version__, models=[row]))

    if not arm_only:
        service.router.add_post(PREFIX+"/axis", axis_train)

    async def compute_info(req):
        return web.json_response(await asyncio.to_thread(compute.choices),
                                 headers={"Cache-Control": "no-store"})

    async def download_policy(req):
        ident = req.match_info["id"]
        if not re.fullmatch("[a-f0-9]{24}", ident):
            raise web.HTTPNotFound()
        path = RUNS / ident / "policy.json"
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control":"no-store",
            "Content-Disposition": 'attachment; filename="so101-' + ident + '.json"'})

    service.router.add_get(PREFIX+"/compute",compute_info)
    service.router.add_get(PREFIX+"/{id}/policy",download_policy)

    if discovery:
        register_rooms(service,PREFIX,discovery.rooms)
        register_discovery(service,PREFIX,discovery,creation,busy)
        service.router.add_post(PREFIX+"/environment",preview_environment)
        service.router.add_get(PREFIX+"/kitchen/{robot}",kitchen)
    service.router.add_post(PREFIX, create)
    service.router.add_get(PREFIX+"/asset/{name}", asset)
    service.router.add_get(PREFIX+"/{id}", read)
    service.router.add_post(PREFIX+"/{id}", command)
    return service


if __name__ == "__main__":
    torch.set_num_threads(1)
    web.run_app(app(), host="127.0.0.1", port=int(os.getenv("MORPHEUS_TRAINING_PORT","8097")))
