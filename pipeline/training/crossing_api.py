"""One-use camera requests. Only the simulator and evaluator can see scene coordinates."""
import asyncio
import math
import secrets
import time

from aiohttp import web

from .crossing_world import CrossingWorld
from .crossing_control import Pilot
from .detour_control import DetourPilot
from .crowd_control import CrowdPilot
from .crowd_world import CrowdWorld, SCENARIOS
from .person_detection import local_detector


class Session:
    def __init__(self, robot, detour=None, crowd=None, scenario="case"):
        height = 1.25 if robot=="g1" else .54
        if crowd:
            self.sim = CrowdWorld(robot, crowd, scenario)
            self.pilot = CrowdPilot(height, local_detector())
        else:
            self.sim = CrossingWorld(robot, detour) if detour else CrossingWorld(robot)
            self.pilot = (DetourPilot if detour else Pilot)(height)
        self.id = secrets.token_hex(12)
        self.status = "running"
        self.ticket = None

    def issue(self, state):
        self.ticket = secrets.token_hex(12)
        self.issued = time.monotonic()
        return dict(state=state,ticket=self.ticket)

    def frame(self, data):
        fields = {"id","ticket","rgb","depth"}
        predictive = isinstance(self.pilot, (DetourPilot, CrowdPilot))
        if predictive and isinstance(data,dict) and "flank" in data:
            fields.add("flank")
        if (not isinstance(data,dict) or set(data) not in (fields,fields|{"command"})
                or data["id"]!=self.id or self.ticket is None or data["ticket"]!=self.ticket
                or self.status!="running"):
            raise ValueError("Old or invalid camera frame. Restart the camera run.")
        command = data.get("command")
        if command is not None and command not in ("block","clear","cross") and not (predictive and command=="reverse"):
            raise ValueError("Unknown cart command.")
        self.ticket = None
        # Never pass the render pose, object state, time schedule or user command
        # into the visual controller. Cart commands take effect after this exposure.
        if predictive:
            self.pilot.heading = self.sim.heading  # integrated local angular rates only
            self.pilot.flank = data.get("flank")
        decision = self.pilot.step(data["rgb"],data["depth"],time.monotonic()-self.issued)
        if command is not None:
            self.sim.command(command)
        try:
            state = self.sim.advance(decision["speed"],decision["turn"],sidestep=decision.get("lateral",0.))
        except (ValueError,RuntimeError) as exc:
            self.status = "failed"
            state = self.sim.state()
            decision.update(mode="stopped",reason=str(exc),speed=0.,turn=0.,lateral=0.)
        if self.status=="running" and decision["mode"]=="arrived":
            # An independent score can veto a false arrival, never drive the body.
            gap = math.dist(state["pose"]["eye"][:2],state["beacon"][:2])
            if .48 <= gap <= .92 and not state["contact"]:
                self.status = "passed"
            else:
                self.status = "failed"
                decision.update(mode="stopped",reason="The measured stop missed the marker.")
        if self.status=="running" and state["time"] >= 120:
            self.status = "failed"
            decision.update(mode="stopped",reason="Trial time limit reached.",speed=0.,turn=0.,lateral=0.)
        return dict(**self.issue(state),decision=decision,status=self.status,contact=state["contact"])


def register(service,prefix):
    session = None
    lock = asyncio.Lock()

    async def start(request):
        nonlocal session
        data = await request.json()
        if (not isinstance(data,dict) or set(data) not in ({"robot"},{"robot","detour"},{"robot","crowd","scenario"})
                or data["robot"] not in ("g1","go2") or data.get("detour") not in (None,"left","right")
                or data.get("crowd","right") not in ("left","right")
                or data.get("scenario","case") not in SCENARIOS):
            raise ValueError("Select a robot and supported crossing.")
        async with lock:
            session = await asyncio.to_thread(Session,**data)
            return web.json_response(dict(id=session.id,map=session.sim.room.info(),**session.issue(session.sim.state())))

    async def frame(request):
        data = await request.json()
        async with lock:
            if session is None:
                raise ValueError("Start a camera run first.")
            return web.json_response(await asyncio.to_thread(session.frame,data))

    service.router.add_post(prefix+"/crossing/start",start)
    service.router.add_post(prefix+"/crossing/frame",frame)
