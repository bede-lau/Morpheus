"""The simulated receiver: the one gate between a policy and the actuators, with commands off unless an operator turned them on.

No message, file or restart can turn commands on by itself. Everything that is unknown counts as unsafe. Every stop needs new
camera frames, a new check of the installed version and a new operator code. It drives a simulation only: there is no
hardware interface here.
"""
import argparse
import base64
import json
import math
import os
import secrets
import select
import sys
import time

from .bundle_store import DiskFiles, Lock, Store
from .policy_bundle import PROMOTION, Refused, check_fit, check_profile

EMPTY,DISARMED,ARMED = "EMPTY","DISARMED","ARMED"
CODE_SECONDS = 30.
EPS = 1e-9
REASONS = {
    "started":"The receiver has just started.",
    "activated":"A version was activated.",
    "rolled_back":"The receiver went back to the version before.",
    "operator":"The operator turned commands off.",
    "heartbeat_lost":"The operator station went silent.",
    "sensor_stale":"The camera frames are too old.",
    "sensor_invalid":"A camera frame could not be trusted.",
    "emergency_stop":"The emergency stop was pressed.",
    "link_lost":"The connection closed.",
    "new_session":"A new connection was opened.",
    "limit":"A command broke a limit.",
    "clock":"The clock went backwards.",
}


class Receiver:
    """``probe(bundle)`` runs the policy on its recorded inputs and raises ``Refused`` if the answers differ.

    ``clock`` times the watchdogs and may be simulated time. ``wall`` is Unix time, for expiry and the journal.
    """
    def __init__(self, store, profile, *, probe, clock=time.monotonic, wall=time.time, allow_standins=False,
                 token=lambda:secrets.token_hex(4)):
        self.store,self.profile,self.probe = store,check_profile(profile),probe
        self.clock,self.wall,self.allow_standins,self.token = clock,wall,allow_standins,token
        self.control = profile["control"]
        self.joints = profile["robot"]["joints"]
        self.probed = set()
        self.session = None
        self._forget()
        self.now = clock()
        self.issued = 0             # commands that reached the actuators
        self.last_command = None
        self.stopped_wall = None
        self.armed = False
        self._stop("started",log=False)
        last = next(iter(reversed(store.journal())),None)
        # The time of an unplanned death is unknown. The last entry is the closest thing on record.
        self._log("started",unclean=last is not None and last["state"]==ARMED,previous_entry=last and last["wall"])

    # State --------------------------------------------------------------------
    @property
    def state(self):
        return ARMED if self.armed else EMPTY if self.store.active is None else DISARMED

    def status(self):
        self._watch()
        transfer = self.store.transfer
        return dict(state=self.state,reason=None if self.armed else self.reason,active=self.store.active,
                    previous=next(iter(reversed(self.store.state["history"])),None),highest=self.store.state["highest"],
                    issued=self.issued,checkpoint=self.store.checkpoint() is not None,
                    transfer=None if transfer is None else dict(sha256=transfer.sha256,received=transfer.received,size=transfer.size))

    def _log(self, event, **more):
        active = self.store.active or {}
        self.store.log(dict(event=event,wall=self.wall(),state=self.state,reason=None if self.armed else self.reason,
                            version=active.get("version"),sha256=active.get("sha256"),**more))

    def _stop(self, reason, *, log=True, **more):
        """Turn commands off first. Everything else, and any failure of it, comes after."""
        was,self.armed = self.armed,False
        self.reason = reason
        self.code = None
        self.frames = []
        self.stopped = self.now
        if was or self.stopped_wall is None:
            self.stopped_wall = self.wall()
        if log:
            try:
                self._log("stopped" if was else "still_stopped",**more)
            except Refused:
                pass        # the next arm needs a working journal

    def _watch(self):
        """Run before every message is looked at, so that a late heartbeat or frame cannot hide a gap."""
        now = self.clock()
        if not math.isfinite(now) or now<self.now:
            if math.isfinite(now):
                self.now = now
            self.beat = self.frame = None
            self._stop("clock",log=self.armed)
            return
        self.now = now
        if self.armed:
            if self.beat is None or now-self.beat>self.control["heartbeat_timeout_s"]+EPS:
                self._stop("heartbeat_lost")
            elif self.frame is None or now-self.frame>self.control["max_observation_age_s"]+EPS:
                self._stop("sensor_stale")

    tick = _watch

    def _session(self, session):
        if self.session is None or session!=self.session:
            raise Refused("old_session")

    def _off(self):
        if self.armed:
            raise Refused("armed")

    # Link and inputs ----------------------------------------------------------
    def connect(self):
        self._watch()
        self.session = self.token()
        self._forget()
        self._stop("new_session")
        return self.session

    def disconnect(self):
        self._watch()
        self.session = None
        self._forget()
        self._stop("link_lost")

    def _forget(self):
        self.beat = self.frame = None
        self.pressed = None         # unknown until the button's state is reported
        self.beats = self.sequence = -1

    def heartbeat(self, session, number):
        self._watch()
        self._session(session)
        if type(number) is int and number>self.beats:       # a repeated heartbeat proves nothing
            self.beats,self.beat = number,self.now

    def emergency_stop(self, pressed):
        """The state of the button. This needs no session: a stop is taken from anyone."""
        self._watch()
        was,self.pressed = self.pressed,pressed is not False
        if self.pressed:
            self._stop("emergency_stop",log=self.armed or was is not True)

    def observe(self, session, t, valid=True):
        """A camera frame taken at ``t`` passed (or failed) the camera checks."""
        self._watch()
        self._session(session)
        good = type(t) in (int,float) and math.isfinite(t) and t<=self.now+EPS
        if valid is not True or not good:
            return self._bad_frame("sensor_invalid")
        if self.now-t>self.control["max_arrival_age_s"]+EPS or self.frame is not None and t<=self.frame:
            return self._bad_frame("sensor_stale")
        if self.frame is not None and t-self.frame>self.control["max_observation_age_s"]+EPS:
            self.frames = []        # a gap: count again
        self.frame = t
        if t>self.stopped:          # only frames taken after the stop count toward arming
            self.frames = [*self.frames,t][-self.control["fresh_frames"]:]

    def _bad_frame(self, reason):
        self.frames = []
        if self.armed:
            self._stop(reason)

    # Versions -----------------------------------------------------------------
    def begin(self, digest, size):
        self._watch()
        self._off()
        return self.store.begin(digest,size)

    def chunk(self, digest, offset, data):
        self._watch()
        self._off()
        return self.store.chunk(digest,offset,data)

    def _check(self, bundle):
        check_fit(bundle,self.profile,now=self.wall(),allow_standins=self.allow_standins)
        if bundle.sha256 not in self.probed:
            self.probe(bundle)
            self.probed.add(bundle.sha256)

    def verify(self, digest):
        """Every check that activation needs. A refused file is deleted, an unfinished one is kept."""
        self._watch()
        self._off()
        active = self.store.active
        try:
            bundle = self.store.arrived(digest)
            if active is None or active["sha256"]!=digest:
                self.store.check_order(bundle)
            self._check(bundle)
        except Refused as exc:
            transfer = self.store.transfer
            if exc.code not in ("incomplete","no_transfer","storage") and transfer is not None and transfer.sha256==digest:
                self.store.drop_transfer()
            self._note("refused",code=exc.code,detail=exc.detail,offered=str(digest)[:64])
            raise
        self.store.install(digest)
        self._note("verified",offered=digest,offered_version=bundle.version)
        return bundle.version

    def _note(self, event, **more):
        try:
            self._log(event,**more)
        except Refused:
            pass

    def activate(self, digest, operator):
        """Make an installed version active. Commands stay off. Repeating it changes nothing."""
        self._watch()
        self._off()
        self._operator(operator)
        if self.store.active is not None and self.store.active["sha256"]==digest:
            return self.store.active["version"]
        bundle = self.store.load(digest)
        self.store.check_order(bundle)
        self._check(bundle)
        self.store.activate(bundle)
        self._stop("activated",operator=operator)
        return bundle.version

    def rollback(self, digest, operator, reason):
        """Leave version ``digest`` for the one before it. Repeating it changes nothing."""
        self._watch()
        self._operator(operator)
        if digest in self.store.state["rejected"] and self.store.active["sha256"]!=digest:
            return self.store.active["version"]
        if self.store.active is None:
            raise Refused("nothing_active")
        if self.store.active["sha256"]!=digest:
            raise Refused("wrong_version")
        if self.armed:
            self._stop("operator",operator=operator)
        if not self.store.state["history"]:
            raise Refused("no_previous")
        self._check(self.store.load(self.store.state["history"][-1]["sha256"]))
        left = self.store.active["version"]
        self.store.rollback()
        self._stop("rolled_back",operator=operator,left_version=left,why=str(reason)[:200])
        return self.store.active["version"]

    # Arming -------------------------------------------------------------------
    @staticmethod
    def _operator(name):
        if type(name) is not str or not name.strip() or len(name)>80:
            raise Refused("no_operator")

    def _healthy(self):
        if self.store.active is None:
            raise Refused("nothing_active")
        if self.pressed is not False:
            raise Refused("emergency_stop")
        if self.beat is None or self.now-self.beat>self.control["heartbeat_timeout_s"]+EPS:
            raise Refused("no_heartbeat")
        if (len(self.frames)<self.control["fresh_frames"]
                or self.now-self.frames[-1]>self.control["max_observation_age_s"]+EPS):
            raise Refused("no_fresh_frames")

    def prepare(self, session, task="new", holds=None):
        """Check everything again and return what the operator must confirm, with a one-time code.

        ``task`` is "new" or "resume". To resume, ``holds`` is ``{"t": frame time, "steps": {step id: bool}}``: what perception
        saw of the finished steps in a frame taken after the stop.
        """
        self._watch()
        self._session(session)
        self._off()
        self.code = None
        self._healthy()
        bundle = self.store.load(self.store.active["sha256"])
        self._check(bundle)
        resume = self._resume(task,holds,bundle)
        self.code = dict(code=self.token(),sha256=bundle.sha256,until=self.now+CODE_SECONDS,task=task)
        return dict(code=self.code["code"],version=bundle.version,sha256=bundle.sha256,stopped_by=self.reason,task=task,next=resume,
                    evidence=bundle.record(PROMOTION)["how"])

    def _resume(self, task, holds, bundle):
        record = self.store.checkpoint()
        if task not in ("new","resume") or record is None and task=="resume":
            raise Refused("checkpoint_decision","There is no checkpoint." if record is None else "")
        if task=="new":
            if record is not None and holds!="discard":
                raise Refused("checkpoint_decision")
            return None
        following = next(s for s in record["steps"] if s["id"]==record["next"])
        if (record["robot"]!=self.profile["robot"]["name"] or record["scene_revision"]!=self.profile["scene"]["revision"]
                or following["kind"] not in bundle.manifest["task"]["kinds"]):
            raise Refused("checkpoint_mismatch")
        seen = holds if isinstance(holds,dict) else {}
        steps = seen.get("steps") if isinstance(seen.get("steps"),dict) else {}
        if seen.get("t") not in self.frames or any(steps.get(s["id"]) is not True for s in record["steps"] if s["verified"]):
            raise Refused("checkpoint_unconfirmed")
        return following["id"]

    def arm(self, session, code, digest, operator):
        """Turn commands on. ``code`` works once, for one version, and only if nothing stopped in between."""
        self._watch()
        self._session(session)
        self._off()
        self._operator(operator)
        expected,self.code = self.code,None
        if expected is None or type(code) is not str or not secrets.compare_digest(code.encode(),expected["code"].encode()) \
                or self.now>expected["until"]:
            raise Refused("wrong_code")
        if digest!=expected["sha256"] or digest!=self.store.active["sha256"]:
            raise Refused("wrong_version")
        self._healthy()
        if expected["task"]=="new":
            self.store.clear_checkpoint()
        recovery = self.wall()-self.stopped_wall
        # Logged before commands go on: a receiver that cannot keep its journal does not move.
        active = self.store.active
        self.store.log(dict(event="armed",wall=self.wall(),state=ARMED,reason=self.reason,version=active["version"],
                            sha256=digest,operator=operator,task=expected["task"],recovery_s=round(recovery,3)))
        self.last_command = None
        self.stopped_wall = None
        self.armed = True
        return recovery

    def disarm(self, operator="operator"):
        self._watch()
        if self.armed:
            self._stop("operator",operator=str(operator)[:80])

    # Commands -----------------------------------------------------------------
    def command(self, session, number, values, current=None):
        """Values for the actuators in joint order, or ``Refused`` and nothing may be written.

        ``current`` is what the actuators are holding now. The first command after arming must start from there.
        """
        self._watch()
        if not self.armed:
            raise Refused("not_armed",self.reason)
        self._session(session)
        if type(number) is not int or number<=self.sequence:
            raise Refused("duplicate_command")
        before = self.last_command[0] if self.last_command is not None else current
        try:
            values,before = [list(map(float,v)) for v in (values,before)]
            good = len(values)==len(before)==len(self.joints) and all(map(math.isfinite,(*values,*before)))
        except (TypeError,ValueError):
            good = False
        if good:
            step = 1/self.control["write_hz"]
            for v,b,j in zip(values,before,self.joints):
                # A joint may already rest a little outside its range. It may then only come back.
                inside = min(j["low"],b)-1e-6<=v<=max(j["high"],b)+1e-6
                good &= inside and abs(v-b)<=j["max_rate"]*step*1.001+1e-6
            # Commands may not come faster than the actuators are written.
            good &= self.last_command is None or self.now-self.last_command[1]>=step*.5
        if not good:
            self._stop("limit")
            raise Refused("limit")
        self.sequence = number
        self.last_command = values,self.now
        self.issued += 1
        return values

    # Checkpoint ---------------------------------------------------------------
    def checkpoint(self, session, record):
        """Remember which steps of a task are finished. ``record`` is ``task_sequence.brief()`` of issue 36, or its stand-in."""
        self._watch()
        self._session(session)
        if self.store.active is None:
            raise Refused("nothing_active")
        try:
            steps = record["steps"]
            ids = [s["id"] for s in steps]
            at = ids.index(record["next"])
            good = (len(set(ids))==len(ids) and all(type(s["kind"]) is str and s["verified"] is (i<at) for i,s in enumerate(steps))
                    and record["robot"]==self.profile["robot"]["name"]
                    and record["scene_revision"]==self.profile["scene"]["revision"]
                    and record["status"] in ("ready","running","interrupted")      # not finished, not stopped for safety
                    and (self.allow_standins or record.get("standin") is not True))
        except (KeyError,TypeError,ValueError):
            good = False
        if not good:
            raise Refused("checkpoint_mismatch")
        self.store.save_checkpoint(dict(record,earned_with=self.store.active))


# As a process -----------------------------------------------------------------
METHODS = {"status","connect","disconnect","heartbeat","emergency_stop","observe","begin","chunk","verify","activate","rollback",
           "prepare","arm","disarm","command","checkpoint","journal"}


def answer(receiver, message):
    name,args = message.get("do"),message.get("args",{})
    if name not in METHODS or not isinstance(args,dict):
        raise ValueError("Unknown request.")
    if name=="journal":
        return receiver.store.journal()
    if name=="chunk":
        args = dict(args,data=base64.b64decode(args["data"],validate=True))
    return getattr(receiver,name)(**args)


def serve(receiver, source, sink, simulated=None):
    """One JSON message per line. The end of the input is a lost connection."""
    pending = b""
    while True:
        # Without messages the watchdogs still run, so a stop is logged when it happens.
        if simulated is None and not select.select([source],[],[],.02)[0]:
            receiver.tick()
            continue
        data = os.read(source,1<<20)
        if not data:
            receiver.disconnect()
            return
        *lines,pending = (pending+data).split(b"\n")
        for line in lines:
            try:
                message = json.loads(line)
                if not isinstance(message,dict):
                    raise ValueError("Not an object.")
                if simulated is not None and "now" in message:
                    simulated[0] = float(message["now"])
                reply = dict(ok=True,result=answer(receiver,message))
            except Refused as exc:
                reply = dict(ok=False,code=exc.code,detail=exc.detail)
            except (ValueError,TypeError,KeyError,AttributeError) as exc:
                reply = dict(ok=False,code="bad_message",detail=f"{type(exc).__name__}: {exc}")
            sink.write(json.dumps(reply)+"\n")
            sink.flush()


def open_receiver(root, **options):
    """A receiver on a commissioned store: a folder with ``receiver.json``, the robot's own facts."""
    lock = Lock(root)
    store = Store(DiskFiles(root))
    profile = store.files.read("receiver.json",1_000_000)
    if profile is None:
        raise Refused("storage","Write receiver.json first: see docs/POLICY_BUNDLES.md.")
    receiver = Receiver(store,json.loads(profile),**options)
    receiver.lock = lock
    return receiver


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("store")
    parser.add_argument("--simulated-clock",action="store_true",help="each message carries the simulation time as \"now\"")
    parser.add_argument("--allow-standins",action="store_true",help="accept stand-in evidence, for rehearsals only")
    parser.add_argument("--no-probe",action="store_true",help="for tests of the receiver alone. Needs --allow-standins")
    args = parser.parse_args()
    if args.no_probe and not args.allow_standins:
        parser.error("--no-probe is for rehearsals with --allow-standins")
    from .bundle_model import probe_apart
    simulated = [0.] if args.simulated_clock else None
    try:
        receiver = open_receiver(args.store,probe=(lambda bundle:None) if args.no_probe else probe_apart,
                                 allow_standins=args.allow_standins,**({} if simulated is None else dict(clock=lambda:simulated[0])))
    except Refused as exc:
        print(json.dumps(dict(ok=False,code=exc.code,detail=exc.detail)),flush=True)
        raise SystemExit(1) from None
    print(json.dumps(dict(ok=True,result=receiver.status())),flush=True)
    serve(receiver,sys.stdin.fileno(),sys.stdout,simulated)


if __name__=="__main__":
    main()
