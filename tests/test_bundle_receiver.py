"""The receiver's gate: every order of events, and the single rules that the orders rest on."""
from collections import Counter, deque
import copy
from functools import lru_cache
import json
import unittest

from pipeline.training import bundle_store as S, policy_bundle as B
from tests.bundle_fixtures import NOW, bundle, digest, profile
from tests.receiver_world import World

V1 = bundle(version=1)
V2 = bundle(version=2,previous=V1)
NAMES = {digest(V1):1,digest(V2):2}


def refusal(action, *args, **kwargs):
    try:
        action(*args,**kwargs)
    except B.Refused as exc:
        return exc.code
    return None


class Explorer(World):
    """Adds an independent account of when commands may pass. It shares no code with the receiver."""
    def __init__(self):
        super().__init__()
        self.may = False            # whether commands may pass, from the events alone
        self.good = 0               # frames in a row taken since the last stop
        self.old = None             # the last arming message, for a late repeat
        self.passed = 0

    def _blocked(self):
        self.may,self.good = False,0

    def _next(self):
        """The version that would be delivered now."""
        return V1 if self.receiver.store.active is None else V2

    # Events. Each returns nothing; a refusal is a valid answer.
    def first_half(self):
        data = self._next()
        if refusal(self.receiver.begin,digest(data),len(data)) is None:
            refusal(self.receiver.chunk,digest(data),0,data[:len(data)//2])

    def rest(self):
        data = self._next()
        refusal(self.receiver.chunk,digest(data),len(data)//2,data[len(data)//2:])

    def verify(self):
        refusal(self.receiver.verify,digest(self._next()))

    def activate(self):
        before = self.receiver.store.active
        refusal(self.receiver.activate,digest(self._next()),"Ada")
        if self.receiver.store.active!=before:
            self._blocked()

    def duplicate_delivery(self):
        """Every message about versions that was ever sent arrives again."""
        r = self.receiver
        for data in (V1,V2):
            if digest(data) in r.store.state["rejected"] or NAMES.get((r.store.active or {}).get("sha256"),0)>=NAMES[digest(data)]:
                refusal(r.begin,digest(data),len(data))
                refusal(r.chunk,digest(data),0,data)
                refusal(r.verify,digest(data))
                if digest(data)!=(r.store.active or {}).get("sha256"):
                    assert refusal(r.activate,digest(data),"Ada") is not None
                else:
                    refusal(r.activate,digest(data),"Ada")
        if r.store.state["rejected"]:
            refusal(r.rollback,r.store.state["rejected"][-1],"Ada","again")

    def rollback(self):
        r = self.receiver
        before = r.store.active
        if before is not None:
            refusal(r.rollback,before["sha256"],"Ada","test")
            if self.may or r.store.active!=before:      # a refused rollback turns commands off too
                self._blocked()

    def healthy(self):
        if self.session is not None:
            self.tick()
            self.good += 1

    def heartbeat_loss(self):
        """Frames go on, the heartbeat does not, for longer than the limit. Then one late heartbeat arrives."""
        if self.session is not None:
            for _ in range(4):
                self.tick(beat=False)
            if self.may:
                self._blocked()         # frames after the stop count again, but none came after this one
            else:
                self.good += 4
            self.beat += 1
            self.receiver.heartbeat(self.session,self.beat)

    def stale_sensor(self):
        if self.session is not None:
            self.tick(late=.04)
            self._blocked()

    def silent_sensor(self):
        if self.session is not None:
            self.tick(frame=False)
            self.tick(frame=False)
            self._blocked()

    def emergency_stop(self):
        self.receiver.emergency_stop(True)
        self._blocked()

    def release(self):
        self.receiver.emergency_stop(False)

    def death(self):
        self.start()
        self._blocked()

    def reconnect(self):
        self.connect()
        self._blocked()

    def disconnect(self):
        self.receiver.disconnect()
        self.session = None
        self._blocked()

    def arm(self):
        if self.session is None:
            return
        r = self.receiver
        try:
            offer = r.prepare(self.session)
            message = (self.session,offer["code"],offer["sha256"],"Ada")
            r.arm(*message)
        except B.Refused:
            return
        self.old = message
        assert self.good>=3, "armed without three fresh frames"
        self.may = True

    def late_arm(self):
        """An arming message that was delayed or repeated."""
        if self.old is not None:
            assert refusal(self.receiver.arm,*self.old) is not None

    EVENTS = ("first_half","rest","verify","activate","duplicate_delivery","rollback","healthy","heartbeat_loss","stale_sensor",
              "silent_sensor","emergency_stop","release","death","reconnect","disconnect","arm","late_arm")

    def key(self):
        """Two worlds with the same key behave the same from here on."""
        r,s = self.receiver,self.receiver.store
        age = lambda t: None if t is None else round(r.now-t,3) if r.now-t<.2 else 9
        disk = tuple(sorted((n,d if n=="active.json" else len(d)) for n,d in self.files.data.items() if n!="journal.jsonl"))
        return (disk,r.armed,r.reason,age(r.beat),age(r.frame),len(r.frames),age(r.frames[-1]) if r.frames else None,r.pressed,
                r.session is None,self.old is not None,self.may,min(self.good,3),round(self.t-r.now,3),
                self.old is not None and self.old[0]==self.session)

    def check(self, before, event):
        r,s = self.receiver,self.receiver.store
        # Commands pass exactly when the events say they may, and nothing else moves the count.
        issued = r.issued
        answer = refusal(self.command)
        assert (answer is None)==self.may, f"command: {answer}, expected {'a pass' if self.may else 'a refusal'}"
        assert r.issued==issued+self.may
        assert r.state==("ARMED" if self.may else "EMPTY" if s.active is None else "DISARMED")
        # One active version or none, and its file is whole.
        if s.active is not None:
            assert B.read(self.files.data[f"versions/{s.active['sha256']}"],s.active["sha256"]).version==s.active["version"]
        was = before and before["sha256"]
        now = s.active and s.active["sha256"]
        assert was==now or event in ("activate","rollback"), "the active version changed by itself"


class EveryOrder(unittest.TestCase):
    def test_every_event_from_every_reachable_state(self):
        # Reading the same bytes always gives the same answer, so it is done once.
        plain,cached = S.read,lru_cache(None)(B.read)
        S.read = cached
        self.addCleanup(setattr,S,"read",plain)
        start = Explorer()
        seen,queue = {start.key():()},deque([start])
        steps,states = 0,Counter()
        while queue:
            world = queue.popleft()
            path = seen[world.key()]
            states[world.receiver.state] += 1
            for event in Explorer.EVENTS:
                following = world.copy()
                before = following.receiver.store.active
                try:
                    getattr(following,event)()
                    key = following.key()
                    following.copy().check(before,event)
                except AssertionError as exc:
                    self.fail(f"{' > '.join((*path,event))}: {exc}")
                steps += 1
                if key not in seen:
                    seen[key] = (*path,event)
                    queue.append(following)
        type(self).summary = dict(states=len(seen),transitions=steps,longest=max(map(len,seen.values())),**states)
        print(json.dumps(type(self).summary))
        self.assertGreater(states["ARMED"],2)
        # Version 2 was active, was left again and was then refused.
        self.assertTrue(any("rollback" in p and p.count("activate")==2 for p in seen.values()))


class Rules(unittest.TestCase):
    def ready(self, **options):
        w = World(**options)
        w.sha = w.install(V1)
        return w

    def test_commands_are_off_at_every_start(self):
        w = World()
        self.assertEqual(w.receiver.state,"EMPTY")
        w = self.ready()
        w.arm()
        self.assertEqual(w.command(),[0.,0.,0.])
        w.start()
        self.assertEqual((w.receiver.state,w.receiver.reason),("DISARMED","started"))
        w.connect()
        self.assertEqual(refusal(w.command),"not_armed")
        started = w.receiver.store.journal()[-2]
        self.assertTrue(started["unclean"])

    def test_nothing_about_versions_is_accepted_while_armed(self):
        w = self.ready()
        w.arm()
        r = w.receiver
        for action,args in ((r.begin,(digest(V2),len(V2))),(r.chunk,(digest(V2),0,b"x")),(r.verify,(w.sha,)),(r.activate,(w.sha,"Ada")),
                            (r.prepare,(w.session,)),(r.arm,(w.session,"x",w.sha,"Ada"))):
            self.assertEqual(refusal(action,*args),"armed")
        self.assertIsNotNone(w.command())

    def test_a_late_heartbeat_cannot_hide_the_gap(self):
        w = self.ready()
        w.arm()
        w.t += .2
        w.receiver.heartbeat(w.session,99)
        self.assertEqual((w.receiver.state,w.receiver.reason),("DISARMED","heartbeat_lost"))

    def test_a_repeated_heartbeat_does_not_count(self):
        w = self.ready()
        w.arm()
        for _ in range(4):
            w.t += .05
            w.receiver.heartbeat(w.session,w.beat)
            w.receiver.observe(w.session,w.t)
        self.assertEqual(w.receiver.reason,"heartbeat_lost")

    def test_bad_frames_stop_the_arm(self):
        nan,inf = float("nan"),float("inf")
        for change,reason in (((lambda t:t-.03),"sensor_stale"),((lambda t:t-.05),"sensor_stale"),((lambda t:t+1),"sensor_invalid"),
                              ((lambda t:nan),"sensor_invalid"),((lambda t:-inf),"sensor_invalid"),((lambda t:None),"sensor_invalid"),
                              ((lambda t:"1"),"sensor_invalid")):
            w = self.ready()
            w.arm()
            w.t += .05
            w.receiver.observe(w.session,change(w.t))
            self.assertEqual((w.receiver.state,w.receiver.reason),("DISARMED",reason))
        w = self.ready()
        w.arm()
        w.t += .05
        w.receiver.observe(w.session,w.t,False)
        self.assertEqual(refusal(w.command),"not_armed")

    def test_frames_from_before_the_stop_do_not_count(self):
        w = self.ready()
        w.connect()
        for _ in range(3):
            w.tick()
        w.receiver.emergency_stop(True)
        w.receiver.emergency_stop(False)
        # Taken before the stop, delivered after it.
        w.t += .01
        w.receiver.observe(w.session,w.t-.005)
        self.assertEqual(len(w.receiver.frames),1)
        w.receiver.emergency_stop(True)
        w.receiver.emergency_stop(False)
        w.t += .01
        w.receiver.observe(w.session,w.t-.0101)
        self.assertEqual(w.receiver.frames,[])
        self.assertEqual(refusal(w.receiver.prepare,w.session),"no_fresh_frames")

    def test_frames_from_before_a_gap_do_not_count(self):
        w = self.ready()
        w.connect()
        w.tick()
        w.tick()
        w.t += 1
        w.tick()
        self.assertEqual(refusal(w.receiver.prepare,w.session),"no_fresh_frames")

    def test_frames_from_before_an_activation_do_not_count(self):
        w = self.ready()
        w.connect()
        for _ in range(3):
            w.tick()
        w.install(V2)
        self.assertEqual(w.receiver.reason,"activated")
        self.assertEqual(refusal(w.receiver.prepare,w.session),"no_fresh_frames")

    def test_an_unknown_stop_button_counts_as_pressed(self):
        w = self.ready()
        w.session = w.receiver.connect()
        for _ in range(3):
            w.tick()
        self.assertEqual(refusal(w.receiver.prepare,w.session),"emergency_stop")
        w.receiver.emergency_stop(None)
        self.assertEqual(refusal(w.receiver.prepare,w.session),"emergency_stop")

    def test_the_code_works_once_for_one_version_and_not_for_long(self):
        w = self.ready()
        w.connect()
        r = w.receiver
        def offer():
            for _ in range(3):
                w.tick()
            return r.prepare(w.session)["code"]
        self.assertEqual(refusal(r.arm,w.session,"guess",w.sha,"Ada"),"wrong_code")
        code = offer()
        self.assertEqual(refusal(r.arm,w.session,"guess",w.sha,"Ada"),"wrong_code")
        self.assertEqual(refusal(r.arm,w.session,code,w.sha,"Ada"),"wrong_code")     # a wrong guess uses it up
        self.assertEqual(refusal(r.arm,w.session,offer(),digest(V2),"Ada"),"wrong_version")
        self.assertEqual(refusal(r.arm,w.session,offer(),w.sha,"  "),"no_operator")
        code = offer()
        for _ in range(700):
            w.tick()
        self.assertEqual(refusal(r.arm,w.session,code,w.sha,"Ada"),"wrong_code")
        code = offer()
        r.emergency_stop(True)
        r.emergency_stop(False)
        self.assertEqual(refusal(r.arm,w.session,code,w.sha,"Ada"),"wrong_code")
        self.assertEqual(r.state,"DISARMED")

    def test_an_earlier_connection_controls_nothing(self):
        w = self.ready()
        w.arm()
        old = w.session
        w.connect()
        r = w.receiver
        for action,args in ((r.heartbeat,(old,9)),(r.observe,(old,w.t)),(r.prepare,(old,)),(r.arm,(old,"x",w.sha,"Ada")),
                            (r.checkpoint,(old,{}))):
            self.assertEqual(refusal(action,*args),"old_session")
        self.assertEqual(refusal(r.command,old,9,[0.]*3),"not_armed")

    def test_anyone_may_press_the_emergency_stop(self):
        w = self.ready()
        w.arm()
        w.receiver.emergency_stop(True)
        self.assertEqual(refusal(w.command),"not_armed")

    def test_a_command_outside_the_limits_stops_the_arm(self):
        nan = float("nan")
        for values in ([.01,0.,0.],[0.,0.,-.01],[0.,0.],[0.,0.,nan],None,["a",0.,0.],[[0.],0.,0.]):
            w = self.ready()
            w.arm()
            before = w.receiver.issued
            self.assertEqual(refusal(w.receiver.command,w.session,1,values,[0.]*3),"limit")
            self.assertEqual(w.receiver.issued,before)
            self.assertEqual((w.receiver.state,w.receiver.reason),("DISARMED","limit"))
        w = self.ready()
        w.arm()
        self.assertEqual(refusal(w.receiver.command,w.session,1,[.4]*3,None),"limit")

    def test_commands_faster_than_the_actuators_are_refused(self):
        w = self.ready()
        w.arm()
        w.command()
        w.t += .001
        self.assertEqual(refusal(w.command),"limit")

    def test_a_repeated_command_is_not_issued_again(self):
        w = self.ready()
        w.arm()
        w.command(number=5)
        w.t += .005
        self.assertEqual(refusal(w.command,None,5),"duplicate_command")
        self.assertEqual(w.receiver.issued,1)

    def test_a_clock_that_goes_back_stops_the_arm(self):
        w = self.ready()
        w.arm()
        w.t -= 1
        self.assertEqual(refusal(w.command),"not_armed")
        self.assertEqual(w.receiver.reason,"clock")

    def test_a_full_disk_never_blocks_a_stop_and_never_allows_a_start(self):
        w = self.ready()
        w.arm()
        w.files.fail = True
        w.receiver.emergency_stop(True)
        self.assertEqual(refusal(w.command),"not_armed")
        w.receiver.emergency_stop(False)
        self.assertEqual(refusal(w.arm),"storage")
        self.assertEqual(w.receiver.state,"DISARMED")
        self.assertEqual(refusal(w.receiver.begin,digest(V2),len(V2)),"storage")
        w.files.fail = False
        w.arm()
        self.assertIsNotNone(w.command())

    def test_a_full_disk_during_activation_keeps_the_old_version(self):
        w = self.ready()
        sha = w.deliver(V2)
        w.receiver.verify(sha)
        w.files.fail = True
        self.assertEqual(refusal(w.receiver.activate,sha,"Ada"),"storage")
        self.assertEqual(w.receiver.store.active["version"],1)
        w.files.fail = False
        self.assertEqual(w.receiver.activate(sha,"Ada"),2)

    def test_rollback_across_a_restart_needs_everything_again(self):
        w = self.ready()
        w.install(V2)
        w.arm()
        w.start()               # the process died while commands were on
        self.assertEqual(w.receiver.rollback(digest(V2),"Ada","dropped the cup"),1)
        self.assertEqual(refusal(w.command),"not_armed")
        self.assertEqual(refusal(w.receiver.prepare,None),"old_session")
        w.connect()
        self.assertEqual(refusal(w.receiver.prepare,w.session),"no_heartbeat")
        offer = w.arm()
        self.assertEqual((offer["version"],offer["stopped_by"]),(1,"new_session"))
        self.assertIsNotNone(w.command())
        entry = next(e for e in w.receiver.store.journal() if e["reason"]=="rolled_back" and e["event"]!="armed")
        self.assertEqual((entry["version"],entry["left_version"],entry["why"],entry["operator"]),(1,2,"dropped the cup","Ada"))
        armed = w.receiver.store.journal()[-1]
        self.assertEqual(armed["event"],"armed")
        self.assertAlmostEqual(armed["recovery_s"],.15,places=3)
        # The version that was left never comes back, not even when it is delivered again.
        w.receiver.disarm("Ada")
        self.assertEqual(refusal(w.receiver.begin,digest(V2),len(V2)),"rejected_version")
        v3 = bundle(version=3,previous=V2)
        self.assertEqual(refusal(w.install,v3),"previous_mismatch")
        w.install(bundle(version=3,previous=V1))

    def test_a_damaged_earlier_version_is_not_rolled_back_to(self):
        w = self.ready()
        w.install(V2)
        name = f"versions/{digest(V1)}"
        w.files.data[name] = w.files.data[name][:-1]+b"!"
        self.assertEqual(refusal(w.receiver.rollback,digest(V2),"Ada","x"),"corrupt")
        self.assertEqual(w.receiver.store.active["version"],2)

    def test_the_installed_file_is_checked_again_before_arming(self):
        w = self.ready()
        name = f"versions/{w.sha}"
        w.files.data[name] = w.files.data[name][:100]+b"\0"+w.files.data[name][101:]
        self.assertEqual(refusal(w.arm),"corrupt")

    def test_expiry_and_a_changed_room_stop_the_next_arm(self):
        w = self.ready()
        w.arm()
        w.receiver.disarm()
        w.wall = lambda:NOW+31*86400
        w.receiver.wall = w.wall
        self.assertEqual(refusal(w.arm),"expired")
        w = self.ready()
        w.facts = copy.deepcopy(w.facts)
        w.facts["scene"]["revision"] = digest(b"moved table")
        w.start()
        self.assertEqual(refusal(w.arm),"scene_mismatch")

    def test_the_probe_runs_again_after_every_restart(self):
        calls = []
        w = World(probe=lambda b:calls.append(b.version))
        w.install(V1)
        w.arm()
        self.assertEqual(calls,[1])
        w.start()
        w.arm()
        self.assertEqual(calls,[1,1])

    def test_a_damaged_pointer_is_never_guessed(self):
        w = self.ready()
        for data in (b"",b"{",w.files.data["active.json"].replace(b'"version":1',b'"version":7')):
            w.files.data["active.json"] = data
            self.assertEqual(refusal(w.start),"storage")


class Checkpoints(unittest.TestCase):
    def record(self, w, **changes):
        return dict(dict(standin=True,task="Put, then lift",status="interrupted",robot="g1",scene_revision=w.facts["scene"]["revision"],next="lift",
                         steps=[dict(id="find",kind="move",verified=True),dict(id="lift",kind="hold",verified=False)]),**changes)

    def interrupted(self):
        w = World()
        w.install(V1)
        w.install(V2)
        w.arm()
        w.receiver.checkpoint(w.session,self.record(w))
        w.start()
        w.receiver.rollback(digest(V2),"Ada","fault")
        w.connect()
        for _ in range(3):
            w.tick()
        return w

    def test_a_task_goes_on_only_after_its_finished_steps_were_seen_again(self):
        w = self.interrupted()
        r = w.receiver
        self.assertEqual(refusal(r.prepare,w.session),"checkpoint_decision")
        now = r.frames[-1]
        for holds in (None,{},dict(t=now),dict(t=now,steps={}),dict(t=now,steps=dict(find=False)),dict(t=now,steps=dict(find=1)),
                      dict(t=now-5,steps=dict(find=True)),dict(steps=dict(find=True))):
            self.assertEqual(refusal(r.prepare,w.session,"resume",holds),"checkpoint_unconfirmed",holds)
        offer = r.prepare(w.session,"resume",dict(t=now,steps=dict(find=True)))
        self.assertEqual((offer["version"],offer["next"]),(1,"lift"))
        self.assertEqual(refusal(w.command),"not_armed")
        r.arm(w.session,offer["code"],offer["sha256"],"Ada")
        self.assertIsNotNone(w.command())
        self.assertEqual(r.store.checkpoint()["earned_with"]["version"],2)

    def test_starting_again_drops_the_checkpoint(self):
        w = self.interrupted()
        w.arm("new","discard")
        self.assertIsNone(w.receiver.store.checkpoint())

    def test_a_checkpoint_from_elsewhere_is_refused(self):
        w = World()
        w.install(V1)
        w.connect()
        for change in (dict(robot="so101"),dict(status="done"),dict(status="stopped"),dict(scene_revision="0"*64),dict(next="gone"),dict(steps=[]),
                       dict(steps=[dict(id="find",kind="move",verified=False),dict(id="lift",kind="hold",verified=False)])):
            self.assertEqual(refusal(w.receiver.checkpoint,w.session,self.record(w,**change)),"checkpoint_mismatch",change)
        w.receiver.checkpoint(w.session,self.record(w))
        w.facts = copy.deepcopy(w.facts)
        w.receiver.profile = copy.deepcopy(w.facts)
        w.receiver.store.save_checkpoint(self.record(w,scene_revision="0"*64))
        self.assertEqual(refusal(w.arm,"resume",{}),"checkpoint_mismatch")

    def test_a_standin_checkpoint_needs_the_rehearsal_option(self):
        w = World()
        w.install(V1)
        w.connect()
        w.receiver.allow_standins = False
        self.assertEqual(refusal(w.receiver.checkpoint,w.session,self.record(w)),"checkpoint_mismatch")


if __name__=="__main__":
    unittest.main()
