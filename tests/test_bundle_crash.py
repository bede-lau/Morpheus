"""A real process is killed at every step that writes to the disk, and power is cut at every step in a model of the disk."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from pipeline.training import bundle_store as S, policy_bundle as B
from pipeline.training.bundle_receiver import Receiver
from tests.bundle_fixtures import NOW, bundle, digest, profile

ROOT = Path(__file__).resolve().parents[1]
V1 = bundle(version=1)
V2 = bundle(version=2,previous=V1)
V3 = bundle(version=3,previous=V1)
ONE,TWO,THREE = map(digest,(V1,V2,V3))
CHECKPOINT = dict(standin=True,task="Lift",status="ready",robot="g1",scene_revision=profile()["scene"]["revision"],next="lift",
                  steps=[dict(id="lift",kind="hold",verified=False)])


class Station:
    """The same operator script for every run. Running it again after a crash must be safe."""
    def __init__(self, root):
        self.t = 0.
        self.receiver = Receiver(S.Store(S.DiskFiles(root)),profile(),probe=lambda bundle:None,clock=lambda:self.t,
                                 wall=lambda:NOW+self.t,allow_standins=True)
        self.issued_while_off = 0

    def install(self, data):
        r,sha = self.receiver,digest(data)
        at = r.begin(sha,len(data))
        while at<len(data):
            at = r.chunk(sha,at,data[at:at+1500])
        r.verify(sha)
        r.activate(sha,"Ada")

    def move(self):
        r = self.receiver
        session = r.connect()
        r.emergency_stop(False)
        for i in range(3):
            self.t += .05
            r.heartbeat(session,i)
            r.observe(session,self.t)
        offer = r.prepare(session,"new","discard")
        r.arm(session,offer["code"],offer["sha256"],"Ada")
        r.command(session,1,[0.]*3,[0.]*3)
        r.checkpoint(session,CHECKPOINT)
        r.disarm()

    def run(self, done=lambda name:None):
        """Install 1 and 2, move, leave 2, install 3. ``done`` hears of each change once it has returned."""
        state = self.receiver.store.state
        if state["highest"]<1:
            self.install(V1)
            done(ONE)
        if self.receiver.store.state["highest"]<2:
            self.install(V2)
            done(TWO)
        if self.receiver.store.state["highest"]<3:
            self.move()
            self.receiver.rollback(TWO,"Ada","test")
            done(ONE)
            self.install(V3)
            done(THREE)
        self.move()


class Kill:
    """Counts the calls that change the disk and kills this process, without warning, at one of them."""
    NAMES = ("open","write","replace","unlink","mkdir")

    def __init__(self, at=None, when="before"):
        self.at,self.when,self.count,self.seen = at,when,0,[]

    def __enter__(self):
        self.plain = {n:getattr(os,n) for n in self.NAMES}
        for name in self.NAMES:
            setattr(os,name,self._wrap(name,self.plain[name]))
        self.fcntl = fcntl.fcntl
        fcntl.fcntl = self._wrap("flush",lambda *args:0)       # the disk cache outlives a process. Power loss is tested below
        self.fsync = os.fsync
        os.fsync = self._wrap("flush",lambda fd:None)
        return self

    def __exit__(self, *_):
        for name,action in self.plain.items():
            setattr(os,name,action)
        fcntl.fcntl,os.fsync = self.fcntl,self.fsync

    def _wrap(self, name, action):
        def call(*args, **kwargs):
            if name=="open" and not args[1]&os.O_CREAT:
                return action(*args,**kwargs)
            self.count += 1
            self.seen.append(name)
            if self.count!=self.at:
                return action(*args,**kwargs)
            if self.when=="half" and name=="write":
                action(args[0],bytes(args[1])[:len(args[1])//2])
            try:
                if self.when=="after":
                    action(*args,**kwargs)
            finally:
                os.kill(os.getpid(),signal.SIGKILL)
        return call


def alive(root, action):
    """Run ``action`` in a forked process. Returns how it ended and which versions it had reported as active."""
    read,write = os.pipe()
    child = os.fork()
    if not child:
        try:
            os.close(read)
            action(lambda name:_tell(write,name))
            os._exit(0)
        except BaseException as exc:
            print(repr(exc),file=sys.stderr)
            os._exit(1)
    os.close(write)
    with os.fdopen(read) as f:
        told = f.read().split()
    _,status = os.waitpid(child,0)
    return status,told


_plain_write = os.write


def _tell(fd, name):
    _plain_write(fd,name.encode()+b"\n")


ORDER = [None,ONE,TWO,ONE,THREE]


class Checks(unittest.TestCase):
    def sound(self, root, told, where):
        """What must hold on the disk after a crash, then finish the script on top of it."""
        store = S.Store(S.DiskFiles(root))
        active = store.active and store.active["sha256"]
        done = 0 if not told else len(told)
        # Whatever was reported as done is still done. At most the next change has also happened.
        self.assertIn(active,ORDER[done:done+2],where)
        if active is not None:
            self.assertEqual(store.load(active).version,store.active["version"],where)
        for item in store.state["history"]:
            store.load(item["sha256"])
        self.assertFalse([n for n in os.listdir(root) if n.endswith(".new")],where)
        store.journal()
        station = Station(root)
        self.assertIn(station.receiver.state,("EMPTY","DISARMED"),where)
        with self.assertRaises(B.Refused):
            station.receiver.command(None,1,[0.]*3,[0.]*3)
        self.assertEqual(station.receiver.issued,0)
        station.run()
        self.assertEqual(station.receiver.store.active["version"],3,where)
        self.assertEqual(sorted(os.listdir(Path(root)/"versions")),sorted((ONE,THREE)),where)
        self.assertEqual(os.listdir(Path(root)/"incoming"),[],where)


class KilledProcess(Checks):
    def test_a_kill_at_every_write_leaves_one_whole_version(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with Kill() as steps:
                Station(folder/"dry").run()
            total,ended = steps.count,0
            self.assertGreater(total,80)
            for at in range(1,total+1):
                for when in ("before","half","after"):
                    if when=="half" and steps.seen[at-1]!="write":
                        continue
                    root = folder/f"{at}-{when}"
                    def action(tell):
                        with Kill(at,when):
                            Station(root).run(tell)
                    status,told = alive(root,action)
                    self.assertTrue(os.WIFSIGNALED(status) and os.WTERMSIG(status)==signal.SIGKILL,(at,when,status))
                    ended += 1
                    with Kill():        # the counters only, so that flushing does not take minutes
                        self.sound(root,told,f"{when} step {at}: {steps.seen[at-1]}")
                    shutil.rmtree(root)
            type(self).summary = dict(write_steps=total,kills=ended)
            print(json.dumps(type(self).summary))


class PowerFiles(S.DiskFiles):
    """Records what was written and what was flushed, so that a power cut can lose the rest."""
    def __init__(self, root):
        self.log = []
        super().__init__(root)

    def _put(self, path, data, flags):
        name = str(path.relative_to(self.root))
        old = b"" if flags&os.O_TRUNC or not path.exists() else path.read_bytes()
        self.log.append(("data",name,old+bytes(data)))
        fd = os.open(path,os.O_WRONLY|os.O_CREAT|flags,0o600)
        try:
            os.write(fd,data)
            self.current = name
            self._flush(fd)
        finally:
            os.close(fd)

    def _flush(self, fd):
        self.log.append(("flush",self.current))

    def _flush_folder(self, path):
        self.log.append(("folder",str(Path(path).relative_to(self.root))))

    def replace(self, name, data):
        path = self.root/name
        self._put(path.with_name(path.name+".new"),data,os.O_TRUNC)
        self.move(name+".new",name)

    def move(self, old, new):
        os.replace(self.root/old,self.root/new)
        self.log.append(("move",old,new))
        self._flush_folder((self.root/new).parent)

    def remove(self, name):
        super().remove(name)
        self.log.append(("remove",name))


def after_power_cut(log, lose):
    """Files on the disk after ``log``. What was not flushed is lost: file contents always, names if ``lose`` says so."""
    safe,names,waiting = {},{},[]      # contents by number, name -> number
    number = 0
    live = {}
    def settle(op, table):
        if op[0]=="link":
            table[op[1]] = op[2]
        elif op[0]=="move" and op[1] in table:
            table[op[2]] = table.pop(op[1])
        elif op[0]=="remove":
            table.pop(op[1],None)
    size = {}
    for op in log:
        if op[0]=="data":
            if op[1] not in live or op[1].endswith(".new"):
                number += 1
                live[op[1]] = number
                safe[number] = b""
                waiting.append(("link",op[1],number))
            size[live[op[1]]] = op[2]
        elif op[0]=="flush":
            safe[live[op[1]]] = size[live[op[1]]]
            # Flushing a new file also keeps its name on the file systems in use here.
            for item in [w for w in waiting if w[0]=="link" and w[1]==op[1]]:
                waiting.remove(item)
                settle(item,names)
        elif op[0]=="folder":
            inside = lambda w: any(str(Path(n).parent)==op[1] for n in w[1:] if isinstance(n,str))
            for item in [w for w in waiting if inside(w)]:
                waiting.remove(item)
                settle(item,names)
        else:
            settle(op,live)
            waiting.append(op)
    if not lose:
        for item in waiting:
            settle(item,names)
    return {name:safe[n] for name,n in names.items()}


class PowerCut(Checks):
    def test_a_power_cut_after_every_step_leaves_one_whole_version(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = PowerFiles(folder/"dry")
            told = []
            station = Station.__new__(Station)
            station.t = 0.
            station.receiver = Receiver(S.Store(files),profile(),probe=lambda b:None,clock=lambda:station.t,
                                        wall=lambda:NOW+station.t,allow_standins=True)
            station.run(lambda name:told.append((len(files.log),name)))
            cuts = 0
            with Kill():
                for at in range(len(files.log)+1):
                    for lose in (False,True):
                        root = folder/f"{at}-{lose}"
                        for name,data in after_power_cut(files.log[:at],lose).items():
                            (root/name).parent.mkdir(parents=True,exist_ok=True)
                            (root/name).write_bytes(data)
                        root.mkdir(exist_ok=True)
                        self.sound(root,[n for step,n in told if step<=at],f"cut after {at} of {len(files.log)}, lose={lose}")
                        shutil.rmtree(root)
                        cuts += 1
            type(self).summary = dict(power_cuts=cuts)
            print(json.dumps(type(self).summary))


class RealTime(unittest.TestCase):
    """The receiver as its own process, with real time."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        facts = profile()
        facts["control"].update(heartbeat_timeout_s=.5,max_observation_age_s=.5,max_arrival_age_s=.4)
        self.facts = facts
        (self.root/"receiver.json").write_text(json.dumps(facts))
        now = int(time.time())
        self.data = bundle(facts=facts,change=lambda m:m.update(created=now-60,expires=now+3600))

    def start(self, *options):
        p = subprocess.Popen([sys.executable,"-m","pipeline.training.bundle_receiver",str(self.root),"--allow-standins","--no-probe",
                              *options],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.addCleanup(lambda:(p.kill(),p.wait(),p.stdin.close(),p.stdout.close()))
        return p,json.loads(p.stdout.readline())

    def ask(self, p, do, **args):
        p.stdin.write(json.dumps(dict(do=do,args=args))+"\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())

    def armed(self):
        import base64
        p,_ = self.start()
        sha = digest(self.data)
        for do,args in (("begin",dict(digest=sha,size=len(self.data))),
                        ("chunk",dict(digest=sha,offset=0,data=base64.b64encode(self.data).decode())),
                        ("verify",dict(digest=sha)),("activate",dict(digest=sha,operator="Ada"))):
            reply = self.ask(p,do,**args)
            self.assertTrue(reply["ok"],reply)
        session = self.ask(p,"connect")["result"]
        self.ask(p,"emergency_stop",pressed=False)
        for i in range(3):
            time.sleep(.02)
            self.ask(p,"heartbeat",session=session,number=i)
            self.assertTrue(self.ask(p,"observe",session=session,t=time.monotonic())["ok"])
        code = self.ask(p,"prepare",session=session)["result"]["code"]
        self.message = dict(session=session,code=code,digest=sha,operator="Ada")
        self.assertTrue(self.ask(p,"arm",**self.message)["ok"])
        return p,session

    def move(self, p, session, number=1):
        return self.ask(p,"command",session=session,number=number,values=[0.]*3,current=[0.]*3)

    def test_silence_stops_it_in_real_time(self):
        p,session = self.armed()
        self.assertTrue(self.move(p,session)["ok"])
        time.sleep(.7)
        self.assertEqual(self.move(p,session,2)["code"],"not_armed")
        stops = [e for e in self.ask(p,"journal")["result"] if e["event"]=="stopped"]
        self.assertIn(stops[-1]["reason"],("heartbeat_lost","sensor_stale"))

    def test_a_killed_receiver_comes_back_with_commands_off(self):
        p,session = self.armed()
        p.send_signal(signal.SIGKILL)
        p.wait()
        q,hello = self.start()
        self.assertEqual((hello["result"]["state"],hello["result"]["reason"]),("DISARMED","started"))
        self.assertEqual(hello["result"]["active"]["version"],1)
        self.assertEqual(self.move(q,session)["code"],"not_armed")
        self.assertEqual(self.ask(q,"arm",**self.message)["code"],"old_session")

    def test_a_second_receiver_is_refused(self):
        self.start()
        self.assertEqual(self.start()[1]["code"],"receiver_running")

    def test_a_closed_connection_ends_the_process_and_is_logged(self):
        p,_ = self.armed()
        p.stdin.close()
        self.assertEqual(p.wait(10),0)
        self.assertEqual(S.Store(S.DiskFiles(self.root)).journal()[-1]["reason"],"link_lost")
        p.stdin = open(os.devnull)

    def test_nonsense_never_ends_the_process(self):
        p,_ = self.start()
        for line in ("","x","[]","{}",'{"do":"__init__"}','{"do":"arm","args":{"x":1}}','{"do":"chunk","args":{"digest":"a","offset":0,"data":"?"}}',
                     '{"do":"begin","args":{"digest":"../../x","size":5}}','{"do":"begin","args":{"digest":null,"size":-1}}'):
            p.stdin.write(line+"\n")
            p.stdin.flush()
            self.assertFalse(json.loads(p.stdout.readline())["ok"],line)
        self.assertEqual(self.ask(p,"status")["result"]["state"],"EMPTY")


if __name__=="__main__":
    unittest.main()
