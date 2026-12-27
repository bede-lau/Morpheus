"""A receiver with simulated time and a disk in memory, so that every order of events can be tried quickly."""
import copy

from pipeline.training.bundle_receiver import Receiver
from pipeline.training.bundle_store import Store
from tests.bundle_fixtures import NOW, digest, profile

FRAME = .05


class MemoryFiles:
    """``DiskFiles`` in a dict. ``fail`` makes the next writes raise as a full disk does."""
    def __init__(self):
        self.data,self.fail = {},False

    def _writing(self):
        if self.fail:
            raise OSError(28,"No space left on device")

    def read(self, name, limit=None):
        return self.data.get(name)

    def size(self, name):
        return None if name not in self.data else len(self.data[name])

    def replace(self, name, data):
        self._writing()
        self.data[name] = bytes(data)

    def append(self, name, data):
        self._writing()
        self.data[name] = self.data.get(name,b"")+bytes(data)

    def move(self, old, new):
        self._writing()
        self.data[new] = self.data.pop(old)

    def remove(self, name):
        self.data.pop(name,None)

    def list(self, folder):
        start = folder+"/" if folder else ""
        return sorted({n[len(start):].split("/")[0] for n in self.data if n.startswith(start)})


class World:
    """The operator station, the sensors and the clock around one receiver."""
    def __init__(self, robot="g1", *, allow_standins=True, probe=None, facts=None):
        self.t,self.tokens,self.beat,self.number = 10.,0,0,0
        self.facts,self.allow_standins,self.files = facts or profile(robot),allow_standins,MemoryFiles()
        self.probe = probe or no_probe
        self.start()

    def time(self):
        return self.t

    def wall(self):
        return NOW+self.t

    def token(self):
        self.tokens += 1
        return f"code-{self.tokens}"

    def start(self):
        """Start the receiver process. Everything but the disk is new."""
        self.session = None
        self.receiver = Receiver(Store(self.files),self.facts,probe=self.probe,clock=self.time,wall=self.wall,
                                 allow_standins=self.allow_standins,token=self.token)

    def connect(self):
        self.session,self.beat = self.receiver.connect(),0
        self.receiver.emergency_stop(False)

    def tick(self, seconds=FRAME, *, beat=True, frame=True, late=0.):
        self.t += seconds
        if beat:
            self.beat += 1
            self.receiver.heartbeat(self.session,self.beat)
        if frame:
            self.receiver.observe(self.session,self.t-late)

    def deliver(self, data, piece=4096):
        sha = digest(data)
        at = self.receiver.begin(sha,len(data))
        while at<len(data):
            at = self.receiver.chunk(sha,at,data[at:at+piece])
        return sha

    def install(self, data):
        sha = self.deliver(data)
        self.receiver.verify(sha)
        self.receiver.activate(sha,"Ada")
        return sha

    def arm(self, task="new", holds=None):
        if self.session is None:
            self.connect()
        for _ in range(3):
            self.tick()
        offer = self.receiver.prepare(self.session,task,holds)
        self.receiver.arm(self.session,offer["code"],offer["sha256"],"Ada")
        return offer

    def command(self, values=None, number=None):
        """One command that keeps every joint where it is."""
        self.number += 1
        hold = [0.]*len(self.facts["robot"]["joints"])
        return self.receiver.command(self.session,self.number if number is None else number,hold if values is None else values,hold)

    def copy(self):
        r = self.receiver
        return copy.deepcopy(self,{id(v):v for v in (self.facts,r.profile,r.control,r.joints)})     # these never change


def no_probe(bundle):
    pass
