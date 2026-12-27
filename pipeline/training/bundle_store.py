"""The versions a receiver holds, on disk, so that a crash at any moment leaves exactly one version active or none.

``active.json`` is the only thing that says which version is active. It is replaced in one rename. A bundle stays one file
from the first byte received to the last read, so there is no half-unpacked version to find after a crash.
"""
from dataclasses import dataclass
import errno
import fcntl
import json
import os
from pathlib import Path
import re

from .policy_bundle import MAX_BYTES, Refused, canonical, read, sha256

KEEP = 3                # earlier versions kept for rollback
MAX_CHUNK = 1_000_000
JOURNAL_BYTES = 4_000_000
EMPTY = dict(sequence=0,active=None,history=[],highest=0,rejected=[])


class DiskFiles:
    """The few file operations the store uses. Each returns only after the data is on the disk."""
    def __init__(self, root):
        self.root = Path(root)
        for name in ("incoming","versions"):
            (self.root/name).mkdir(parents=True,exist_ok=True)

    @staticmethod
    def _flush(fd):
        # On macOS fsync leaves the data in the drive's own cache.
        if hasattr(fcntl,"F_FULLFSYNC"):
            try:
                fcntl.fcntl(fd,fcntl.F_FULLFSYNC)
                return
            except OSError:
                pass
        os.fsync(fd)

    def _flush_folder(self, path):
        fd = os.open(path,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _put(self, path, data, flags):
        fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW|flags,0o600)
        try:
            data = memoryview(data)
            while data:
                data = data[os.write(fd,data):]
            self._flush(fd)
        finally:
            os.close(fd)

    def read(self, name, limit=MAX_BYTES):
        """The file's bytes, or None. At most one byte over ``limit`` is read."""
        try:
            fd = os.open(self.root/name,os.O_RDONLY|os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(fd,"rb") as f:
            return f.read(limit+1)

    def size(self, name):
        try:
            return os.stat(self.root/name,follow_symlinks=False).st_size
        except FileNotFoundError:
            return None

    def replace(self, name, data):
        path = self.root/name
        temp = path.with_name(path.name+".new")
        self._put(temp,data,os.O_TRUNC)
        os.replace(temp,path)
        self._flush_folder(path.parent)

    def append(self, name, data):
        self._put(self.root/name,data,os.O_APPEND)

    def move(self, old, new):
        os.replace(self.root/old,self.root/new)
        self._flush_folder((self.root/new).parent)
        self._flush_folder((self.root/old).parent)

    def remove(self, name):
        try:
            os.unlink(self.root/name)
        except FileNotFoundError:
            pass

    def list(self, folder):
        return sorted(os.listdir(self.root/folder))


@dataclass
class Transfer:
    sha256: str
    size: int
    received: int


class Store:
    """Transfers, installed versions, the active version, the checkpoint and the journal."""
    def __init__(self, files):
        self.files = files
        self.transfer = None
        self.torn = False
        self._recover()

    def _guard(self, action, *args):
        try:
            return action(*args)
        except OSError as exc:
            raise Refused("storage",errno.errorcode.get(exc.errno,type(exc).__name__)) from None

    # Starting up --------------------------------------------------------------
    def _recover(self):
        """Drop what a crash left behind. Only leftovers go: nothing here can change which version is active."""
        self.state = self._state()
        for name in self.files.list(""):
            if name.endswith(".new"):
                self._guard(self.files.remove,name)
        open_transfers = []
        for name in self.files.list("incoming"):
            note = self._json(f"incoming/{name}") if re.fullmatch("[0-9a-f]{64}\\.json",name) else None
            if note is not None and type(note.get("size")) is int and not self.installed(name[:64]):
                open_transfers.append((name[:64],note["size"]))
        for digest,size in open_transfers[:1]:
            # An interrupted transfer goes on where it stopped. The digest of the whole file decides in the end.
            self.transfer = Transfer(digest,size,min(size,self.files.size(f"incoming/{digest}") or 0))
        for name in self.files.list("incoming"):
            if self.transfer is None or name not in (self.transfer.sha256,self.transfer.sha256+".json"):
                self._guard(self.files.remove,f"incoming/{name}")
        self._tidy_journal()

    def _json(self, name):
        data = self.files.read(name,1_000_000)
        try:
            value = json.loads(data) if data is not None else None
            return value if isinstance(value,dict) else None
        except ValueError:
            return None

    def _state(self):
        if self.files.read("active.json",1_000_000) is None:
            return dict(EMPTY)
        state = self._json("active.json")
        body = {k:v for k,v in (state or {}).items() if k!="check"}
        if state is None or set(body)!=set(EMPTY) or state.get("check")!=sha256(canonical(body)):
            # Not something a crash can cause. Guessing a version here could start the wrong one.
            raise Refused("storage","active.json is damaged. Install into a new store.")
        return body

    def _commit(self, **changes):
        """The one step that changes the active version."""
        following = dict(self.state,**changes,sequence=self.state["sequence"]+1)
        try:
            self._guard(self.files.replace,"active.json",canonical(dict(following,check=sha256(canonical(following)))))
        except Refused:
            # The rename may have happened before the error. What the disk says is what the next start will use.
            self.state = self._state()
            if self.state!=following:
                raise
        self.state = following

    # Transfer -----------------------------------------------------------------
    def begin(self, digest, size):
        """Open a transfer or go on with an interrupted one. Returns how many bytes are already here."""
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}",digest) or type(size) is not int or size<1:
            raise Refused("not_a_bundle","Announce a sha256 and a size.")
        if size>MAX_BYTES:
            raise Refused("too_large",f"{size} bytes.")
        if digest in self.state["rejected"]:
            raise Refused("rejected_version")
        if self.installed(digest):
            return size
        if self.transfer is not None and (self.transfer.sha256,self.transfer.size)==(digest,size):
            return self.transfer.received
        self.drop_transfer()
        self._guard(self.files.replace,f"incoming/{digest}.json",canonical(dict(size=size)))
        self.transfer = Transfer(digest,size,0)
        return 0

    def chunk(self, digest, offset, data):
        """Add one piece. A repeated piece changes nothing. Returns how many bytes are here."""
        if self.installed(digest):
            return offset+len(data)
        t = self.transfer
        if t is None or t.sha256!=digest:
            raise Refused("no_transfer")
        if type(offset) is not int or offset<0 or offset>t.received:
            raise Refused("out_of_order",f"Expected byte {t.received}.")
        if len(data)>MAX_CHUNK or offset+len(data)>t.size:
            raise Refused("too_large")
        fresh = data[t.received-offset:]
        if fresh:
            try:
                self._guard(self.files.append,f"incoming/{digest}",fresh)
            finally:
                t.received = min(t.size,self.files.size(f"incoming/{digest}") or 0)
        return t.received

    def arrived(self, digest):
        """The bundle, once every byte is here and the file is sound."""
        if self.installed(digest):
            return self.load(digest)
        t = self.transfer
        if t is None or t.sha256!=digest:
            raise Refused("no_transfer")
        if t.received<t.size:
            raise Refused("incomplete",f"{t.received} of {t.size} bytes.")
        return read(self.files.read(f"incoming/{digest}") or b"",digest)

    def install(self, digest):
        """Keep a transfer that has passed every check. It is not active yet."""
        if not self.installed(digest):
            self._guard(self.files.move,f"incoming/{digest}",f"versions/{digest}")
            self.transfer = None
            self._guard(self.files.remove,f"incoming/{digest}.json")
            self._clean(digest)

    def drop_transfer(self):
        if self.transfer is not None:
            digest,self.transfer = self.transfer.sha256,None
            self._guard(self.files.remove,f"incoming/{digest}.json")
            self._guard(self.files.remove,f"incoming/{digest}")

    # Versions -----------------------------------------------------------------
    def installed(self, digest):
        return type(digest) is str and digest in self.files.list("versions")

    def load(self, digest):
        """Read an installed version again from the disk and check the whole file."""
        if not self.installed(digest):
            raise Refused("not_installed")
        return read(self.files.read(f"versions/{digest}") or b"",digest)

    @property
    def active(self):
        """``sha256`` and ``version`` of the active version, or None."""
        return self.state["active"]

    def check_order(self, bundle):
        """Whether ``bundle`` is the next version for this receiver."""
        if bundle.sha256 in self.state["rejected"]:
            raise Refused("rejected_version")
        if bundle.version<=self.state["highest"]:
            raise Refused("stale_version",f"Version {bundle.version}; {self.state['highest']} was already active.")
        if bundle.manifest["previous"]!=self.active:
            raise Refused("previous_mismatch")

    def activate(self, bundle):
        self.check_order(bundle)
        history = [*self.state["history"],*([self.active] if self.active else [])][-KEEP:]
        self._commit(active=dict(version=bundle.version,sha256=bundle.sha256),history=history,highest=bundle.version)
        self._clean()

    def rollback(self):
        """Make the version before the active one active again and never accept the one that is left."""
        if not self.state["history"]:
            raise Refused("no_previous")
        *history,target = self.state["history"]
        self._commit(active=target,history=history,rejected=[*self.state["rejected"],self.active["sha256"]])
        self._clean()

    def _clean(self, *also):
        """Delete versions that can no longer be used. Failing to is harmless."""
        keep = {v["sha256"] for v in (*self.state["history"],self.active) if v}|set(also)
        for name in self.files.list("versions"):
            if name not in keep:
                try:
                    self.files.remove(f"versions/{name}")
                except OSError:
                    pass

    # Checkpoint ---------------------------------------------------------------
    def checkpoint(self):
        return self._json("checkpoint.json")

    def save_checkpoint(self, record):
        self._guard(self.files.replace,"checkpoint.json",canonical(record))

    def clear_checkpoint(self):
        self._guard(self.files.remove,"checkpoint.json")

    # Journal ------------------------------------------------------------------
    def _tidy_journal(self):
        """A crash can leave half a line at the end. The rest stays readable."""
        data = self.files.read("journal.jsonl",JOURNAL_BYTES) or b""
        whole = data[:data.rfind(b"\n")+1]
        if len(data)>JOURNAL_BYTES//2:
            whole = whole[whole.find(b"\n",len(whole)//2)+1:]       # keep the newer half
        if whole!=data:
            self._guard(self.files.replace,"journal.jsonl",whole)

    def log(self, entry):
        line = canonical(entry)
        try:
            self._guard(self.files.append,"journal.jsonl",b"\n"+line if self.torn else line)
            self.torn = False
        except Refused:
            self.torn = True        # part of the line may be there
            raise

    def journal(self):
        entries = []
        for line in (self.files.read("journal.jsonl",2*JOURNAL_BYTES) or b"").splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:
                pass                # a line that a crash or a full disk cut short
        return entries


class Lock:
    """One receiver per store. The system releases it when the process dies, however it dies."""
    def __init__(self, root):
        self.file = open(Path(root)/"lock","w")
        try:
            fcntl.flock(self.file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise Refused("receiver_running") from None

    def release(self):
        self.file.close()
