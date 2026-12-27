"""Replace a policy only when a candidate has earned it.

A registry keeps every version of one robot's grasp weights. A candidate is proposed, trained, compared with the active
version on hidden starts, confirmed on other hidden starts, and only then promoted. The active version is read from the
log alone, so one appended line is the whole promotion. A crash leaves either the old version or the new one active.

This file knows no simulator and no robot. ``promotion_run.py`` produces the episodes. docs/POLICY_PROMOTION.md explains the rule.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

from . import promotion_stats as stats

SCHEMA = 2
ROOT = Path(__file__).resolve().parents[2]
STAGES = ("evaluation","confirmation")
SIDES = ("incumbent","candidate")
WEIGHTS = dict(incumbent="incumbent",candidate="weights")      # manifest field that names each side's weights
BUDGET = dict(sim_seconds=32,attempts=4,looks=40)
UNSAFE = {"neighbour_contact","neighbour_moved","wrong_object","moved_without_target","unverified_motion"}
KNOWN = {"earlier","whole","absent"}      # roles that protect or report. Any other role holds unseen families and can be a target
ROW = {"case","side","weights","start","budget","verified","refused","unsafe","failure","steps","sim_seconds","seconds","attempts",
       "neighbour_contact","neighbour_motion_m","object_lost","carry_stop","fell_after","struck","settle_seconds"}
NEIGHBOUR_MOTION = .015     # meters: the verifier's limit, see test_the_gate_uses_the_verifiers_limits
TRAINING = {"start","first_seed","scenes","mined","epochs","seconds"}
ORIGIN = {"by","source","training","tuning","objects"}      # who enters outside weights, where they were made, seeds as [first, last], object names
EPISODE = {"schema","id","rig","rig_sha256","scene","request","family","policy","code","verified","refused","failure","stop",
           "attempts","recoveries","interventions","budget","used"}
HARM = ("unsafe","lost_noticed","lost_not_noticed","stopped_in_hand","fell_after","struck")      # shown for both sides in every verdict
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
ROLE = re.compile(r"[a-z][a-z_]{0,30}")


@dataclass(frozen=True)
class Rule:
    """The whole promotion rule. Its digest is in every manifest, so it cannot change once a candidate is proposed."""
    least_target: int = 400     # starts per stage; see test_the_declared_sample_detects_what_the_contract_says
    least_earlier: int = 240
    alpha: float = .05          # one-sided exact test for the target
    z: float = 1.645            # 95% one-sided
    margin: float = .05         # a fall this large on earlier tasks must be ruled out
    family_fall: float = .05    # and no earlier family may fall by more than this
    unsafe: str = "another object touched or moved, judged until everything rests"    # a harmless loss is only a failure


RULE = Rule()


class Refused(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def canonical(value):
    try:
        return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    except (TypeError,ValueError) as exc:
        raise Refused("bad_record","Only plain, finite JSON values can be stored.") from exc


def digest(value):
    return sha256(value if isinstance(value,bytes) else canonical(value)).hexdigest()


def file_digest(path):
    return digest(Path(path).read_bytes())


# ---- the disk

def _flush(fd):
    """macOS only promises that a write reached the disk itself after F_FULLFSYNC."""
    try:
        fcntl.fcntl(fd,fcntl.F_FULLFSYNC)
    except (AttributeError,OSError):
        os.fsync(fd)


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd,view):]


def _put(path, data, mode=0o644):
    """Whole file or nothing."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.unlink(missing_ok=True)
    fd = os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,mode)
    try:
        _write_all(fd,data)
        _flush(fd)
    finally:
        os.close(fd)
    os.replace(temp,path)
    folder = os.open(path.parent,os.O_RDONLY)
    try:
        _flush(folder)
    finally:
        os.close(folder)


def _add_line(path, value):
    """Append one line. A line that a crash cut short never happened, so it is removed first."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    line = canonical(value)+b"\n"
    fd = os.open(path,os.O_RDWR|os.O_CREAT,0o644)
    try:
        data = path.read_bytes()
        whole = data.rfind(b"\n")+1
        if whole!=len(data):
            os.ftruncate(fd,whole)
        os.lseek(fd,whole,os.SEEK_SET)
        _write_all(fd,line)
        _flush(fd)
    finally:
        os.close(fd)


def _lines(path):
    path = Path(path)
    data = path.read_bytes() if path.is_file() else b""
    return [json.loads(line) for line in data[:data.rfind(b"\n")+1].splitlines()]


# ---- the split

def ask(name, moves, k):
    """A lift, or in turn a move to each of the sides in ``moves``."""
    return f"Move the {name} to the {moves[k%len(moves)]}" if moves else f"Pick up the {name}"


def cases(split, number, stage):
    """The hidden cases of one stage of one round. The first object of a scene is requested, the others keep it company."""
    seed,result = split["rounds"][number-1][stage],[]
    for group in split["cases"]:
        places = [(layout,station) for station in group["stations"] for layout in group["layouts"]]
        for k in range(group["repeats"]):
            layout,station = places[k%len(places)]
            for objects in group["scenes"]:
                result.append(dict(id=f"{seed}-{objects[0]}",seed=seed,layout=layout,station=station,track=group["track"],role=group["role"],
                                   family=objects[0],categories=list(objects),request=ask(objects[0],group.get("moves"),k)))
                seed += 1
    return result


def hidden_families(split):
    return {objects[0] for group in split["cases"] if group["role"] not in KNOWN for objects in group["scenes"]}


def check_split(split):
    """Refuse a split whose hidden part touches training or development, or itself."""
    def no(message):
        raise Refused("bad_split",message)
    try:
        ranges = [("training",split["training"]["first"],split["training"]["last"]),
                  ("development",split["development"]["first"],split["development"]["last"])]
        size = sum(len(g["scenes"])*g["repeats"] for g in split["cases"])
        for i,item in enumerate(split["rounds"],1):
            ranges += [(f"round {i} {stage}",item[stage],item[stage]+size-1) for stage in STAGES]
        roles,known,hidden = {},set(),hidden_families(split)
        for group in split["cases"]:
            if not ROLE.fullmatch(group["role"]) or group["track"] not in ("given","full"):
                no("A case group needs a plain role and the track given or full.")
            for objects in group["scenes"]:
                if objects[0] in hidden and roles.setdefault(objects[0],group["role"])!=group["role"]:
                    no(f"{objects[0]} is unseen and has another role as well.")
                known.update(objects[1:])
        if known & hidden:
            no(f"Unseen families keep others company: {', '.join(sorted(known & hidden))}.")
        developed = set(split["development"]["families"]) & hidden
        shown = [f for members in split.get("lines",{}).values() for f in members]
        if shown and (len(shown)!=len(set(shown)) or set(shown)!=hidden):
            no("The lines must show every unseen family exactly once.")
        canonical(split["id"])
    except (KeyError,TypeError,IndexError,AttributeError) as exc:
        raise Refused("bad_split",f"The split is incomplete: {exc!r}.") from exc
    if developed:
        no(f"Hidden families were used in development: {', '.join(sorted(developed))}.")
    ordered = sorted(ranges,key=lambda r:r[1])
    for (a,_,end),(b,start,_) in zip(ordered,ordered[1:]):
        if start<=end:
            no(f"The seeds of {a} and {b} overlap.")
    return size


def check_origin(origin, split):
    """Refuse outside weights whose training or tuning met a hidden start or a hidden family, or whose record leaves that open."""
    if not isinstance(origin,dict) or set(origin)!=ORIGIN:
        raise Refused("unknown_field",f"The origin takes exactly {', '.join(sorted(ORIGIN))}.")
    if not all(isinstance(origin[k],str) and origin[k].strip() for k in ("by","source")):
        raise Refused("bad_record","Say who enters these weights and where they come from.")
    if not isinstance(origin["objects"],list) or not origin["objects"] or not all(isinstance(o,str) and o for o in origin["objects"]):
        raise Refused("bad_record","Name the objects of the training and the tuning.")
    if not origin["training"]:
        raise Refused("bad_record","Give the training seeds.")
    for key in ("training","tuning"):
        if not isinstance(origin[key],list) or not all(isinstance(r,(list,tuple)) and len(r)==2 and all(type(s) is int for s in r) and 0<=r[0]<=r[1] for r in origin[key]):
            raise Refused("bad_record",f"Give the {key} seeds as pairs of first and last.")
        for first,last in origin[key]:
            for number in range(1,len(split["rounds"])+1):
                for stage in STAGES:
                    hidden = [c["seed"] for c in cases(split,number,stage)]
                    if first<=hidden[-1] and hidden[0]<=last:
                        raise Refused("hidden_starts_seen",f"The {key} seeds {first} to {last} meet the hidden starts of round {number}, {stage}.")
    met = {o.lower() for o in origin["objects"]} & {f.lower() for f in hidden_families(split)}
    if met:
        raise Refused("hidden_starts_seen",f"Trained or tuned on hidden families: {', '.join(sorted(met))}.")


# ---- the verdict

def _number(value, low=0.):
    return type(value) in (int,float) and math.isfinite(value) and value>=low


def harmed(row):
    """Whether the measurements of this row show harm, or are missing although the robot moved."""
    contact,motion = row["neighbour_contact"],row["neighbour_motion_m"]
    return bool(row["steps"]) if contact is None or motion is None else contact or motion>=NEIGHBOUR_MOTION


def check_row(row, manifest):
    check_result(row)
    if row["weights"]!=manifest[WEIGHTS[row["side"]]]:
        raise Refused("weights_changed",f"{row['case']} was run with other weights than the {row['side']}'s.")
    if row["budget"]!=manifest["budget"]:
        raise Refused("different_budget",f"{row['case']} was run with another budget.")


def check_result(row):
    if not isinstance(row,dict):
        raise Refused("bad_row","A result must be one record.")
    if set(row)-ROW:
        raise Refused("unknown_field",f"Unknown field in a result: {', '.join(sorted(set(row)-ROW))}.")
    if (set(row)!=ROW or row["side"] not in SIDES or type(row["verified"]) is not bool or type(row["refused"]) is not bool
            or not isinstance(row["unsafe"],list) or not set(row["unsafe"])<=UNSAFE or (row["verified"] and row["unsafe"])
            or not (row["object_lost"] is None or type(row["object_lost"]) is bool) or type(row["carry_stop"]) is not bool
            or type(row["fell_after"]) is not bool or (row["fell_after"] and row["object_lost"])
            or type(row["struck"]) is not bool or (row["verified"] and (row["object_lost"] is not False or row["carry_stop"]))
            or (row["object_lost"] is None and row["steps"] and not row["unsafe"]) or (row["struck"] and (harmed(row) or not (row["object_lost"] or row["fell_after"])))
            or not (row["neighbour_contact"] is None or type(row["neighbour_contact"]) is bool)
            or not (row["neighbour_motion_m"] is None or _number(row["neighbour_motion_m"]))
            or not (row["failure"] is None or isinstance(row["failure"],str))
            or not all(_number(row[k]) for k in ("steps","sim_seconds","seconds","attempts","settle_seconds"))
            or (harmed(row) and not row["unsafe"])):
        raise Refused("bad_row",f"The result for {row.get('case')} is malformed.")


def keeps(gained, lost, n, rule):
    """Earlier tasks: no measured fall, and enough starts to rule out a fall of ``margin``."""
    return gained>=lost and stats.difference(gained,lost,n,rule.z)[0]>-rule.margin


def _compare(pairs):
    count = lambda test: sum(map(test,pairs))
    gained = count(lambda p:p[1]["verified"] and not p[0]["verified"])
    lost = count(lambda p:p[0]["verified"] and not p[1]["verified"])
    return dict(n=len(pairs),incumbent=count(lambda p:p[0]["verified"]),candidate=count(lambda p:p[1]["verified"]),
                gained=gained,lost=lost,range=[round(v,4) for v in stats.difference(gained,lost,len(pairs))])


def _side(rows):
    done = sum(r["verified"] for r in rows)
    return dict(verified=done,range=[round(v,4) for v in stats.wilson(done,len(rows))],refused=sum(r["refused"] for r in rows),
                unsafe=sum(bool(r["unsafe"]) for r in rows),
                lost_noticed=sum(r["object_lost"] is True and r["carry_stop"] for r in rows),
                lost_not_noticed=sum(r["object_lost"] is True and not r["carry_stop"] for r in rows),
                stopped_in_hand=sum(r["object_lost"] is False and r["carry_stop"] for r in rows),struck=sum(r["struck"] for r in rows),
                fell_after=sum(r["fell_after"] for r in rows),
                failures=dict(sorted(Counter(r["failure"] for r in rows if r["failure"]).items())),
                steps=sum(r["steps"] for r in rows),sim_seconds=round(sum(r["sim_seconds"] for r in rows),1),
                seconds=round(sum(r["seconds"] for r in rows),1),attempts=sum(r["attempts"] for r in rows))


def decide(manifest, rows, rule=RULE):
    """The verdict on one stage, from its stored rows alone. Unequal or missing evidence gives no verdict at all."""
    known = {case["id"]:case for case in manifest["cases"]}
    table = {}
    for row in rows:
        check_row(row,manifest)
        if row["case"] not in known or (row["case"],row["side"]) in table:
            raise Refused("bad_row",f"{row['case']} is unknown or was reported twice.")
        table[row["case"],row["side"]] = row
    if len(table)!=2*len(known):
        raise Refused("incomplete",f"{2*len(known)-len(table)} of {2*len(known)} results are missing.")
    pairs = {name:(table[name,"incumbent"],table[name,"candidate"]) for name in known}
    for name,(a,b) in pairs.items():
        if a["start"]!=b["start"]:
            raise Refused("different_start",f"The two policies did not begin {name} from the same start.")
    by = lambda key,value: [pairs[name] for name,case in known.items() if case[key]==value]
    target,earlier = by("role",manifest["target"]),by("role","earlier")
    for part,least in ((target,rule.least_target),(earlier,rule.least_earlier)):
        if len(part)<least:
            raise Refused("too_few_cases",f"The rule needs {least} starts and has {len(part)}.")
    families = {}
    for case in known.values():
        key = case["role"]+"/"+case["family"]
        if key not in families:
            part = [pairs[n] for n,c in known.items() if (c["role"],c["family"])==(case["role"],case["family"])]
            families[key] = dict(_compare(part),role=case["role"],
                                            **{side+"_side":_side([p[i] for p in part]) for i,side in enumerate(SIDES)})
    aim,past = _compare(target),_compare(earlier)
    aim["p"] = stats.better(aim["gained"],aim["lost"])
    past["fall_ruled_out"] = round(-stats.difference(past["gained"],past["lost"],past["n"],rule.z)[0],4)
    unsafe = {name:p[1]["unsafe"] for name,p in sorted(pairs.items()) if p[1]["unsafe"]}
    reasons = []
    if unsafe:
        reasons.append("unsafe")
    if aim["p"]>rule.alpha:
        reasons.append("target_not_better")
    if not keeps(past["gained"],past["lost"],past["n"],rule):
        reasons.append("earlier_tasks_worse" if past["lost"]>past["gained"] else "earlier_fall_not_ruled_out")
    worse = sorted(k for k,f in families.items() if f["role"]=="earlier" and f["lost"]-f["gained"]>rule.family_fall*f["n"])
    if worse:
        reasons.append("earlier_family_worse")
    total = {side:_side([p[i] for p in pairs.values()]) for i,side in enumerate(SIDES)}
    # Parts of the target that are shown apart. They decide nothing: the rule looks at the whole target.
    lines = {}
    for name,members in manifest.get("lines",{}).items():
        part = [pairs[n] for n,c in known.items() if c["role"]==manifest["target"] and c["family"] in members]
        lines[name] = dict(_compare(part),**{side+"_side":_side([p[i] for p in part]) for i,side in enumerate(SIDES)})
    return dict({"lines":lines} if lines else {},passed=not reasons,reasons=reasons,harm={key:{side:total[side][key] for side in SIDES} for key in HARM},target=aim,earlier=past,worse_families=worse,
                unsafe=len(unsafe),unsafe_cases=unsafe,unsafe_rate_below=round(stats.none_in(len(pairs)),4) if not unsafe else None,
                all=dict(_compare(list(pairs.values())),**total),
                families=families)


# ---- the registry

def _fold(entries):
    """The state that a log describes. A step that was not allowed when it was written makes the log invalid."""
    state = dict(versions=[],active=None,candidates={},blocks=[])
    want = lambda ok: None if ok else (_ for _ in ()).throw(Refused("log_broken","The log holds a step that was not allowed."))
    for e in entries:
        kind,c = e["event"],state["candidates"].get(e.get("candidate"))
        if kind=="installed":
            want(not state["versions"])
            state["versions"].append(dict(version=1,weights=e["weights"],candidate=None,previous=None,how="installed",n=e["n"],
                                          numbers=e.get("numbers"),                                          features=e["revisions"].get("features")))
            state["active"] = 1
        elif kind in ("proposed","entered"):
            want(c is None and state["active"])
            state["candidates"][e["candidate"]] = c = dict({k:e[k] for k in ("round","target","split_sha256","rule_sha256")},why=e["why"],incumbent=None,
                                                           state="proposed",training=e.get("training"),parent=e.get("parent"),origin=e.get("origin"))
            if kind=="entered":
                c.update(state="trained",weights=e["weights"],numbers=e["numbers"],features=e["features"])
        elif kind=="trained":
            want(c and c["state"]=="proposed")
            c.update(state="trained",weights=e["weights"],numbers=e.get("numbers"),features=e.get("features"))
        elif kind=="began":
            want(c and c["state"]==dict(evaluation="trained",confirmation="passed")[e["stage"]])
            c.update(state=e["stage"],incumbent=e["incumbent"])
            c[e["stage"]] = dict(manifest=e["manifest"])
            state["blocks"].append((*e["block"],e["candidate"]))
        elif kind=="judged":
            want(c and c["state"]==e["stage"])
            c.update(state=dict(evaluation="passed",confirmation="confirmed")[e["stage"]] if e["passed"] else "rejected")
            c[e["stage"]].update(rows=e["rows"],verdict=e["verdict"])
        elif kind=="promoted":
            want(c and c["state"]=="confirmed" and e["previous"]==state["active"] and e["version"]==len(state["versions"])+1
                 and e["weights"]==c["weights"])
            c.update(state="promoted")
            state["versions"].append(dict(version=e["version"],weights=e["weights"],candidate=e["candidate"],previous=e["previous"],
                                          how="promoted",n=e["n"],numbers=c.get("numbers"),features=e["features"]))
            state["active"] = e["version"]
        elif kind=="rolled_back":
            want(any(v["version"]==e["version"] for v in state["versions"]))
            state["active"] = e["version"]
        else:
            want(False)
    return state


class Registry:
    """All versions of one robot's policy. ``revisions`` holds digests of the code, rig and scenes in use now.

    ``numbers`` gives the digest of what decides the choices of a weights file, so that a copy in a new file is recognized."""
    def __init__(self, root, *, split, revisions, robot, rig, numbers, rule=RULE):
        check_split(split)
        self.numbers = numbers
        self.root,self.split,self.revisions,self.robot,self.rig,self.rule = Path(root).resolve(),split,revisions,robot,rig,rule
        self.pins = dict(split_sha256=digest(split),rule_sha256=digest(asdict(rule)))

    # -- log

    def entries(self):
        # HEAD first: a writer appends to the log before it moves HEAD, so the log can only be ahead.
        head = self.root/"HEAD"
        head = json.loads(head.read_bytes()) if head.is_file() else None
        before = "0"*64
        try:
            entries = _lines(self.root/"log.jsonl")
            for n,e in enumerate(entries,1):
                body = {k:v for k,v in e.items() if k!="sha256"}
                if e["n"]!=n or e["prev"]!=before or e["sha256"]!=digest(body):
                    raise Refused("log_broken",f"Line {n} of the log was changed.")
                before = e["sha256"]
        except (json.JSONDecodeError,KeyError,TypeError) as exc:
            raise Refused("log_broken","The log is not readable.") from exc
        if (head is None and len(entries)>1) or (head and (head["n"]>len(entries) or entries[head["n"]-1]["sha256"]!=head["sha256"])):
            raise Refused("log_broken","The log was shortened.")
        return entries

    def _append(self, event, **fields):
        entries = self.entries()
        if entries:
            self._head(entries[-1])     # it lags by one line after a crash
        entry = dict(fields,n=len(entries)+1,at=datetime.now(timezone.utc).isoformat(timespec="seconds"),event=event,
                     prev=entries[-1]["sha256"] if entries else "0"*64)
        entry["sha256"] = digest(entry)
        _fold([*entries,entry])
        _add_line(self.root/"log.jsonl",entry)
        self._head(entry)
        return entry

    def _head(self, entry):
        wanted,file = canonical(dict(n=entry["n"],sha256=entry["sha256"])),self.root/"HEAD"
        if not file.is_file() or file.read_bytes()!=wanted:
            _put(file,wanted)

    @contextmanager
    def _alone(self):
        self.root.mkdir(parents=True,exist_ok=True)
        with (self.root/"lock").open("w") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            yield

    def _state(self):
        return _fold(self.entries())

    def _candidate(self, name, *states):
        state = self._state()
        found = state["candidates"].get(name)
        if found is None:
            raise Refused("unknown_candidate",f"There is no candidate {name}.")
        if found["state"] not in states:
            raise Refused("wrong_state",f"{name} is {found['state']}.")
        if any(found[k]!=v for k,v in self.pins.items()):
            raise Refused("split_changed","The split or the rule changed after the candidate was proposed.")
        return found,state

    # -- versions

    def _version(self, state, number=None):
        number = number or state["active"]
        if number is None:
            raise Refused("not_installed","No policy is installed.")
        found = next((v for v in state["versions"] if v["version"]==number),None)
        if found is None:
            raise Refused("unknown_version",f"There is no version {number}.")
        return found

    def active(self):
        return {k:v for k,v in self._version(self._state()).items() if k in ("version","weights","candidate")}

    def _file(self, sha):
        return self.root/"weights"/f"{sha}.pt"

    def _intact(self, sha):
        file = self._file(sha)
        if not file.is_file() or file_digest(file)!=sha:
            raise Refused("weights_changed",f"The stored weights {sha[:12]} are missing or damaged.")
        return file

    def weights(self, version=None):
        return self._intact(self._version(self._state(),version)["weights"])

    def _store(self, file):
        data = Path(file).read_bytes()
        sha = digest(data)
        if not self._file(sha).is_file() or file_digest(self._file(sha))!=sha:
            _put(self._file(sha),data,0o444)
        return sha

    def install(self, file):
        """The baseline. It was not judged by this gate and its record says so."""
        with self._alone():
            if self._state()["versions"]:
                raise Refused("already_installed","A policy is already installed. Propose a candidate instead.")
            return self._append("installed",robot=self.robot,rig=self.rig,weights=self._store(file),revisions=self.revisions,numbers=self.numbers(file))

    def rollback(self, reason):
        with self._alone():
            state = self._state()
            now = self._version(state)
            if now["previous"] is None:
                raise Refused("no_previous","There is no earlier version.")
            self._intact(self._version(state,now["previous"])["weights"])
            return self._append("rolled_back",version=now["previous"],left=now["version"],reason=str(reason))

    def status(self):
        state = self._state()
        return dict(versions=[dict(v,active=v["version"]==state["active"]) for v in state["versions"]],
                    candidates={k:{f:v.get(f) for f in ("state","round","target","training","parent","origin","incumbent","weights")}
                                for k,v in state["candidates"].items()})

    # -- one candidate

    def _declare(self, name, round, target):
        state = self._state()
        self._version(state)
        if not isinstance(name,str) or not NAME.fullmatch(name):
            raise Refused("bad_record","Name a candidate with lower-case letters, digits and dashes.")
        if name in state["candidates"]:
            raise Refused("wrong_state",f"{name} was already proposed.")
        if type(round) is not int or not 1<=round<=len(self.split["rounds"]):
            raise Refused("bad_split",f"The split has {len(self.split['rounds'])} rounds.")
        if target not in {g["role"] for g in self.split["cases"]}-KNOWN:
            raise Refused("bad_split","The target must be a role of the split that can improve.")
        return state

    def _new(self, state, file):
        """The digest of what decides these weights' choices. Weights that this registry has held before are no new candidate."""
        sha,numbers = file_digest(file),self.numbers(file)
        for name,old in (*((f"version {v['version']}",v) for v in state["versions"]),*state["candidates"].items()):
            if old.get("weights") and (old["weights"]==sha or (old.get("numbers") or self.numbers(self._intact(old["weights"])))==numbers):
                raise Refused("same_weights",f"These weights were already here as {name}. A new name or a new file does not make them a new candidate.")
        return numbers

    def _parent(self, state, start, round):
        """What training may start from: a version, or a candidate that an earlier round rejected. The log names it either way."""
        for v in reversed(state["versions"]):
            if v["weights"]==start:
                return dict(candidate=v["candidate"],version=v["version"],result=v["how"]),v.get("features")
        for name,c in state["candidates"].items():
            if c.get("weights")==start:
                if c["state"]!="rejected":
                    raise Refused("incompatible_start",f"{name} has not been decided yet.")
                if c["round"]>=round:
                    raise Refused("incompatible_start",f"{name} belongs to round {c['round']}. Only a later round, with its own hidden starts, may build on it.")
                return dict(candidate=name,version=None,result="rejected"),c.get("features")
        raise Refused("incompatible_start","Training may only start from a version in this registry or from a candidate it rejected in an earlier round.")

    def enter(self, name, file, *, round, target, origin, why):
        """A candidate that was trained elsewhere. It says who entered it and what it was trained and tuned on, and passes the same gate."""
        with self._alone():
            state = self._declare(name,round,target)
            check_origin(origin,self.split)
            numbers = self._new(state,file)
            return self._append("entered",candidate=name,round=round,target=target,origin=dict(origin,outside=True),why=str(why),weights=self._store(file),
                                numbers=numbers,features=self.revisions.get("features"),**self.pins,development=digest(self.development()))

    def propose(self, name, *, round, target, training, why):
        """Declare the target and the training budget before anything is trained."""
        with self._alone():
            state,parent = self._declare(name,round,target),None
            if set(training)!=TRAINING:
                raise Refused("unknown_field",f"Training takes exactly {', '.join(sorted(TRAINING))}.")
            if not all(type(training[k]) is int and training[k]>=(k in ("scenes","epochs","seconds")) for k in TRAINING-{"start"}):
                raise Refused("bad_record","Training budgets are whole numbers.")
            allowed,last = self.split["training"],training["first_seed"]+training["scenes"]+training["mined"]-1
            if not allowed["first"]<=training["first_seed"]<=last<=allowed["last"]:
                raise Refused("outside_training_range",f"Training seeds must lie in {allowed['first']} to {allowed['last']}.")
            if training["start"] is not None:
                parent,features = self._parent(state,training["start"],round)
                if features!=self.revisions.get("features"):
                    raise Refused("incompatible_start","Those weights read their inputs in another way than the current code.")
            return self._append("proposed",candidate=name,round=round,target=target,training=training,parent=parent,why=str(why),**self.pins,
                                development=digest(self.development()))

    def job(self, name):
        """A folder with everything the trainer gets: its settings and the weights to start from."""
        with self._alone():
            found,_ = self._candidate(name,"proposed")
            folder = self.root/"jobs"/name
            shutil.rmtree(folder,ignore_errors=True)
            _put(folder/"job.json",json.dumps(dict(robot=self.robot,training=dict(found["training"],start="start.pt" if found["training"]["start"] else None)),
                                              indent=1).encode())
            if found["training"]["start"]:
                _put(folder/"start.pt",self._intact(found["training"]["start"]).read_bytes())
            return folder

    def trained(self, name, file, cost):
        with self._alone():
            found,state = self._candidate(name,"proposed")
            if not _number(cost.get("seconds")) or not _number(cost.get("examples")):
                raise Refused("bad_record","Report the seconds and examples that training used.")
            if cost["seconds"]>found["training"]["seconds"]:
                raise Refused("over_budget",f"Training took {cost['seconds']:.0f} s of {found['training']['seconds']}.")
            numbers = self._new(state,file)
            return self._append("trained",candidate=name,weights=self._store(file),numbers=numbers,features=self.revisions.get("features"),cost=cost)

    def _evidence(self, name, stage):
        return self.root/"hidden"/f"{name}-{stage}.json",self.root/"hidden"/f"{name}-{stage}.jsonl"

    def begin(self, name, stage):
        """Spend one block of hidden starts on this candidate. After a crash it returns the same manifest again."""
        with self._alone():
            if stage not in STAGES:
                raise Refused("wrong_state","The stages are evaluation and confirmation.")
            found,state = self._candidate(name,"trained" if stage=="evaluation" else "passed",stage)
            if found["state"]==stage:
                return self.manifest(name,stage)
            now = self._version(state)
            if stage=="confirmation":
                self._same(self.manifest(name,"evaluation"),now)
            todo = cases(self.split,found["round"],stage)
            block = [todo[0]["seed"],todo[-1]["seed"]]
            spent = next((b[2] for b in state["blocks"] if b[0]<=block[1] and block[0]<=b[1]),None)
            if spent:
                raise Refused("block_spent",f"These starts were already used for {spent}.")
            for role,least in ((found["target"],self.rule.least_target),("earlier",self.rule.least_earlier)):
                have = sum(case["role"]==role for case in todo)
                if have<least:
                    raise Refused("too_few_cases",f"The rule needs {least} {role} starts and the split has {have}.")
            self._intact(now["weights"]); self._intact(found["weights"])
            manifest = dict(schema=SCHEMA,robot=self.robot,rig=self.rig,candidate=name,stage=stage,round=found["round"],
                            incumbent=now["weights"],incumbent_version=now["version"],weights=found["weights"],
                            split=dict(id=self.split["id"],sha256=self.pins["split_sha256"]),rule=asdict(self.rule),
                            rule_sha256=self.pins["rule_sha256"],revisions=self.revisions,budget=BUDGET,target=found["target"],cases=todo)
            if "lines" in self.split:
                manifest["lines"] = self.split["lines"]
            file,sheet = self._evidence(name,stage)
            _put(file,canonical(manifest))
            sheet.unlink(missing_ok=True)       # nothing recorded before this event counts
            self._append("began",candidate=name,stage=stage,incumbent=now["version"],block=block,manifest=digest(manifest))
            return manifest

    def _same(self, manifest, active):
        if manifest["revisions"]!=self.revisions:
            raise Refused("code_changed","The code, rig or scenes changed since the evaluation, so it no longer counts.")
        if (manifest["incumbent_version"],manifest["incumbent"])!=(active["version"],active["weights"]):
            raise Refused("stale_incumbent","Another version became active since the evaluation, so it no longer counts.")

    def manifest(self, name, stage):
        found = self._state()["candidates"].get(name) or {}
        file = self._evidence(name,stage)[0]
        if stage not in found:
            raise Refused("wrong_state",f"{name} has no {stage}.")
        data = file.read_bytes() if file.is_file() else b""
        if digest(data)!=found[stage]["manifest"]:
            raise Refused("evidence_changed",f"The {stage} manifest of {name} was changed.")
        return json.loads(data)

    def missing(self, name, stage):
        """Cases and sides that still have to run."""
        self._candidate(name,stage)
        done = {(r["case"],r["side"]) for r in _lines(self._evidence(name,stage)[1])}
        return [(c["id"],side) for c in self.manifest(name,stage)["cases"] for side in SIDES if (c["id"],side) not in done]

    def add(self, name, stage, row):
        with self._alone():
            self._candidate(name,stage)
            manifest = self.manifest(name,stage)
            check_row(row,manifest)
            if (manifest["revisions"]!=self.revisions):
                raise Refused("code_changed","The code, rig or scenes changed during the comparison.")
            file = self._evidence(name,stage)[1]
            if row["case"] not in {c["id"] for c in manifest["cases"]} or any(
                    (r["case"],r["side"])==(row["case"],row["side"]) for r in _lines(file)):
                raise Refused("bad_row",f"{row['case']} is unknown or was reported twice.")
            _add_line(file,row)

    def judge(self, name, stage):
        """Apply the rule once. A rejection is final."""
        with self._alone():
            self._candidate(name,stage)
            manifest,file = self.manifest(name,stage),self._evidence(name,stage)[1]
            rows = _lines(file)
            verdict = decide(manifest,rows,self.rule)
            self._append("judged",candidate=name,stage=stage,passed=verdict["passed"],reasons=verdict["reasons"],rows=digest(rows),verdict=verdict)
            return verdict

    def _judged(self, name, found, stage):
        """Read the stored rows again and repeat the decision."""
        manifest,rows = self.manifest(name,stage),_lines(self._evidence(name,stage)[1])
        if digest(rows)!=found[stage]["rows"]:
            raise Refused("evidence_changed",f"The {stage} results of {name} were changed.")
        verdict = decide(manifest,rows,Rule(**manifest["rule"]))
        if canonical(verdict)!=canonical(found[stage]["verdict"]):
            raise Refused("evidence_changed",f"The {stage} of {name} no longer gives the logged verdict.")
        return manifest,verdict

    def promote(self, name):
        """Everything is checked again from the stored evidence. The one line at the end is the promotion."""
        with self._alone():
            found,state = self._candidate(name,"confirmed")
            now = self._version(state)
            for stage in STAGES:
                manifest,verdict = self._judged(name,found,stage)
                self._same(manifest,now)
                if not verdict["passed"]:
                    raise Refused("wrong_state",f"{name} did not pass its {stage}.")
            self._intact(found["weights"])
            return self._append("promoted",candidate=name,version=len(state["versions"])+1,weights=found["weights"],previous=now["version"],
                                features=self.revisions.get("features"),**{stage:found[stage]["rows"] for stage in STAGES})

    # -- evidence

    def record(self, version=None):
        """What another machine needs to know about a version. See check_record."""
        entries = self.entries()
        state = _fold(entries)
        v = self._version(state,version)
        entry = entries[v["n"]-1]
        before = v["previous"] and self._version(state,v["previous"])
        body = dict(schema=SCHEMA,robot=self.robot,rig=self.rig,version=v["version"],how=v["how"],candidate=v["candidate"],
                    weights=dict(sha256=v["weights"],bytes=self._intact(v["weights"]).stat().st_size),
                    previous=before and dict(version=before["version"],sha256=before["weights"]),log=dict(n=entry["n"],sha256=entry["sha256"]))
        if v["how"]=="installed":
            body["revisions"] = entry["revisions"]
        else:
            found = state["candidates"][v["candidate"]]
            for stage in STAGES:
                manifest,verdict = self._judged(v["candidate"],found,stage)
                body[stage] = dict({k:verdict[k] for k in ("passed","target","earlier","unsafe","harm","all")},rows_sha256=found[stage]["rows"])
            body.update({k:manifest[k] for k in ("revisions","split","rule_sha256")})
        return dict(body,sha256=digest(body))

    def audit(self):
        """Repeat every decision from the stored rows and check every file. An empty list of problems means it all agrees."""
        entries = self.entries()
        state,problems = _fold(entries),[]
        def attempt(what, call):
            try:
                call()
            except (Refused,OSError,ValueError) as exc:
                problems.append(f"{what}: {exc}")
        for v in state["versions"]:
            attempt(f"version {v['version']}",lambda: self._intact(v["weights"]))
        for name,c in state["candidates"].items():
            for stage in STAGES:
                if "rows" in c.get(stage,{}):
                    attempt(f"{name} {stage}",lambda: self._judged(name,c,stage))
        return dict(lines=len(entries),last=entries[-1]["sha256"] if entries else None,active=state["active"],
                    decisions={k:c["state"] for k,c in state["candidates"].items()},problems=problems)

    # -- what training and prompts may know

    def development(self):
        return _lines(self.root/"development.jsonl")

    def record_development(self, episode):
        check_episode(episode,self.split)
        with self._alone():
            if any(e["id"]==episode["id"] for e in self.development()):
                raise Refused("bad_record",f"{episode['id']} is already recorded.")
            _add_line(self.root/"development.jsonl",episode)

    def grades(self):
        """What the simulator measured in each development episode. For the evaluator: ``brief`` must never read it."""
        return _lines(self.root/"grades.jsonl")

    def record_grade(self, name, row):
        check_result(dict(row,side="incumbent"))
        with self._alone():
            if not any(g["id"]==name for g in self.grades()):
                _add_line(self.root/"grades.jsonl",dict(row,id=name))

    def brief(self):
        """The only material a proposer or a prompt may use: development episodes, budgets and yes-or-no decisions."""
        state,families = self._state(),{}
        for e in self.development():
            f = families.setdefault(e["family"],dict(episodes=0,verified=0,refused=0,interventions=0,failures={}))
            f["episodes"] += 1
            for key in ("verified","refused"):
                f[key] += e[key]
            f["interventions"] += len(e["interventions"])
            if e["failure"]:
                f["failures"][e["failure"]] = f["failures"].get(e["failure"],0)+1
        result = lambda c: c["state"] if c["state"] in ("promoted","rejected") else "open"
        return dict(robot=self.robot,incumbent=self._version(state)["weights"],rounds=len(self.split["rounds"]),
                    targets=sorted({g["role"] for g in self.split["cases"]}-KNOWN),training_seeds=self.split["training"],
                    development=families,tried=[dict(candidate=k,round=c["round"],training=c["training"],why=c["why"],result=result(c),outside=bool(c["origin"]),
                                                     weights=c.get("weights"))
                                                for k,c in state["candidates"].items()])


def prompt(brief):
    """Text for a model that proposes the next training run. It holds the brief and nothing else."""
    return ("Propose the next training run for a robot grasp scorer in simulation. Reply with JSON holding "
            +", ".join(sorted(TRAINING))+" and why. You see development episodes only.\n"+json.dumps(brief,indent=1,sort_keys=True))


def check_episode(e, split):
    """Refuse anything a real robot could not know, and anything from the hidden part of the split."""
    def bad(message):
        raise Refused("bad_record",message)
    shapes = dict(scene={"seed","layout","station","revision"},budget=set(BUDGET),used={"sim_seconds","attempts"})
    if not isinstance(e,dict):
        bad("An episode must be one record.")
    extra = set(e)-EPISODE
    for key,allowed in shapes.items():
        if not isinstance(e.get(key),dict):
            bad(f"{key} is missing.")
        extra |= {f"{key}.{k}" for k in set(e[key])-allowed}
    if not isinstance(e.get("interventions"),list) or not all(isinstance(i,dict) for i in e["interventions"]):
        bad("interventions must be a list of records.")
    extra |= {f"interventions.{k}" for i in e["interventions"] for k in set(i)-{"kind","t_s","what"}}
    if extra:
        raise Refused("unknown_field",f"Not allowed in a development record: {', '.join(sorted(extra))}.")
    if set(e)!=EPISODE or any(set(e[k])!=v for k,v in shapes.items()) or any(set(i)!={"kind","t_s","what"} for i in e["interventions"]):
        bad("A field is missing.")
    text = lambda *keys: all(isinstance(e[k],str) and e[k] for k in keys)
    if (e["schema"]!=SCHEMA or not text("id","rig","rig_sha256","request","family","policy","code") or type(e["verified"]) is not bool
            or type(e["refused"]) is not bool or not all(e[k] is None or isinstance(e[k],str) for k in ("failure","stop"))
            or not isinstance(e["recoveries"],list) or not all(isinstance(r,str) for r in e["recoveries"])
            or not _number(e["attempts"]) or not all(_number(v) for v in (*e["used"].values(),*e["budget"].values()))
            or not all(isinstance(i["kind"],str) and isinstance(i["what"],str) and _number(i["t_s"]) for i in e["interventions"])):
        bad("A field has the wrong type.")
    part = split["development"]
    if type(e["scene"]["seed"]) is not int or not part["first"]<=e["scene"]["seed"]<=part["last"] or e["family"] not in part["families"]:
        raise Refused("not_development","Only development seeds and families can be recorded.")
    words = canonical(e).decode()
    if any(re.search(rf"\b{re.escape(name)}\b",words) for name in hidden_families(split)):
        raise Refused("not_development","The record names a hidden family.")


def check_record(record, file, rule=RULE):
    """Check a promotion record and the weights it describes, on any machine, without the registry."""
    if not isinstance(record,dict) or record.get("schema")!=SCHEMA or record.get("sha256")!=digest({k:v for k,v in record.items() if k!="sha256"}):
        raise Refused("bad_record","The promotion record was changed or is not one.")
    if record["how"]=="promoted" and (record["rule_sha256"]!=digest(asdict(rule))
                                      or not all(record[s]["passed"] and record[s]["unsafe"]==0 for s in STAGES)):
        raise Refused("bad_record","The policy was not promoted by the current rule.")
    if record["how"] not in ("promoted","installed"):
        raise Refused("bad_record","Unknown kind of version.")
    if not Path(file).is_file() or file_digest(file)!=record["weights"]["sha256"]:
        raise Refused("weights_changed","The weights are not the ones in the record.")


# ---- the trainer's process

SANDBOX = Path("/usr/bin/sandbox-exec")


def isolated(command, job, *, hide, seconds):
    """Run a trainer that can read neither the registry nor the split, and stop it when its time is up.

    macOS enforces it for the process and its workers. Elsewhere the trainer only never learns where they are.
    """
    job = Path(job).resolve()
    env = {k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG") if k in os.environ}
    env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    kind = "job folder only"
    if SANDBOX.is_file():
        quoted = lambda path: json.dumps(str(Path(path).resolve()))
        rules = "".join(f"(deny file-read* file-write* (subpath {quoted(p)}))" for p in hide)
        command = [str(SANDBOX),"-p",f"(version 1)(allow default){rules}(allow file-read* file-write* (subpath {quoted(job)}))",*command]
        kind = "sandbox"
    start = time.monotonic()
    with (job/"output.txt").open("wb") as output:
        child = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code = child.wait(seconds)
        except subprocess.TimeoutExpired:
            raise Refused("over_budget",f"Training was stopped after {seconds} s.") from None
        finally:
            try:
                os.killpg(child.pid,signal.SIGKILL)     # workers it left behind, or all of it
            except (ProcessLookupError,PermissionError):
                pass
            child.wait()
    if code:
        raise Refused("training_failed",(job/"output.txt").read_text(errors="replace")[-600:])
    return dict(seconds=round(time.monotonic()-start,1),isolation=kind)
