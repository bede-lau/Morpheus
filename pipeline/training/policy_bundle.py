"""One policy version in one file: how it is packed, and every check it must pass before a receiver may use it.

A bundle is an uncompressed zip with a manifest, plain-number weights and evidence records. Its sha256 is its identity.
Reading one never unpacks it to disk, never runs anything from it and never loads a pickle. Only the standard library and
NumPy are needed, so a receiver can check a bundle without a simulator or a learning framework.
"""
from dataclasses import dataclass
import hashlib
import io
import json
import math
import re
import struct
import zipfile

FORMAT = 1
MAX_BYTES,MAX_MEMBER,MAX_MANIFEST,MAX_RECORD = 64_000_000,48_000_000,256_000,1_000_000
MANIFEST,WEIGHTS,PROBE = "manifest.json","weights.safetensors","probe.safetensors"
SCENE,PROMOTION = "records/scene.json","records/promotion.json"
MEMBERS = {WEIGHTS:MAX_MEMBER,PROBE:MAX_RECORD,SCENE:MAX_RECORD,PROMOTION:MAX_RECORD}
CLOCK_SKEW = 300        # s: how far ahead of the receiver's clock a bundle may have been made
# How far the receiver's own calibration may lie from the one the policy was checked with.
CAMERA_SHIFT,CAMERA_TURN,CAMERA_FOCUS,CAMERA_CENTER = .005,math.radians(.5),.005,1.     # m, rad, share, pixels

REFUSALS = {
    # transfer
    "armed":"Commands are on. Disarm before changing versions.",
    "too_large":"The file is larger than a receiver accepts.",
    "no_transfer":"No transfer of this file is open.",
    "out_of_order":"A piece is missing before this one.",
    "incomplete":"The transfer has not finished.",
    "corrupt":"The file does not match the announced digest.",
    "storage":"The receiver could not write to its disk.",
    "receiver_running":"Another receiver is using this store.",
    # file
    "not_a_bundle":"This is not a policy bundle.",
    "unsafe_path":"The bundle holds a file that a bundle may not contain.",
    "duplicate_entry":"The bundle holds the same file twice.",
    "compressed":"The bundle is compressed or encrypted.",
    "missing_file":"A listed file is missing.",
    "file_digest":"A file does not match the manifest.",
    "bad_manifest":"The manifest is malformed.",
    "bad_weights":"The weights are not plain, finite numbers in the expected layout.",
    # compatibility
    "wrong_robot":"The bundle is for another robot.",
    "rig_mismatch":"The robot's geometry or limits differ.",
    "joint_mismatch":"The joints differ in order, unit or limits.",
    "control_mismatch":"The control rate or timing limits differ.",
    "runtime_mismatch":"The receiver runs other software versions.",
    "task_unsupported":"The receiver does not run this task here.",
    "camera_mismatch":"The camera calibration differs too much.",
    "scene_mismatch":"The room has changed since this policy was checked.",
    # order and age
    "stale_version":"The receiver has already had this version or a newer one.",
    "expired":"The evidence for this version is too old.",
    "not_yet_valid":"The bundle was made in the future. Check the clocks.",
    "previous_mismatch":"The bundle replaces another version than the one that is active.",
    "rejected_version":"This version was rolled back here.",
    # evidence
    "standin_evidence":"A record is a stand-in, not real evidence.",
    "bad_evidence":"A record does not belong to this policy.",
    "not_promoted":"The policy was not promoted over the one it replaces.",
    "probe_failed":"The policy does not give its recorded answers on this receiver.",
    # operator
    "nothing_active":"No version is active.",
    "not_installed":"This version is not on the receiver.",
    "wrong_version":"Another version is active.",
    "no_previous":"There is no earlier version to go back to.",
    "no_operator":"Name the operator.",
    "old_session":"The message belongs to an earlier connection.",
    "wrong_code":"The arming code is wrong, used or out of date.",
    "emergency_stop":"The emergency stop is pressed, or its state is unknown.",
    "no_heartbeat":"The operator station is not sending a heartbeat.",
    "no_fresh_frames":"There are not enough camera frames from after the stop.",
    "checkpoint_decision":"A checkpoint exists. Choose to resume it or to start again.",
    "checkpoint_mismatch":"The checkpoint belongs to another robot, room or task.",
    "checkpoint_unconfirmed":"A finished step was not seen to hold after the stop.",
    # command
    "not_armed":"Commands are off.",
    "duplicate_command":"This command was already delivered.",
    "limit":"The command breaks a limit.",
}


class Refused(Exception):
    """A request was turned down and nothing changed. ``code`` is one of ``REFUSALS``."""
    def __init__(self, code, detail=""):
        self.code,self.detail = code,str(detail)
        super().__init__(REFUSALS[code]+(f" {detail}" if detail else ""))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


# Weights ----------------------------------------------------------------------
# The safetensors layout: 8 bytes of header length, a JSON header, then raw little-endian numbers without gaps.
_TYPES = {"F32":("<f4",4),"I64":("<i8",8)}


def tensors_to_bytes(tensors):
    import numpy as np
    header,body,at = {},[],0
    for name in sorted(tensors):
        value = np.asarray(tensors[name])
        kind = {"f4":"F32","i8":"I64"}.get(value.dtype.str[1:])
        if kind is None:
            raise ValueError(f"{name} must be float32 or int64.")
        raw = value.astype(_TYPES[kind][0]).tobytes()
        header[name] = dict(dtype=kind,shape=list(value.shape),data_offsets=[at,at+len(raw)])
        body.append(raw)
        at += len(raw)
    head = json.dumps(header,separators=(",",":")).encode()
    head += b" "*(-len(head)%8)
    return struct.pack("<Q",len(head))+head+b"".join(body)


def tensors_from_bytes(data):
    """Read-only arrays by name. Anything but finite numbers that fill the file exactly is refused."""
    import numpy as np
    try:
        size, = struct.unpack_from("<Q",data)
        if size>min(MAX_RECORD,len(data)-8):
            raise ValueError("header length")
        header = _json(data[8:8+size])
        header.pop("__metadata__",None)
        body = memoryview(data)[8+size:]
        result,at = {},0
        for name,item in sorted(header.items(),key=lambda row:(row[1]["data_offsets"],row[0])):
            (kind,width),shape,(start,end) = _TYPES[item["dtype"]],item["shape"],item["data_offsets"]
            if (set(item)!={"dtype","shape","data_offsets"} or len(shape)>6
                    or any(type(n) is not int or n<0 for n in (*shape,start,end))
                    or start!=at or end-start!=math.prod(shape)*width or end>len(body)):
                raise ValueError(name)
            value = np.frombuffer(body[start:end],kind).reshape(shape)
            if not np.isfinite(value).all():
                raise ValueError(f"{name} is not finite")
            result[name],at = value,end
        if at!=len(body) or not result:
            raise ValueError("size")
        return result
    except (ValueError,KeyError,TypeError,AttributeError,IndexError,struct.error) as exc:
        raise Refused("bad_weights",exc) from None


# Manifest ---------------------------------------------------------------------
def _json(data):
    def pairs(rows):
        result = dict(rows)
        if len(result)!=len(rows):
            raise ValueError("repeated key")
        return result

    def constant(name):
        raise ValueError(name)
    try:
        value = json.loads(data.decode("utf-8"),object_pairs_hook=pairs,parse_constant=constant)
    except RecursionError:
        raise ValueError("too deeply nested") from None
    if type(value) is not dict:
        raise ValueError("not an object")
    return value


def _number(low=-math.inf, high=math.inf):
    return lambda v: type(v) in (int,float) and math.isfinite(v) and low<=v<=high


def _whole(low, high=10**12):
    return lambda v: type(v) is int and low<=v<=high


def _text(pattern):
    return lambda v: type(v) is str and re.fullmatch(pattern,v) is not None


_sha = _text("[0-9a-f]{64}")
_name = _text("[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}")
_positive = _number(1e-9,1e6)


def _is(value):
    return lambda v: type(v) is type(value) and v==value


def _list(item, low=1, high=64):
    return lambda v, where: _require(type(v) is list and low<=len(v)<=high,where) or [_fits(x,item,f"{where}[{i}]")
                                                                                       for i,x in enumerate(v)]


def _maybe(item):
    return lambda v, where: None if v is None else _fits(v,item,where)


def _anything(v):
    return type(v) is dict


PROFILE = dict(
    robot=dict(name=_name,rig=_sha,
               joints=_list(dict(name=_name,unit=lambda v:v in ("m","rad"),low=_number(),high=_number(),max_rate=_number(0.,1e3)))),
    control=dict(rate_hz=_positive,write_hz=_positive,heartbeat_timeout_s=_number(1e-3,2.),max_arrival_age_s=_number(1e-3,1.),
                 max_observation_age_s=_number(1e-3,1.),fresh_frames=_whole(1,100)),
    runtime=dict(python=_name,numpy=_name,torch=_name,mujoco=_name,code=_sha),
    task=dict(kinds=_list(_name),station=_name),
    scene=dict(revision=_sha),
    camera=dict(width=_whole(1,10**5),height=_whole(1,10**5),fx=_positive,fy=_positive,cx=_number(),cy=_number(),
                depth_min=_positive,depth_max=_positive,rate_hz=_positive,detail_scale=_whole(1,64),
                T_base_camera=_list(_number(-100,100),16,16)))
SCHEMA = dict(
    PROFILE,format=_is(FORMAT),simulation_only=_is(True),name=_name,version=_whole(1),created=_whole(0),expires=_whole(0),
    model=dict(weights_sha256=_sha,source_sha256=_sha,training=_anything),
    scene=dict(PROFILE["scene"],record=_is(SCENE)),
    evidence=dict(promotion=_is(PROMOTION),sha256=_sha),
    previous=_maybe(dict(version=_whole(1),sha256=_sha)),
    files=_list(dict(path=lambda v:v in MEMBERS,bytes=_whole(1,MAX_MEMBER),sha256=_sha),len(MEMBERS),len(MEMBERS)))


def _require(ok, where):
    if not ok:
        raise Refused("bad_manifest",where)


def _fits(value, schema, where):
    if isinstance(schema,dict):
        _require(type(value) is dict,where)
        wrong = set(value)^set(schema)
        _require(not wrong,f"{where}: {', '.join(sorted(map(str,wrong)))[:200]}")
        for key,item in schema.items():
            _fits(value[key],item,f"{where}.{key}")
    elif schema.__code__.co_argcount==2:
        schema(value,where)
    else:
        try:
            ok = schema(value)
        except TypeError:       # an unhashable value where a name belongs
            ok = False
        _require(ok,where)


def check_profile(profile):
    """A receiver's own facts have the same layout as the parts of a manifest they are compared with."""
    _fits(profile,PROFILE,"receiver")
    return profile


def check_manifest(manifest):
    _fits(manifest,SCHEMA,"manifest")
    _require(manifest["created"]<manifest["expires"],"manifest.expires")
    _require(len({f["path"] for f in manifest["files"]})==len(manifest["files"]),"manifest.files")
    joints = manifest["robot"]["joints"]
    _require(len({j["name"] for j in joints})==len(joints),"manifest.robot.joints")
    _require(all(j["low"]<=j["high"] for j in joints),"manifest.robot.joints")
    pose,(a,b,c) = manifest["camera"]["T_base_camera"],((0,1,2),(4,5,6),(8,9,10))
    dot = lambda i,j: sum(pose[p]*pose[q] for p,q in zip(i,j))
    _require(all(abs(dot(i,j)-(i==j))<1e-3 for i in (a,b,c) for j in (a,b,c)) and pose[12:]==[0,0,0,1],
             "manifest.camera.T_base_camera")
    return manifest


# Packing and reading ----------------------------------------------------------
@dataclass(frozen=True)
class Bundle:
    sha256: str
    manifest: dict
    members: dict       # name -> bytes, every one already checked against the manifest

    @property
    def version(self):
        return self.manifest["version"]

    def record(self, name):
        try:
            return _json(self.members[name])
        except ValueError as exc:
            raise Refused("bad_evidence",f"{name}: {exc}") from None


def pack(manifest, members):
    """Bytes of a bundle. The same input always gives the same bytes, so the digest can be reproduced."""
    manifest = dict(manifest,files=[dict(path=n,bytes=len(members[n]),sha256=sha256(members[n])) for n in sorted(members)])
    out = io.BytesIO()
    with zipfile.ZipFile(out,"w",zipfile.ZIP_STORED) as z:
        for name,data in ((MANIFEST,canonical(manifest)),*sorted(members.items())):
            z.writestr(zipfile.ZipInfo(name,(1980,1,1,0,0,0)),data)
    return out.getvalue()


def read(data, digest=None):
    """Every check that needs the file alone. ``digest`` is what the sender announced."""
    if len(data)>MAX_BYTES:
        raise Refused("too_large",f"{len(data)} bytes.")
    actual = sha256(data)
    if digest is not None and actual!=digest:
        raise Refused("corrupt")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            entries = z.infolist()
            names = [e.filename for e in entries]
            for e in entries[:len(MEMBERS)+2]:
                # orig_filename still shows what a null byte or a backslash was meant to hide.
                if e.orig_filename!=e.filename or e.filename!=MANIFEST and e.filename not in MEMBERS or e.external_attr>>28 not in (0,8):
                    raise Refused("unsafe_path",repr(e.orig_filename[:80]))
            if len(set(names))!=len(names):
                raise Refused("duplicate_entry")
            members = {}
            for e in entries:
                if e.compress_type!=zipfile.ZIP_STORED or e.compress_size!=e.file_size or e.flag_bits&1:
                    raise Refused("compressed",e.filename)
                if e.file_size>MEMBERS.get(e.filename,MAX_MANIFEST):
                    raise Refused("too_large",e.filename)
                members[e.filename] = z.read(e)
    except Refused:
        raise
    except Exception as exc:        # zipfile raises many kinds of error on a damaged file. All mean the same here.
        raise Refused("not_a_bundle",type(exc).__name__) from None
    if MANIFEST not in members:
        raise Refused("missing_file",MANIFEST)
    try:
        manifest = _json(members.pop(MANIFEST))
    except ValueError as exc:
        raise Refused("bad_manifest",exc) from None
    check_manifest(manifest)
    for item in manifest["files"]:
        if item["path"] not in members:
            raise Refused("missing_file",item["path"])
        body = members[item["path"]]
        if len(body)!=item["bytes"] or sha256(body)!=item["sha256"]:
            raise Refused("file_digest",item["path"])
    if sha256(members[WEIGHTS])!=manifest["model"]["weights_sha256"]:
        raise Refused("file_digest","The manifest names other weights.")
    if sha256(members[PROMOTION])!=manifest["evidence"]["sha256"]:
        raise Refused("bad_evidence","The manifest names another promotion record.")
    tensors_from_bytes(members[WEIGHTS])
    tensors_from_bytes(members[PROBE])
    return Bundle(actual,manifest,members)


# Fit for one receiver ---------------------------------------------------------
def camera_error(a, b):
    """Shift in m, turn in rad, relative focus error and centre error in pixels between two calibrations."""
    p,q = a["T_base_camera"],b["T_base_camera"]
    shift = math.dist((p[3],p[7],p[11]),(q[3],q[7],q[11]))
    trace = sum(p[4*i+j]*q[4*i+j] for i in range(3) for j in range(3))
    # The chord is accurate for small turns, where the arc cosine of the trace is not.
    chord = math.sqrt(max(0.,sum((p[4*i+j]-q[4*i+j])**2 for i in range(3) for j in range(3))))
    turn = 2*math.asin(min(1.,chord/math.sqrt(8))) if trace>-1 else math.pi
    return (shift,turn,max(abs(a[k]/b[k]-1) for k in ("fx","fy")),max(abs(a[k]-b[k]) for k in ("cx","cy")))


def check_fit(bundle, profile, *, now, allow_standins=False):
    """Whether this receiver may run this bundle at all. The order of versions is the store's business."""
    m = bundle.manifest
    if m["robot"]["name"]!=profile["robot"]["name"]:
        raise Refused("wrong_robot",f"{m['robot']['name']}, not {profile['robot']['name']}.")
    if m["robot"]["joints"]!=profile["robot"]["joints"]:
        raise Refused("joint_mismatch")
    if m["robot"]["rig"]!=profile["robot"]["rig"]:
        raise Refused("rig_mismatch")
    if m["control"]!=profile["control"]:
        raise Refused("control_mismatch",_differs(m["control"],profile["control"]))
    if m["runtime"]!=profile["runtime"]:
        raise Refused("runtime_mismatch",_differs(m["runtime"],profile["runtime"]))
    if m["task"]["station"]!=profile["task"]["station"] or not set(m["task"]["kinds"])<=set(profile["task"]["kinds"]):
        raise Refused("task_unsupported")
    ours,theirs = profile["camera"],m["camera"]
    exact = ("width","height","depth_min","depth_max","rate_hz","detail_scale")
    limits = (CAMERA_SHIFT,CAMERA_TURN,CAMERA_FOCUS,CAMERA_CENTER)
    error = camera_error(ours,theirs)
    if any(ours[k]!=theirs[k] for k in exact) or any(e>limit for e,limit in zip(error,limits)):
        raise Refused("camera_mismatch",f"{1000*error[0]:.1f} mm and {math.degrees(error[1]):.2f} degrees apart.")
    if m["scene"]["revision"]!=profile["scene"]["revision"]:
        raise Refused("scene_mismatch")
    if m["created"]>now+CLOCK_SKEW:
        raise Refused("not_yet_valid")
    if now>=m["expires"]:
        raise Refused("expired")
    scene,promotion = bundle.record(SCENE),bundle.record(PROMOTION)
    if not allow_standins and any(r.get("standin") is not False for r in (scene,promotion)):
        raise Refused("standin_evidence")
    if scene.get("kind")!="calibrated-room" or scene.get("digest")!=m["scene"]["revision"]:
        raise Refused("bad_evidence","The scene record is for another room.")
    judged = promotion.get("weights")
    # The gate judged the trained file. The packer turned that same file into the plain numbers in here.
    if (type(judged) is not dict or judged.get("sha256")!=m["model"]["source_sha256"]
            or promotion.get("robot")!=m["robot"]["name"]):
        raise Refused("bad_evidence","The promotion record is for another policy.")
    # A baseline was never compared with anything, so it may only be the first version on a receiver.
    if promotion.get("how")!="promoted" and not (promotion.get("how")=="installed" and m["previous"] is None):
        raise Refused("not_promoted")


def _differs(a, b):
    return ", ".join(f"{k}: {a[k]} against {b[k]}" if k!="code" else "control code" for k in a if a[k]!=b[k])+"."
