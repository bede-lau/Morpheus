"""Every fault that is injected into the receiver, with the answer it must give. The table in the docs is made from this run.

    python -m tests.bundle_faults            check the table in docs/POLICY_BUNDLES.md
    python -m tests.bundle_faults --write    replace it with what the code does now
"""
import argparse
import copy
from pathlib import Path
import sys
import tempfile

import numpy as np

from pipeline.training import policy_bundle as B
from pipeline.training.bundle_store import Lock
from tests.bundle_fixtures import DAY, NOW, bundle, digest, profile, remanifest, rezip
from tests.receiver_world import World

DOC = Path(__file__).resolve().parents[1]/"docs/POLICY_BUNDLES.md"
START,END = "<!-- fault matrix: made by python -m tests.bundle_faults --write -->","<!-- end of fault matrix -->"
CASES = []




class Bench:
    """A receiver with version 1 active, and what is needed to offer it version 2."""
    def __init__(self, facts):
        self.facts = facts
        self.robot = facts["robot"]["name"]
        self.other = "so101" if self.robot=="g1" else "g1"
        self.world = World(facts=facts)
        self.v1 = self.make(1)
        self.one = self.world.install(self.v1)
        self.v2 = self.make(2,self.v1)
        self.two = digest(self.v2)

    def make(self, version, previous=None, **options):
        return bundle(self.robot,version,previous,facts=options.pop("facts",self.facts),**options)

    def offer(self, data):
        """Deliver, verify and activate. The refusal must come before activation."""
        sha = self.world.deliver(data)
        self.world.receiver.verify(sha)
        self.world.receiver.activate(sha,"Ada")

    def changed(self, **sections):
        """A version 2 whose facts differ from the receiver's in one place."""
        facts = copy.deepcopy(self.facts)
        for section,change in sections.items():
            change(facts[section])
        self.offer(self.make(2,self.v1,facts=facts))


GROUPS = {"file":"Refused before activation: the file","fit":"Refused before activation: compatibility, order and evidence",
          "transfer":"Transfer","stop":"Stops while commands are on","operator":"Refused by the arming step"}

# The file -----------------------------------------------------------------------
FILE = {
    ("One byte changed on the way","corrupt"):lambda b:b.world.receiver.verify(_send(b,b.v2,b.v2[:500]+b"\0"+b.v2[501:])),
    ("Not a zip file","not_a_bundle"):lambda b:b.offer(b"PK"+b"\0"*300),
    ("Path outside the bundle (../../evil)","unsafe_path"):lambda b:b.offer(rezip(b.v2,lambda r:r+[("../../evil",b"x")])),
    ("Python file added","unsafe_path"):lambda b:b.offer(rezip(b.v2,lambda r:r+[("policy.py",b"x")])),
    ("Same file twice","duplicate_entry"):lambda b:b.offer(_quiet(lambda:rezip(b.v2,lambda r:r+[r[1]]))),
    ("Compressed","compressed"):lambda b:b.offer(_deflated(b.v2)),
    ("Record over 1 MB","too_large"):lambda b:b.offer(rezip(b.v2,lambda r:[(n,b" "*1_000_001 if n==B.SCENE else d) for n,d in r])),
    ("Weights left out","missing_file"):lambda b:b.offer(rezip(b.v2,lambda r:[x for x in r if x[0]!=B.WEIGHTS])),
    ("Weights swapped, manifest unchanged","file_digest"):lambda b:b.offer(rezip(b.v2,lambda r:[
        (n,B.tensors_to_bytes({"w":np.zeros(1,np.float32)}) if n==B.WEIGHTS else d) for n,d in r])),
    ("Scene record changed, manifest unchanged","file_digest"):lambda b:b.offer(rezip(b.v2,lambda r:[
        (n,d.replace(b"calibrated-room",b"calibrated-r00m") if n==B.SCENE else d) for n,d in r])),
    ("Unknown key in the manifest","bad_manifest"):lambda b:b.offer(remanifest(b.v2,lambda m:B.canonical(dict(m,run="x")))),
    ("Marked as not for simulation","bad_manifest"):lambda b:b.offer(remanifest(b.v2,lambda m:B.canonical(dict(m,simulation_only=False)))),
    ("Pickle in place of the weights","bad_weights"):lambda b:b.offer(b.make(2,b.v1,weights=b"\x80\x04cos\nsystem\n.")),
    ("Weight that is not a number","bad_weights"):lambda b:b.offer(b.make(2,b.v1,weights=B.tensors_to_bytes({"w":np.array([np.nan],np.float32)}))),
}
FIT = {
    ("Bundle for the other robot","wrong_robot"):lambda b:b.offer(bundle(b.other,2,b.v1,facts=profile(b.other))),
    ("Two joints swapped","joint_mismatch"):lambda b:b.changed(robot=lambda r:r["joints"].insert(0,r["joints"].pop(1))),
    ("Joint in degrees-sized limits","joint_mismatch"):lambda b:b.changed(robot=lambda r:r["joints"][0].update(low=-110.,high=110.)),
    ("Joint in the other unit","joint_mismatch"):lambda b:b.changed(robot=lambda r:r["joints"][0].update(
        unit="rad" if r["joints"][0]["unit"]=="m" else "m")),
    ("Other hand geometry","rig_mismatch"):lambda b:b.changed(robot=lambda r:r.update(rig="0"*64)),
    ("Setpoints at 50 Hz","control_mismatch"):lambda b:b.changed(control=lambda c:c.update(rate_hz=50)),
    ("Longer heartbeat limit","control_mismatch"):lambda b:b.changed(control=lambda c:c.update(heartbeat_timeout_s=2.)),
    ("Other MuJoCo version","runtime_mismatch"):lambda b:b.changed(runtime=lambda r:r.update(mujoco="3.17.0")),
    ("Other control code","runtime_mismatch"):lambda b:b.changed(runtime=lambda r:r.update(code="0"*64)),
    ("Other station","task_unsupported"):lambda b:b.changed(task=lambda t:t.update(station="workshop")),
    ("Task the receiver does not know","task_unsupported"):lambda b:b.changed(task=lambda t:t.update(kinds=["pour"])),
    ("Camera 4 mm and 0.4° off","accepted"):lambda b:_camera(b,.004,.4),
    ("Camera 6 mm off","camera_mismatch"):lambda b:_camera(b,.006,0.),
    ("Camera 0.6° off","camera_mismatch"):lambda b:_camera(b,0.,.6),
    ("Focal length 1% off","camera_mismatch"):lambda b:b.changed(camera=lambda c:c.update(fx=c["fx"]*1.01)),
    ("Room changed","scene_mismatch"):lambda b:b.changed(scene=lambda s:s.update(revision="0"*64)),
    ("Same version number again","stale_version"):lambda b:b.offer(b.make(1,b.v1)),
    ("Evidence expired","expired"):lambda b:b.offer(b.make(2,b.v1,change=lambda m:m.update(created=NOW-9*DAY,expires=NOW-DAY))),
    ("Made in the future","not_yet_valid"):lambda b:b.offer(b.make(2,b.v1,change=lambda m:m.update(created=NOW+DAY))),
    ("Replaces a version that is not active","previous_mismatch"):lambda b:b.offer(b.make(3,b.v2)),
    ("Rolled back here before","rejected_version"):lambda b:(b.offer(b.v2),b.world.receiver.rollback(b.two,"Ada","x"),b.offer(b.v2)),
    ("Stand-in evidence on a normal receiver","standin_evidence"):lambda b:(setattr(b.world.receiver,"allow_standins",False),b.offer(b.v2)),
    ("Promotion record of other weights","bad_evidence"):lambda b:b.offer(b.make(2,b.v1,promotion=dict(weights=dict(sha256="0"*64)))),
    ("Scene record of another room","bad_evidence"):lambda b:b.offer(b.make(2,b.v1,scene=dict(digest="0"*64))),
    ("Policy judged and not promoted","not_promoted"):lambda b:b.offer(b.make(2,b.v1,promotion=dict(how="rejected"))),
    ("Untested baseline offered as an update","not_promoted"):lambda b:b.offer(b.make(2,b.v1,promotion=dict(how="installed"))),
    ("Policy answers differently here","probe_failed"):lambda b:(setattr(b.world.receiver,"probe",_wrong),b.offer(b.v2)),
}
TRANSFER = {
    ("Interrupted, then verified","incomplete"):lambda b:(_part(b),b.world.receiver.verify(b.two)),
    ("Interrupted by process death, then continued","accepted"):lambda b:(_part(b),b.world.start(),b.offer(b.v2)),
    ("A piece is missing","out_of_order"):lambda b:(b.world.receiver.begin(b.two,len(b.v2)),b.world.receiver.chunk(b.two,10,b"x")),
    ("Piece without a transfer","no_transfer"):lambda b:b.world.receiver.chunk(b.two,0,b"x"),
    ("More bytes than announced","too_large"):lambda b:(b.world.receiver.begin(b.two,10),b.world.receiver.chunk(b.two,0,b.v2[:11])),
    ("Announced as 65 MB","too_large"):lambda b:b.world.receiver.begin(b.two,65_000_000),
    ("Every message delivered twice","accepted"):lambda b:_twice(b),
    ("Disk full","storage"):lambda b:(setattr(b.world.files,"fail",True),b.offer(b.v2)),
    ("Activation of a file that never arrived","not_installed"):lambda b:b.world.receiver.activate(b.two,"Ada"),
    ("Second receiver on the same store","receiver_running"):lambda b:_second(),
}
STOP = {
    ("Heartbeat lost","heartbeat_lost"):lambda b:[b.world.tick(beat=False) for _ in range(4)],
    ("Same heartbeat repeated","heartbeat_lost"):lambda b:[(b.world.tick(beat=False),b.world.receiver.heartbeat(b.world.session,b.world.beat))
                                                          for _ in range(4)],
    ("Frames stop","sensor_stale"):lambda b:[b.world.tick(frame=False) for _ in range(2)],
    ("Frame 30 ms late","sensor_stale"):lambda b:b.world.tick(late=.03),
    ("Frame repeated","sensor_stale"):lambda b:b.world.receiver.observe(b.world.session,b.world.t),
    ("Frame from the future","sensor_invalid"):lambda b:b.world.receiver.observe(b.world.session,b.world.t+1),
    ("Frame fails the camera check","sensor_invalid"):lambda b:b.world.receiver.observe(b.world.session,b.world.t+.05,False),
    ("Emergency stop","emergency_stop"):lambda b:b.world.receiver.emergency_stop(True),
    ("Connection lost","link_lost"):lambda b:b.world.receiver.disconnect(),
    ("Reconnected","new_session"):lambda b:(b.world.receiver.disconnect(),b.world.connect()),
    ("Reconnected, old arming message repeated","new_session"):lambda b:(b.world.connect(),_ignored(b.world.receiver.arm,*b.armed)),
    ("Process killed and restarted","started"):lambda b:b.world.start(),
    ("Command beyond a joint limit","limit"):lambda b:_ignored(b.world.command,_beyond(b)),
    ("Command that jumps","limit"):lambda b:_ignored(b.world.command,_jump(b)),
    ("Command that is not a number","limit"):lambda b:_ignored(b.world.command,[float("nan")]*len(b.facts["robot"]["joints"])),
    ("Clock goes backwards","clock"):lambda b:setattr(b.world,"t",b.world.t-1),
    ("Operator turns commands off","operator"):lambda b:b.world.receiver.disarm("Ada"),
    ("Rolled back while moving","rolled_back"):lambda b:b.world.receiver.rollback(b.two,"Ada","x"),
    ("Emergency stop with a full disk","emergency_stop"):lambda b:(setattr(b.world.files,"fail",True),b.world.receiver.emergency_stop(True)),
}
OPERATOR = {
    ("New version while armed","armed"):lambda b:(b.world.arm(),b.offer(b.v2)),
    ("Command before arming","not_armed"):lambda b:b.world.command(),
    ("Nothing installed","nothing_active"):lambda b:World(facts=b.facts).arm(),
    ("Emergency stop still pressed","emergency_stop"):lambda b:(b.world.connect(),b.world.receiver.emergency_stop(True),b.world.arm()),
    ("No heartbeat","no_heartbeat"):lambda b:_prepare(b,beat=False),
    ("Two new frames instead of three","no_fresh_frames"):lambda b:_prepare(b,frames=2),
    ("Message from an earlier connection","old_session"):lambda b:(b.world.connect(),b.world.receiver.heartbeat("old",1)),
    ("Arming code used twice","wrong_code"):lambda b:_again(b),
    ("Code for another version","wrong_version"):lambda b:_other_version(b),
    ("No operator named","no_operator"):lambda b:b.world.receiver.rollback(b.one,"","x"),
    ("Rollback without an earlier version","no_previous"):lambda b:b.world.receiver.rollback(b.one,"Ada","x"),
    ("Command delivered twice","duplicate_command"):lambda b:(b.world.arm(),b.world.command(number=1),b.world.tick(),b.world.command(number=1)),
    ("Checkpoint left, no decision","checkpoint_decision"):lambda b:(_checkpoint(b),b.world.arm()),
    ("Checkpoint of another room","checkpoint_mismatch"):lambda b:_checkpoint(b,scene_revision="0"*64),
    ("Finished step not seen again","checkpoint_unconfirmed"):lambda b:(_checkpoint(b),b.world.arm("resume",{})),
    ("Active file damaged on the disk","corrupt"):lambda b:(_damage(b),b.world.arm()),
}


def _send(b, data, sent):
    sha = digest(data)
    b.world.receiver.begin(sha,len(data))
    b.world.receiver.chunk(sha,0,sent)
    return sha


def _quiet(action):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return action()


def _deflated(data):
    import io
    import zipfile
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as old,zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            new.writestr(name,old.read(name))
    return out.getvalue()


def _camera(b, meters, degrees):
    def move(camera):
        pose = np.reshape(camera["T_base_camera"],(4,4))
        a = np.radians(degrees)
        turn = np.array(((np.cos(a),-np.sin(a),0),(np.sin(a),np.cos(a),0),(0,0,1)))
        pose[:3,:3] = turn@pose[:3,:3]
        pose[0,3] += meters
        camera["T_base_camera"] = pose.ravel().tolist()
    b.changed(camera=move)


def _wrong(bundle):
    raise B.Refused("probe_failed")


def _part(b):
    b.world.receiver.begin(b.two,len(b.v2))
    b.world.receiver.chunk(b.two,0,b.v2[:1000])


def _twice(b):
    r = b.world.receiver
    for _ in range(2):
        r.begin(b.two,len(b.v2))
    for start in range(0,len(b.v2),1000):
        for _ in range(2):
            r.chunk(b.two,start,b.v2[start:start+1000])
    for _ in range(2):
        r.verify(b.two)
    for _ in range(2):
        r.activate(b.two,"Ada")


def _second():
    with tempfile.TemporaryDirectory() as folder:
        first = Lock(folder)
        try:
            Lock(folder)
        finally:
            first.release()


def _ignored(action, *args):
    try:
        action(*args)
    except B.Refused:
        return
    raise AssertionError("it was not refused")


def _beyond(b):
    return [j["high"]+.01 for j in b.facts["robot"]["joints"]]


def _jump(b):
    return [j["high"]*.9 for j in b.facts["robot"]["joints"]]


def _prepare(b, *, frames=3, beat=True):
    b.world.connect()
    for _ in range(frames):
        b.world.tick(beat=beat)
    b.world.receiver.prepare(b.world.session)


def _again(b):
    w = b.world
    offer = w.arm()
    w.receiver.disarm()
    for _ in range(3):
        w.tick()
    w.receiver.arm(w.session,offer["code"],offer["sha256"],"Ada")


def _other_version(b):
    _prepare(b)
    offer = b.world.receiver.prepare(b.world.session)
    b.world.receiver.arm(b.world.session,offer["code"],b.two,"Ada")


def _checkpoint(b, **changes):
    if b.world.session is None:
        b.world.connect()
    b.world.receiver.checkpoint(b.world.session,dict(dict(
        standin=True,task="Lift",status="interrupted",robot=b.robot,scene_revision=b.facts["scene"]["revision"],next="2",
        steps=[dict(id="1",kind="move",verified=True),dict(id="2",kind="hold",verified=False)]),**changes))


def _damage(b):
    name = f"versions/{b.one}"
    b.world.files.data[name] = b.world.files.data[name][:-1]+b"!"


for _group,_rows in (("file",FILE),("fit",FIT),("transfer",TRANSFER),("stop",STOP),("operator",OPERATOR)):
    for (_title,_expected),_action in _rows.items():
        CASES.append((_group,_title,_expected,_action))


def run(facts):
    """Rows of group, title, expected answer, answer, commands that passed afterwards, active version."""
    rows = []
    for group,title,expected,action in CASES:
        b = Bench(facts)
        if group=="stop":
            b.world.install(b.v2)
            offer = b.world.arm()
            b.armed = b.world.session,offer["code"],offer["sha256"],"Ada"
            assert b.world.command()        # it was moving
        b.world.receiver.tick()
        try:
            action(b)
            b.world.receiver.tick()
            answer = b.world.receiver.reason if group=="stop" else "accepted"
        except B.Refused as exc:
            answer = exc.code
        r,passed = b.world.receiver,0
        if title not in ("New version while armed","Command delivered twice"):      # these two leave a healthy arm running
            for _ in range(20):
                b.world.t += .005
                try:
                    b.world.command()
                    passed += 1
                except B.Refused:
                    pass
        # A new process on the same disk must find the same version, with commands off.
        b.world.files.fail = False
        active = r.store.active["version"]
        b.world.start()
        assert b.world.receiver.store.active["version"]==active and b.world.receiver.state=="DISARMED"
        rows.append((group,title,expected,answer,passed,active))
    return rows


def expected_version(group, title, answer):
    """Version 1 is active at first. Only an accepted bundle, or the stop cases that start with version 2, change that."""
    if group=="stop":
        return 1 if answer=="rolled_back" else 2
    return 2 if answer=="accepted" else 1


def real_facts():
    from pipeline.training.bundle_model import receiver_profile, standin_scene
    return {name:receiver_profile(name,standin_scene()["digest"]) for name in ("g1","so101")}


def table(results):
    names = {"g1":"G1","so101":"SO-101"}
    lines = []
    for group,heading in GROUPS.items():
        lines += ["",f"**{heading}**","","| Fault | Answer | "+" | ".join(f"{names[r]}: commands after, active version" for r in results)+" |",
                  "|---|---|"+"---|"*len(results)]
        for rows in zip(*results.values()):
            if rows[0][0]==group:
                answers = " / ".join(dict.fromkeys(f"`{r[3]}`" for r in rows))
                armed = rows[0][1] in ("New version while armed","Command delivered twice")
                lines.append(f"| {rows[0][1]} | {answers} | "+" | ".join(f"{'still armed' if armed else r[4]}, v{r[5]}" for r in rows)+" |")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    made = table({name:run(facts) for name,facts in real_facts().items()})
    text = DOC.read_text()
    before,rest = text.split(START)
    old,after = rest.split(END)
    if args.write:
        DOC.write_text(before+START+"\n"+made+"\n"+END+after)
    elif old.strip()!=made.strip():
        sys.exit("The table in the docs is out of date. Run python -m tests.bundle_faults --write.")


if __name__=="__main__":
    main()
