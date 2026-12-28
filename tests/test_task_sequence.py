"""Every order of events the step runner can meet, against a small stand-in room that knows the truth."""
import copy
import itertools
import json

import pytest

from pipeline.training import task_plan, task_sequence as S

TASK = "put the cup on the book, then put the lemon beside it, then move the sponge to the left"
SLOT = .3


class Killed(BaseException):
    """The process died. Nothing after this line of the runner ever ran."""


class Room:
    """Objects sit in named places. The runner sees only what observe and holds say."""
    id = dict(id="test",revision="r1")

    def __init__(self, *names):
        self.at = {n:("counter",i) for i,n in enumerate(names or ("cup","book","lemon","sponge","apple"))}
        self.held = None
        self.log = []           # (step id, did its condition already hold when the arm set off)
        self.kill = None        # (which act, point inside it)
        self.faults = {}        # which act -> failure code
        self.unready = {}       # name -> status
        self.commands = 0
        self.looks = 0
        self.before_look = {}
        self.no_way = {}

    # The runner's interface
    room = property(lambda self:self.id)
    provenance = {"policy":"test"}

    def hand_empty(self):
        return self.held is None

    def observe(self, names, known):
        self.looks += 1
        self.before_look.get(self.looks,lambda:None)()
        out = {}
        for name in names:
            status = self.unready.get(name) or ("seen" if name in self.at else "absent")
            out[name] = dict(status=status)
            if status=="seen":
                out[name].update(position=[self.x(name),self.y(name),0.],support=0.,size=0,points=[],view=[])
        return S.Seen(float(self.looks),out)

    def x(self, name):
        kind,where = self.at[name]
        return {"counter":0.,"on":1.,"beside":2.,"left":0.}[kind]

    def y(self, name):
        kind,where = self.at[name]
        return where*SLOT if kind=="counter" else where*SLOT+.5 if kind=="left" else 0.

    def preflight(self, plan, seen, done):
        for step in plan.steps:
            if step.id not in done and step.id in self.no_way:
                return self.no_way[step.id],"No."
        return None

    def true(self, step):
        kind,where = self.at.get(step.target,(None,None))
        to = step.to
        if to is None:
            return self.held==step.target
        return kind=="left" if to.relation=="direction" else (kind,where)==(to.relation,to.reference)

    def holds(self, step, seen, start, doubt=0.):
        self.doubts = getattr(self,"doubts",[])+[(step.id,doubt)]
        if step.target not in self.at and self.held!=step.target:
            return None
        return self.true(step)

    def changed(self, step, seen, shape):
        return self.tipped

    tipped = 0.

    def act(self, step, seen):
        n = len(self.log)
        self.log.append((step.id,self.true(step)))
        point = self.kill[1] if self.kill and self.kill[0]==n else None
        if point=="before":
            raise Killed
        self.commands += 10
        if point=="approach":
            raise Killed
        code = self.faults.pop(n,None)
        if code is not None:
            return S.Outcome(False,code,"It failed.",10)
        back = self.at.pop(step.target)
        self.held = step.target
        if point=="holding":
            raise Killed
        if step.to is None:
            return S.Outcome(True,None,None,10)
        self.held = None
        if step.to.relation=="direction":
            self.at[step.target] = ("left",back[1] if back[0]=="counter" else 0)
        else:
            self.at[step.target] = (step.to.relation,step.to.reference)
        if point=="placed":
            raise Killed
        return S.Outcome(True,None,None,10)

    def park(self):
        self.commands += 1
        return S.Outcome(True,None,None,1)


def finished(room, text=TASK):
    return all(room.true(s) for s in task_plan.parse(text).steps)


def never_blind(room):
    """No move was ever started for a step whose condition was already true."""
    assert not [entry for entry in room.log if entry[1]]


def drive(room, path, text=TASK):
    try:
        return S.start(text,room,path).go()
    except Killed:
        return None


def test_a_clean_run_verifies_every_step_in_order(tmp_path):
    room = Room()
    final = drive(room,tmp_path/"c.json")
    assert final["status"]=="done" and [s["state"] for s in final["steps"]]==["verified"]*3
    assert [i for i,_ in room.log]==[1,2,3] and finished(room)
    assert final["commands"]==room.commands


CHANGES = {
    "nothing":lambda room:None,
    "target taken away":lambda room:room.at.pop("lemon",None),
    "copy of the target":lambda room:room.unready.update(lemon="ambiguous"),
    "finished step undone":lambda room:room.at.update(cup=("counter",9)) if "cup" in room.at else None,
    "destination moved":lambda room:room.at.update(book=("counter",7)),
    "last object gone":lambda room:room.at.pop("sponge",None),
}


@pytest.mark.parametrize("act,point,change",list(itertools.product(range(3),("before","approach","holding","placed"),CHANGES)))
def test_a_run_killed_anywhere_is_checked_before_it_continues(tmp_path, act, point, change):
    path,room = tmp_path/"c.json",Room()
    room.kill = act,point
    assert drive(room,path) is None
    saved = S.load(path)
    assert saved["steps"][act]["state"]=="running", "the attempt was not on record before the arm moved"
    was = [room.true(s) for s in task_plan.parse(TASK).steps]
    CHANGES[change](room)
    room.kill = None
    moved = len(room.log)
    final = S.resume(path,room).go()
    never_blind(room)
    now = [room.true(s) for s in task_plan.parse(TASK).steps]
    broken = [i for i in range(act) if was[i] and not now[i]]
    if point=="holding":
        assert final["stop"]["code"]=="hand_not_empty" and len(room.log)==moved
    elif change=="finished step undone" and act>0:
        assert final["stop"]["code"]=="completed_step_undone" and len(room.log)==moved
    if final["status"]=="done":
        assert finished(room)
        repeated = [i for i,_ in room.log[moved:]]
        assert len(repeated)==len(set(repeated)) and not set(repeated)&{i+1 for i in range(act)}
    else:
        assert final["status"]=="stopped" and final["stop"]["code"] in S.STOPS
        with pytest.raises(ValueError):
            S.save_skill(tmp_path/"skills.json",final,[final]*3)
    assert not (final["status"]=="done" and broken)


def test_killed_after_the_object_was_put_down_finishes_without_moving_it_again(tmp_path):
    room = Room()
    room.kill = 0,"placed"
    drive(room,tmp_path/"c.json")
    room.kill = None
    final = S.resume(tmp_path/"c.json",room).go()
    assert final["status"]=="done" and [i for i,_ in room.log]==[1,2,3]


def test_killed_over_and_over_still_never_repeats_a_finished_step(tmp_path):
    for points in itertools.product(("before","approach","placed"),repeat=3):
        room,path = Room(),tmp_path/"c.json"
        room.kill = 0,points[0]
        assert drive(room,path) is None
        final = None
        for n,point in enumerate(points[1:],1):
            room.kill = n,point
            try:
                final = S.resume(path,room).go()
                break
            except Killed:
                final = None
        room.kill = None
        if final is None:
            final = S.resume(path,room).go()
        never_blind(room)
        assert final["status"]=="done" and finished(room) or final["stop"]["code"]=="replan_limit"


@pytest.mark.parametrize("status,code",[("absent","absent"),("ambiguous","ambiguous")])
@pytest.mark.parametrize("name",["cup","book","lemon","sponge"])
def test_an_unresolved_request_sends_nothing(tmp_path, status, code, name):
    room = Room()
    room.unready[name] = status
    run = S.start(TASK,room,tmp_path/"c.json")
    assert run.status=="refused" and run.record["stop"]["code"]==code
    final = run.go()
    assert final["commands"]==room.commands==0 and not room.log


def test_every_step_is_checked_before_the_first_one_moves(tmp_path):
    for step in (1,2,3):
        for code in ("no_space","no_grasp","unreachable"):
            room = Room()
            room.no_way = {step:code}
            final = drive(room,tmp_path/"c.json")
            assert final["status"]=="refused" and final["stop"]["code"]==code and room.commands==0


def test_two_names_for_one_object_ask_instead_of_moving(tmp_path):
    room = Room("cup","mug","book")
    room.at["mug"] = room.at["cup"]
    final = drive(room,tmp_path/"c.json","put the cup on the book, then move the mug to the left")
    assert final["stop"]["code"]=="same_object" and room.commands==0


@pytest.mark.parametrize("code",sorted(S.NEVER_RESUMED))
@pytest.mark.parametrize("act",range(3))
def test_unsafe_contact_and_camera_faults_end_the_task_for_good(tmp_path, code, act):
    room,path = Room(),tmp_path/"c.json"
    room.faults[act] = code
    final = drive(room,path)
    assert final["status"]=="stopped" and final["stop"]["code"]==code and len(room.log)==act+1
    with pytest.raises(S.CheckpointError) as caught:
        S.resume(path,room)
    assert caught.value.code=="checkpoint_final" and len(room.log)==act+1


def test_a_snag_cannot_be_reopened_by_an_approved_rollback(tmp_path):
    room,path = Room(),tmp_path/"c.json"
    room.provenance = {"policy":4,"grasp_model":"weights"}
    room.faults[0] = "release_uncertain"
    drive(room,path)
    before,commands = path.read_bytes(),room.commands
    assert S.load(path)["schema"]==2  # the version 3 reader rejects anything except schema 1
    room.provenance = {"policy":3,"grasp_model":"weights"}
    with pytest.raises(S.CheckpointError) as caught:
        S.resume(path,room,accept_policy="weights",operator="Sam",approved=("weights",))
    assert caught.value.code=="checkpoint_final"
    assert room.commands==commands and path.read_bytes()==before


@pytest.mark.parametrize("code",sorted(S.RETRY))
def test_replanning_is_bounded(tmp_path, code):
    room = Room()
    room.faults = {i:code for i in range(50)}
    final = drive(room,tmp_path/"c.json")
    assert final["stop"]["code"]=="replan_limit" and len(room.log)==1+S.STEP_REPLANS
    room = Room()
    room.faults = {0:code,1:code,3:code,5:code}     # step 1 twice, step 2 once, step 3 once: one more than the task allows
    final = drive(room,tmp_path/"d.json")
    assert final["stop"]["code"]=="replan_limit" and final["replans"]==S.TASK_REPLANS
    never_blind(room)


def test_a_failure_that_left_the_object_in_place_is_not_retried_when_it_already_holds(tmp_path):
    """The policy can report a failure although the object arrived. The camera decides, not the failure code."""
    room = Room()
    real = room.act
    def act(step, seen):
        out = real(step,seen)
        return S.Outcome(False,"placement_unverified","Not seen.",10) if len(room.log)==1 else out
    room.act = act
    final = drive(room,tmp_path/"c.json")
    never_blind(room)
    assert final["status"]=="done" and [i for i,_ in room.log]==[1,2,3]


def test_a_retry_needs_a_fresh_clear_look(tmp_path):
    for status in ("absent","ambiguous"):
        room = Room()
        room.faults[0] = "slipped"
        real = room.act
        def act(step, seen, room=room, real=real):
            out = real(step,seen)
            room.unready["cup"] = status
            return out
        room.act = act
        final = drive(room,tmp_path/"c.json")
        assert final["status"]=="stopped" and len(room.log)==1


def test_a_policy_that_says_done_is_not_believed(tmp_path):
    room = Room()
    room.act = lambda step,seen:(room.log.append((step.id,False)),S.Outcome(True,None,None,10))[1]
    final = drive(room,tmp_path/"c.json")
    assert final["status"]=="stopped" and final["steps"][0]["state"]!="verified"
    assert final["steps"][0]["failures"]==["not_complete"]*(1+S.STEP_REPLANS)
    assert len(room.log)==1+S.STEP_REPLANS


def test_something_undone_while_the_run_goes_on_stops_it(tmp_path):
    room = Room()
    real = room.act
    def act(step, seen):
        out = real(step,seen)
        if step.id==2:
            room.at["cup"] = ("counter",9)
        return out
    room.act = act
    final = drive(room,tmp_path/"c.json")
    assert final["stop"]["code"]=="completed_step_undone" and [i for i,_ in room.log]==[1,2]


def test_stopping_by_hand_can_be_resumed(tmp_path):
    room,path = Room(),tmp_path/"c.json"
    calls = iter([True]*3+[False]*99)
    final = S.start(TASK,room,path).go(check=lambda:next(calls))
    assert final["status"]=="interrupted"
    final = S.resume(path,room).go()
    never_blind(room)
    assert final["status"]=="done"


def test_a_damaged_or_foreign_checkpoint_is_refused_before_looking(tmp_path):
    room,path = Room(),tmp_path/"c.json"
    room.kill = 1,"before"
    drive(room,path)
    good = path.read_text()
    looks = room.looks

    def code(text, other=None):
        path.write_text(text)
        with pytest.raises(S.CheckpointError) as caught:
            S.resume(path,other or room)
        assert room.looks==looks
        return caught.value.code
    assert code(good[:-40])=="checkpoint_corrupt"
    assert code(good.replace('"tries": 1','"tries": 0',1))=="checkpoint_corrupt"
    assert code("[]")=="checkpoint_corrupt"
    record = json.loads(good)
    record["schema"] = 99
    assert code(json.dumps(S.seal(record)))=="checkpoint_schema"
    other = copy.copy(room)
    other.id = dict(id="test",revision="r2")
    assert code(good,other)=="checkpoint_room"
    other = copy.copy(room)
    other.provenance = {"policy":"new"}
    assert code(good,other)=="checkpoint_provenance"
    record = json.loads(good)
    record["plan"][2]["target"] = "apple"         # resealed, but no longer what the person asked for
    assert code(json.dumps(S.seal(record)))=="checkpoint_corrupt"


def _handed_over(tmp_path, **changes):
    """A task whose first step was verified by one policy, and the same room with another policy installed."""
    room,path = Room(),tmp_path/"c.json"
    room.provenance = {"policy":1,"grasp_model":"new-weights","selector":"s"}
    room.kill = 2,"before"
    drive(room,path)
    other = copy.copy(room)
    other.kill,other.provenance = None,{"policy":1,"grasp_model":"old-weights","selector":"s",**changes}
    return other,path


def test_another_policy_continues_only_if_named_by_an_operator_and_approved(tmp_path):
    room,path = _handed_over(tmp_path)
    looks,before = room.looks,path.read_text()
    named = dict(accept_policy="old-weights",operator="Sam",approved=("old-weights",))
    for wrong,code in ((dict(),"checkpoint_provenance"),(dict(named,operator=" "),"checkpoint_policy"),
                       (dict(named,operator=None),"checkpoint_policy"),(dict(named,approved=()),"checkpoint_policy"),
                       (dict(named,accept_policy="new-weights",approved=("new-weights",)),"checkpoint_policy")):
        with pytest.raises(S.CheckpointError) as caught:
            S.resume(path,room,**wrong)
        assert caught.value.code==code and room.looks==looks and path.read_text()==before
    changed,path_2 = _handed_over(tmp_path/"b",selector="other")
    with pytest.raises(S.CheckpointError) as caught:
        S.resume(path_2,changed,**named)
    assert caught.value.code=="checkpoint_provenance", "only the policy may differ"
    done = [i for i,_ in room.log]
    final = S.resume(path,room,**named).go()
    assert final["status"]=="done" and room.looks>looks
    assert 1 not in [i for i,_ in room.log][len(done):], "the finished step is looked at, not repeated"
    assert final["policy_changes"][0]["operator"]=="Sam" and final["policy_changes"][0]["after"]["grasp_model"]=="old-weights"
    with pytest.raises(ValueError):
        S.save_skill(tmp_path/"skills.json",final,[final]*3)


def test_another_policy_does_not_continue_past_a_step_that_was_undone(tmp_path):
    room,path = _handed_over(tmp_path)
    room.at["cup"] = ("counter",0)
    moves = len(room.log)
    final = S.resume(path,room,accept_policy="old-weights",operator="Sam",approved=("old-weights",)).go()
    assert final["stop"]["code"]=="completed_step_undone" and len(room.log)==moves


def test_only_a_whole_verified_sequence_with_three_new_starts_is_saved(tmp_path):
    library = tmp_path/"skills.json"
    done = drive(Room(),tmp_path/"a.json")
    room = Room()
    room.faults[2] = "target_lost"
    partial = drive(room,tmp_path/"b.json")
    for final,held in ((partial,[done]*3),(done,[done]*2),(done,[done,done,partial]),(done,[])):
        with pytest.raises(ValueError):
            S.save_skill(library,final,held)
        assert not library.exists()
    S.save_skill(library,done,[done]*3)
    assert S.load_skill(library,TASK,Room())["text"]==TASK
    assert S.load_skill(library,"put the cup on the book",Room()) is None
    changed = Room()
    changed.provenance = {"policy":"new"}
    assert S.load_skill(library,TASK,changed) is None


def test_a_step_that_already_holds_is_not_moved(tmp_path):
    room = Room()
    room.at["cup"] = ("on","book")
    final = drive(room,tmp_path/"c.json")
    assert final["status"]=="done" and [i for i,_ in room.log]==[2,3] and final["steps"][0]["commands"]==0


@pytest.mark.parametrize("text",[
    "put the cup on the book, then move the cup to the left",
    "put the cup on the book, then pick up the cup",
    "put the lemon beside the cup, then move the cup to the left, then put the sponge beside the cup",
    "move the cup to the left, then put the cup on the book"])
def test_a_later_step_may_undo_an_earlier_one_on_purpose(tmp_path, text):
    steps = len(task_plan.parse(text).steps)
    assert drive(Room(),tmp_path/"c.json",text)["status"]=="done"
    for act,point in itertools.product(range(steps),("before","approach","placed")):
        if point=="placed" and "pick up" in text and act==1:
            continue
        room = Room()
        room.kill = act,point
        assert drive(room,tmp_path/"c.json",text) is None
        room.kill = None
        final = S.resume(tmp_path/"c.json",room).go()
        never_blind(room)
        assert final["status"]=="done",(act,point,final["stop"])


@pytest.mark.parametrize("look",range(1,8))
def test_a_camera_fault_during_any_look_ends_the_task(tmp_path, look):
    room,path = Room(),tmp_path/"c.json"
    def fail():
        raise S.Fault("stale_observation","The picture is old.")
    room.before_look[look] = fail
    final = drive(room,path)
    moved = len(room.log)
    if room.looks<look:
        assert final["status"]=="done"
        return
    assert final["stop"]["code"]=="stale_observation" and room.looks==look
    assert look>1 or room.commands==0
    with pytest.raises(S.CheckpointError):
        S.resume(path,room)
    assert len(room.log)==moved


def test_a_short_summary_says_what_is_left(tmp_path):
    room = Room()
    room.kill = 1,"before"
    drive(room,tmp_path/"c.json")
    out = S.brief(S.load(tmp_path/"c.json"))
    assert out["next"]==2 and [s["verified"] for s in out["steps"]]==[True,False,False] and out["scene_revision"]=="r1"
    assert S.brief(drive(Room(),tmp_path/"d.json"))["next"] is None


def test_a_second_push_of_the_hand_ends_the_task_with_its_reason(tmp_path):
    """The policy gives up when its hand keeps pushing the object away. A new try could push it into what stands beside it."""
    room = Room()
    def act(step, seen):
        room.log.append(step.id)
        return S.Outcome(False,"knocked","The hand pushed the object instead of closing around it.",10)
    room.act = act
    final = S.start("move the cup to the left, then move the sponge forward",room,tmp_path/"a.json").go()
    assert final["status"]=="stopped" and len(room.log)==1 and final["replans"]==0
    assert final["stop"]["code"]=="knocked" and final["stop"]["reason"].startswith("The hand pushed the object")


def test_a_doubtful_move_after_a_failure_is_neither_done_nor_repeated(tmp_path):
    """A push failed and tipped the fish over. The camera saw 10 cm where it had moved 7."""
    for clear,ending in ((False,"stopped"),(True,"done")):
        room,path = Room(),tmp_path/f"{clear}.json"
        acted,looked = room.act,room.holds
        def act(step, seen):
            acted(step,seen)
            return S.Outcome(False,"loose","It turned.",10)
        room.act = act
        room.holds = lambda step,seen,start,doubt=0.:looked(step,seen,start,doubt) and (clear or not doubt)
        final = S.start("push the cup to the left",room,path).go()
        assert final["status"]==ending and len(room.log)==1, final["stop"]
        if not clear:
            assert final["stop"]["code"]=="not_confirmed"
            with pytest.raises(S.CheckpointError) as caught:       # a restart does not turn it into a success either
                S.resume(path,Room())
            assert caught.value.code=="checkpoint_final"


@pytest.mark.parametrize("arm",["reports success","reports a failure"])
def test_a_changed_shape_is_done_only_beyond_what_tipping_can_look_like(tmp_path, arm):
    for far,ending in ((.11,"stopped"),(.19,"done")):       # .08 is a move, and tipping over could look like .10 more
        room = Room()
        act,looked = room.act,room.holds
        def tip(step, seen):
            room.tipped = .10
            out = act(step,seen)
            return out if arm=="reports success" else S.Outcome(False,"placement_unverified","It rocked.",10)
        room.act = tip
        room.holds = lambda step,seen,start,doubt=0.:looked(step,seen,start,doubt) and far>=.08+doubt
        final = S.start("push the cup to the left",room,tmp_path/f"{far}.json").go()
        assert final["status"]==ending and len(room.log)==1, final["stop"]
        assert ending=="done" or final["stop"]["code"]=="not_confirmed"


def test_a_changed_object_that_did_not_arrive_is_not_moved_again(tmp_path):
    room = Room()
    act = room.act
    def tip(step, seen):
        act(step,seen)
        room.at[step.target] = ("counter",0)
        room.tipped = .10
        return S.Outcome(False,"loose","It turned.",10)
    room.act = tip
    final = S.start("push the cup to the left",room,tmp_path/"c.json").go()
    assert final["stop"]["code"]=="not_confirmed" and len(room.log)==1


def test_a_push_cut_short_counts_as_a_failed_try(tmp_path):
    """The process ends after the motion and before its result is written. The checkpoint holds no failure."""
    for clear,ending in ((False,"stopped"),(True,"done")):
        room,path = Room(),tmp_path/f"{clear}.json"
        room.kill = (0,"placed")
        looked = room.holds
        with pytest.raises(Killed):
            S.start("push the cup to the left",room,path).go()
        assert S.load(path)["steps"][0]["failures"]==[]
        room.kill = None
        room.holds = lambda step,seen,start,doubt=0.:looked(step,seen,start,doubt) and (clear or not doubt)
        final = S.resume(path,room).go()
        assert final["status"]==ending and len(room.log)==1, final["stop"]
