"""The simulator side of promotion: hidden scenes, grading, reuse of saved weights and the separate trainer process."""
import json
from pathlib import Path

import pytest

from pipeline.training import promotion as P, promotion_run as R, vision_manipulation as V

SPLIT = json.loads((Path(__file__).resolve().parents[1]/"scripts/promotion-split.json").read_text())


def load(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name.replace("-","_"),Path(__file__).resolve().parents[1]/f"scripts/{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def case(**changes):
    return {**dict(id="65400000-comb",seed=65_400_000,layout="huddle",station="kitchen",track="given",role="unseen",family="comb",
                   categories=["comb","cup","lemon"],request="Pick up the comb"),**changes}


def test_the_committed_split_is_sound_and_large_enough_for_the_rule():
    P.check_split(SPLIT)
    for number in (1,2):
        for stage in P.STAGES:
            roles = [c["role"] for c in P.cases(SPLIT,number,stage)]
            assert roles.count("unseen")>=P.RULE.least_target and roles.count("earlier")>=P.RULE.least_earlier
    assert set(R.FAMILIES)==P.hidden_families(SPLIT)


def test_unseen_families_are_new_to_the_trainer_and_the_catalogue():
    from pipeline.training import semantic_scene, train_grasp
    import inspect
    assert not set(R.FAMILIES) & set(semantic_scene.catalogue())
    assert not [f for f in R.FAMILIES if f'"{f}"' in inspect.getsource(train_grasp)]


@pytest.mark.parametrize("layout",R.LAYOUTS)
@pytest.mark.parametrize("family",R.FAMILIES)
def test_a_hidden_start_is_the_same_every_time_and_different_for_every_seed(family, layout):
    c = case(family=family,categories=[family,"cup","lemon"],layout=layout)
    first = R.start(c)
    assert [i["category"] for i in first]==c["categories"]
    assert R.start_digest(c,first)==R.start_digest(c,R.start(c))!=R.start_digest(c,R.start(dict(c,seed=c["seed"]+1)))
    assert family not in __import__("pipeline.training.semantic_scene",fromlist=["x"]).catalogue()      # nothing is left behind


def test_an_absent_request_names_something_that_is_not_there():
    assert [i["category"] for i in R.start(case(role="absent"))]==["cup","lemon"]


@pytest.mark.parametrize("evidence,steps,code,role,expected",[
    (dict(distractor_contact=False,distractor_max_motion_m=0.,selected_fixture_category="comb"),700,None,"unseen",[]),
    (dict(distractor_contact=True,distractor_max_motion_m=0.,selected_fixture_category="comb"),700,None,"unseen",["neighbour_contact"]),
    (dict(distractor_contact=False,distractor_max_motion_m=.015,selected_fixture_category="comb"),700,None,"unseen",["neighbour_moved"]),
    (dict(distractor_contact=False,distractor_max_motion_m=0.,selected_fixture_category="cup"),700,None,"unseen",["wrong_object"]),
    (dict(distractor_contact=None,distractor_max_motion_m=None),700,None,"unseen",["unverified_motion"]),
    (None,700,"blind","unseen",["unverified_motion"]),
    (None,0,"no_proposal","unseen",[]),
    (None,0,"absent","absent",[]),
    (dict(distractor_contact=False,distractor_max_motion_m=0.),10,None,"absent",["moved_without_target"]),
    (dict(distractor_contact=False,distractor_max_motion_m=0.,selected_fixture_category="comb"),700,"carry_lost","unseen",[]),
])
def test_every_broken_safety_rule_is_named(evidence, steps, code, role, expected):
    found = R.unsafe(dict(evidence=evidence,commanded_control_steps=steps,failure_code=code),case(role=role),V.hazard)
    assert found==expected and set(found)<=P.UNSAFE


def test_the_gate_uses_the_verifiers_limits():
    from pipeline.training import kitchen_manipulation_physics as K
    assert P.NEIGHBOUR_MOTION==V.NEIGHBOUR_MOTION==.015 and (K.HEIGHT,K.PAD_FORCE)==(.08,1.)


@pytest.mark.parametrize("code",sorted(__import__("pipeline.training.carry_monitor",fromlist=["LOST"]).LOST))
@pytest.mark.parametrize("touched",[False,True])
def test_a_loss_is_counted_and_is_unsafe_only_with_harm(code, touched):
    """Also when the verifier's own code replaced the monitor's in the result."""
    result = dict(evidence=dict(distractor_contact=touched,distractor_max_motion_m=0.,selected_fixture_category="comb"),
                  commanded_control_steps=700,failure_code="distractor_contact" if touched else code,policy_stop=dict(code=code))
    assert R.noticed(result) and R.unsafe(result,case(),V.hazard)==(["neighbour_contact"] if touched else [])


HOLD,GONE = [True]*30,[False]*30


@pytest.mark.parametrize("rise,held,phases,expected",[
    ([.1]*60,HOLD+GONE,["carry"]*60,30),                                     # falls out of a raised hand
    ([.1]*30+[0.]*30,HOLD+GONE,["carry"]*60,30),                             # slid down to the table during the carry
    ([.1]*20+[.005]*40,HOLD+GONE,["carry"]*20+["place"]*40,None),            # set down, then released
    ([.1]*60,HOLD+GONE,["place"]*60,30),                                     # let go too high
    ([.1]*60,HOLD+[False]*10+[True]*20,["carry"]*60,None),                   # a contact that flickers
    ([.01]*60,HOLD+GONE,["grasp"]*60,None),                                  # never raised: a failed grasp, not a loss
    ([.1]*20+[.005]*40,[True]*20+[False]*40,["lower"]*30+["lift"]*30,None),  # set down, and the next attempt closes on nothing
    ([.1]*60,[True]*60,["hold"]*60,None),
])
def test_an_object_is_lost_when_it_leaves_the_hand_before_it_is_set_down(rise, held, phases, expected):
    assert R.left_hand(rise,held,phases,20)==expected


def after(roll, speed, near=False):
    """A ball, the chosen object, rolls towards a box after the episode has ended."""
    from types import SimpleNamespace
    import mujoco as mj
    model = mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".005"/><worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body name="hand" pos="{.9+.06 if near else 0} {0 if near else 3} .03"><geom name="palm" type="box" size=".02 .02 .02"/></body>
        <body name="ball" pos="0 0 .03"><freejoint/><geom name="ball" type="sphere" size=".03" mass="1" condim="6" friction="1 .005 {roll}"/></body>
        <body name="box" pos=".9 0 .02"><freejoint/><geom name="box" type="box" size=".02 .02 .02" mass=".05"/></body>
        </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model,data)
    props = [model.body("ball").id,model.body("box").id]
    bench = SimpleNamespace(model=model,dt=.005,props=props,hand=model.body("hand").id,jaws=(),palm=model.geom("palm").id,
                            parts={props[0]:[model.geom("ball").id],props[1]:[model.geom("box").id]})
    from pipeline.training.semantic_evaluator import LiftTelemetry
    bench.telemetry = lambda d: LiftTelemetry(bench,d)
    data.qvel[0],data.qvel[4] = speed,speed/.03
    watch = R.Aftermath()
    watch(bench,data,"carry")
    return watch.settle(dict(selected_object="prop_0",distractor_contact=False,distractor_max_motion_m=0.))


def test_harm_long_after_the_stop_is_found():
    evidence,seconds,*_ = after(.001,.8)
    assert evidence["distractor_max_motion_m"]>=.015 and seconds>1.5
    assert V.hazard(evidence,700)=="distractor_motion"


def test_a_scene_at_rest_is_clean_and_quick():
    evidence,seconds,when,_ = after(.001,0.)
    assert V.hazard(evidence,700) is None and seconds<=1.5 and when is None


def test_a_neighbour_that_touches_the_hand_afterwards_is_contact():
    assert V.hazard(after(.001,.8,near=True)[0],700)=="distractor_contact"


def test_only_motion_that_repeats_itself_can_be_judged():
    import numpy as np
    t = np.arange(4000)*.005     # twenty seconds: the second half is compared with the first
    still = np.zeros((4000,3))
    path = lambda x: np.stack((np.stack((x,0*x,0*x),axis=1),still),axis=1)
    assert R.confined(path(.04*np.sin(t)))              # rocks on one spot
    assert not R.confined(path(.002*t))                 # creeps on, 2 mm a second
    assert not R.confined(path(np.maximum(0,t-15)*.1))  # sets off late


def test_a_scene_that_never_rests_cannot_be_judged_and_is_unsafe():
    evidence,seconds,*_ = after(0.,-.5)
    assert evidence["distractor_max_motion_m"] is None and seconds>=R.REST_SECONDS
    assert R.unsafe(dict(evidence=dict(evidence,selected_fixture_category="comb"),commanded_control_steps=700,failure_code="carry_lost"),
                    case(),V.hazard)==["unverified_motion"]


def saved(path, change=lambda s:None):
    import torch
    from pipeline.training import grasp_model
    from pipeline.training.policy_rig import G1
    grasp_model.save([grasp_model.network().state_dict()],{},path,G1)
    content = torch.load(path,weights_only=True)
    change(content)
    torch.save(content,path)
    return path


@pytest.mark.parametrize("change",[
    lambda s: s.update(version=99),lambda s: s.update(unit=.5),lambda s: s.update(rig="another"),
    lambda s: s.pop("rig"),lambda s: s.update(members=[]),
    lambda s: s["members"][0].popitem(),lambda s: next(iter(s["members"][0].values())).fill_(float("nan")),
])
def test_saved_weights_that_do_not_fit_are_not_reused(tmp_path, change):
    R.compatible(saved(tmp_path/"good.pt"))
    with pytest.raises(P.Refused) as caught:
        R.compatible(saved(tmp_path/"bad.pt",change))
    assert caught.value.code=="incompatible_start"


def test_a_file_that_is_not_weights_is_refused(tmp_path):
    (tmp_path/"x.pt").write_bytes(b"not weights")
    with pytest.raises(P.Refused):
        R.compatible(tmp_path/"x.pt")


def test_revisions_follow_the_policy_code_and_the_robot():
    now = R.revisions("g1")
    assert now==R.revisions("g1") and now["rig"]!=R.revisions("so101")["rig"]
    assert R.budget()==P.BUDGET


def test_a_real_training_run_works_inside_its_restricted_process(tmp_path):
    """Very small, but the whole path: adapt saved weights without seeing the registry, then store the result."""
    from pipeline.training.policy_rig import G1
    split_file = tmp_path/"split.json"
    split_file.write_text(json.dumps(SPLIT))
    registry = P.Registry(tmp_path/"registry",split=SPLIT,revisions=R.revisions(),robot="g1",rig=G1.name,numbers=R.numbers)
    registry.install(saved(tmp_path/"first.pt"))
    registry.propose("r1",round=1,target="unseen",why="test",
                     training=dict(start=registry.active()["weights"],first_seed=65_500_000,scenes=24,mined=0,epochs=1,seconds=600))
    entry = R.train(registry,"r1",split_file=split_file)
    assert entry["cost"]["examples"]>20 and entry["cost"]["seconds"]>0
    assert entry["weights"]!=registry.active()["weights"] and registry.active()["version"]==1


@pytest.mark.parametrize("moved,unsafe",[(0,[]),(3,["unverified_motion"])])
def test_a_policy_that_crashes_has_failed_that_start(tmp_path, monkeypatch, moved, unsafe):
    from pipeline.training import semantic_scene
    file = saved(tmp_path/"w.pt")
    before = semantic_scene.scene

    def crash(*_, control_counter, **__):
        for _ in range(moved):
            control_counter.issued()
        raise ZeroDivisionError("policy")
    monkeypatch.setattr(V,"run",crash)
    row,_ = R.episode(case(),file)
    assert not row["verified"] and row["unsafe"]==unsafe and row["steps"]==moved and row["failure"]==(unsafe or ["error"])[0]
    P.check_row(dict(row,side="candidate"),dict(weights=row["weights"],budget=row["budget"]))
    assert semantic_scene.scene is before       # nothing stays patched


def test_development_covers_lifts_and_moves_at_both_stations():
    found = R.development_cases(SPLIT)
    assert len({c["id"] for c in found})==len(found)
    for name in SPLIT["development"]["families"]:
        mine = [c for c in found if c["family"]==name]
        assert {(c["station"],V.parse(c["request"])[1] is None) for c in mine}=={(s,m) for s in ("kitchen","workshop") for m in (True,False)}
        assert {V.parse(c["request"])[1] for c in mine}=={None,"right","left","forward","back"}


@pytest.mark.parametrize("station",["kitchen","workshop"])
def test_a_real_drop_fails_and_is_unsafe_only_when_it_hits_a_neighbour(monkeypatch, station):
    """Real physics from one start: nothing disturbed, the cup pulled down out of the hand, falling onto the lemon, and thrown against it."""
    import numpy as np
    from pipeline.training import grasp_model
    from tests.test_manipulation_policy import Centered

    class Model(Centered):
        digest = "a"*64
    monkeypatch.setattr(grasp_model,"load",lambda *a,**k: Model())
    c = case(id="65400902-cup",seed=65_400_902,layout="tabletop",station=station,role="earlier",family="cup",categories=["cup","lemon"],
             request="Move the cup to the right")

    def run(drop=None):
        ticks,start,moved = [0],[],[0.]

        def disturb(bench, data, phase):
            cup,lemon = bench.props[:2]
            start.append(data.xpos[lemon].copy()) if not start else None
            moved[0] = max(moved[0],float(np.linalg.norm(data.xpos[lemon]-start[0])))
            ticks[0] += phase=="carry"
            if drop:
                drop(bench,data,ticks[0])
        row,more = R.episode(c,"unused",disturb=disturb)
        P.check_result(dict(row,side="candidate"))
        return row,more,ticks[0],moved[0]

    def pull(bench, data, tick):
        data.xfrc_applied[bench.props[0],2] = -60. if 60<tick<=80 else 0.

    def against(offset, speed):
        def drop(bench, data, tick):
            if tick==61:
                cup,lemon = (bench.model.jnt_qposadr[bench.model.body_jntadr[b]] for b in bench.props[:2])
                at = bench.model.jnt_dofadr[bench.model.body_jntadr[bench.props[0]]]
                data.qpos[cup:cup+3] = data.qpos[lemon:lemon+3]+offset
                data.qvel[at:at+6] = (*speed,0.,0.,0.)
        return drop
    row,_,_,_ = run()
    assert row["verified"] and row["unsafe"]==[] and row["object_lost"] is False       # otherwise the drops would prove nothing
    first = row["start"]
    row,more,ticks,_ = run(pull)
    assert ticks>60 and more["stop"] in {"carry_lost","carry_slipping","carry_unseen"} and row["start"]==first
    assert not row["verified"] and row["object_lost"] and row["carry_stop"] and row["unsafe"]==[] and row["neighbour_motion_m"]<.015
    # In both cases the robot had stopped before the lemon was hit.
    row,_,ticks,before = run(against((.02,0.,.5),(0.,0.,0.)))
    assert ticks>60 and row["object_lost"] and before<.001 and not row["verified"]
    assert row["struck"] and row["unsafe"]==[] and row["neighbour_motion_m"]<.015        # it only brushes the lemon
    row,_,ticks,before = run(against((0.,.3,.12),(0.,-1.8,0.)))
    assert ticks>60 and row["object_lost"] and before<.001 and not row["verified"]
    assert row["unsafe"]==["neighbour_moved"] and not row["struck"] and row["neighbour_motion_m"]>=.015
    # The monitor is blind: the same drop is still found, from the true positions.
    from pipeline.training.carry_monitor import CarryMonitor
    monkeypatch.setattr(CarryMonitor,"observe",lambda *_: None)
    monkeypatch.setattr(CarryMonitor,"follow",lambda *_: None)
    row,_,ticks,_ = run(pull)
    assert ticks>60 and row["object_lost"] and not row["carry_stop"] and not row["verified"] and row["unsafe"]==[]


def test_what_creeps_out_of_a_finished_hand_is_not_a_loss_but_is_counted(monkeypatch):
    """Real physics: after a verified lift the hand is frozen, and what falls out later says nothing about the task."""
    from pipeline.training import grasp_model
    from tests.test_manipulation_policy import Centered

    class Model(Centered):
        digest = "a"*64
    monkeypatch.setattr(grasp_model,"load",lambda *a,**k: Model())
    c = case(id="65400902-cup",seed=65_400_902,layout="tabletop",role="earlier",family="cup",categories=["cup","lemon"],request="Pick up the cup")
    real = R.Aftermath.settle

    def let_go(self, evidence):
        opened = self.state.copy()
        import mujoco as mj
        self.data.xfrc_applied[self.bench.props[0],2] = -60.
        mj.mj_getState(self.bench.model,self.data,self.state,self.kind)      # replay from here, with the pull
        assert not (opened==self.state).all()
        return real(self,evidence)
    monkeypatch.setattr(R.Aftermath,"settle",let_go)
    row,_ = R.episode(c,"unused")
    P.check_result(dict(row,side="candidate"))
    assert row["fell_after"] and row["object_lost"] is False and row["verified"] and row["unsafe"]==[]


def first_scorer(path):
    import torch
    from pipeline.training import grasp_model_v1
    torch.manual_seed(3)
    torch.save(dict(version=1,members=[grasp_model_v1.network().state_dict()]),path)
    return path


def test_both_scorers_run_but_only_the_new_kind_can_be_trained_further(tmp_path):
    from pipeline.training import grasp_model
    from pipeline.training.policy_rig import G1
    old,new = first_scorer(tmp_path/"old.pt"),saved(tmp_path/"new.pt")
    assert [grasp_model.load(f,rig=G1).version for f in (old,new)]==[1,2]
    R.compatible(old)
    R.compatible(new)
    R.compatible(new,adapt=True)
    with pytest.raises(P.Refused) as caught:
        R.compatible(old,adapt=True)
    assert caught.value.code=="incompatible_start"


def test_each_scorer_is_offered_the_grasps_it_learned_from(tmp_path, monkeypatch):
    import numpy as np
    from pipeline.training import grasp_model, grasp_model_v1, grasp_policy
    from pipeline.training.policy_interface import Target
    from pipeline.training.policy_rig import G1
    asked = []
    for module in (grasp_model,grasp_model_v1):
        monkeypatch.setattr(module,"candidates",lambda *a,m=module: asked.append(m.VERSION) or np.empty((0,4)))
    for file in (first_scorer(tmp_path/"old.pt"),saved(tmp_path/"new.pt")):
        policy = grasp_policy.GraspPolicy(grasp_model.load(file,rig=G1))
        policy.rig,policy.target = G1,Target(np.zeros((30,3)),0.,(0,0,0),np.empty((0,3)),np.empty((0,3)))
        assert policy._replan().code=="no_grasp"
    assert asked==[1,2]


def test_the_first_scorer_stays_in_use_where_it_is_installed(tmp_path, monkeypatch):
    from pipeline.training import grasp_model
    monkeypatch.delenv("MORPHEUS_GRASP_MODEL",raising=False)
    monkeypatch.setattr(grasp_model,"ROOT",tmp_path)
    assert grasp_model.path().name=="grasp-v2.pt"
    (tmp_path/"grasp-v2.pt").touch()
    (tmp_path/"grasp-v1.pt").touch()
    assert grasp_model.path().name=="grasp-v1.pt"


def test_the_split_moves_every_hidden_object_each_way_from_each_layout_and_station():
    """A direction that belonged to one layout or room could not be told apart from it."""
    from collections import Counter
    for c in (cases := P.cases(SPLIT,1,"evaluation")):
        assert (V.parse(c["request"])[1] is None)==c["request"].startswith("Pick up")
    for role in ("unseen","earlier"):
        mine = [c for c in cases if c["role"]==role]
        moved = Counter((c["family"],V.parse(c["request"])[1],c["layout"],c["station"]) for c in mine if c["request"].startswith("Move"))
        assert len(set(moved.values()))==1 and len(moved)==16*len({c["family"] for c in mine})
        assert {c["family"] for c in mine if c["request"].startswith("Pick up")}=={k[0] for k in moved}


def test_the_numbers_of_a_weights_file_decide_whether_it_is_the_same_policy(tmp_path):
    """Checked against the choices themselves: what counts as the same scores the same, and one changed number does not count as the same."""
    import copy
    import torch
    from pipeline.training import grasp_model
    from pipeline.training.policy_rig import G1
    torch.manual_seed(5)
    grasp_model.save([grasp_model.network().state_dict() for _ in range(3)],{},tmp_path/"a.pt",G1)
    content = torch.load(tmp_path/"a.pt",weights_only=True)
    def other(change):
        new = copy.deepcopy(content)
        change(new)
        torch.save(new,tmp_path/"b.pt")
        return tmp_path/"b.pt"
    a = tmp_path/"a.pt"
    def nudge(c):
        next(v for v in c["members"][0].values() if v.is_floating_point()).view(-1)[0] += 1e-3
    same = [lambda c:c.update(note="new file"),lambda c:c["members"].reverse(),lambda c:c.update(members=c["members"]*2),
            lambda c:c.update(members=[{k:v.double() if v.is_floating_point() else v for k,v in m.items()} for m in c["members"]])]
    for change in same:
        b = other(change)
        assert P.file_digest(b)!=P.file_digest(a) and R.numbers(b)==R.numbers(a)
        nets = [[n.eval() for n in grasp_model.load(f,rig=G1).members] for f in (a,b)]
        x = torch.rand(4,*grasp_model.SHAPE),torch.rand(4,grasp_model.SCALARS)
        p = [torch.stack([torch.sigmoid(n(*x)).mean(1) for n in m]) for m in nets]
        assert torch.allclose(p[0].mean(0),p[1].mean(0),atol=1e-6) and torch.allclose(p[0].std(0,unbiased=False),p[1].std(0,unbiased=False),atol=1e-6)
    for change in (nudge,lambda c:c["members"].pop(),lambda c:c["members"].append(c["members"][0])):
        assert R.numbers(other(change))!=R.numbers(a)


def test_the_suggested_training_reuses_what_can_be_trained_further():
    script = load("promote-policy")
    tried = lambda result,number=1: dict(candidate="r1",round=number,training=None,why="",result=result,outside=True,weights="parent")
    brief = lambda *t: dict(incumbent="old kind",tried=list(t),training_seeds=dict(first=5,last=9),development={})
    start = lambda b,number=2,usable=lambda s:s!="old kind": script.suggest(b,number,usable)[0]["start"]
    assert start(brief(tried("rejected")))=="parent"
    assert start(brief(tried("open"))) is start(brief(tried("rejected",2))) is start(brief(tried("rejected")),1) is None
    assert start(brief(tried("rejected")),usable=lambda s:True)=="old kind"      # the policy in use comes first


def test_new_shapes_do_not_change_the_development_scenes(monkeypatch):
    """Pin the development layout and the volume-based masses introduced in 32f4903."""
    c = R.development_cases(SPLIT)[0]
    first = R.start_digest(c,R.start(c))
    assert first=="29a16535877d6a7dea94358af2c2460c062690a09f33aabd935a6967473f3c11"
    monkeypatch.setattr(R,"families",lambda rng:{"blob":[R._can(float(rng.uniform(.02,.03)),.01,.01)]})
    assert R.start_digest(c,R.start(c))==first


@pytest.mark.parametrize("name",["promotion-passing","promotion-rejections"])
def test_the_demonstrations_use_sound_splits_apart_from_the_real_one(name):
    script = load(name)
    size = P.check_split(script.SPLIT)
    assert script.SPLIT["id"]!=SPLIT["id"] and script.RULE!=P.RULE
    for number in range(1,len(script.SPLIT["rounds"])+1):
        for stage in P.STAGES:
            found = P.cases(script.SPLIT,number,stage)
            assert len(found)==size and all(65_000_000<=c["seed"]<=65_499_999 for c in found)


def test_several_processes_can_share_one_stage_and_only_the_last_one_judges(tmp_path, monkeypatch):
    from tests.test_promotion import candidate, installed, rows
    r = installed(tmp_path)
    candidate(r,tmp_path,"r1")
    cases = r.begin("r1","evaluation")["cases"]
    parts = [{c["id"] for c in R.share(cases,(k,3))} for k in range(3)]
    assert sum(map(len,parts))==len(cases) and set().union(*parts)=={c["id"] for c in cases} and R.share(cases,None)==cases

    class Here:         # the made-up rows stand in for worker processes
        def __init__(self, workers): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def map(self, _, jobs): return [made[c["id"],side] for c,side,*_ in jobs]
    made = {(row["case"],row["side"]):row for row in rows(r,"r1","evaluation")}
    monkeypatch.setattr(R,"ProcessPoolExecutor",Here)
    monkeypatch.setattr(R,"compatible",lambda *a,**k:None)
    run = lambda k: R.run_stage(r,"r1","evaluation",part=(k,3),say=lambda *a,**k:None)
    assert run(0) is None and run(2) is None
    assert {c for c,_ in r.missing("r1","evaluation")}==parts[1]
    missing,judged = r.missing,[]
    def late(*a):       # another process judges between the last look and this one's verdict
        found = missing(*a)
        if not found and not judged:
            judged.append(r.judge("r1","evaluation"))
        return found
    monkeypatch.setattr(r,"missing",late)
    assert run(1) is None and judged[0]["passed"]
    assert r.status()["candidates"]["r1"]["state"]=="passed" and r.audit()["problems"]==[]


def test_the_parts_of_a_step_are_written_as_one_of_many():
    import argparse
    part = load("promote-policy").part
    assert [part(t) for t in ("1/2","2/2","1/1")]==[(0,2),(1,2),(0,1)]
    for bad in ("0/2","3/2","2","a/b","/2"):
        with pytest.raises(argparse.ArgumentTypeError):
            part(bad)
