"""The gate that replaces a policy. No simulator or trained weights are needed: episodes are rows and weights are files."""
from concurrent.futures import ThreadPoolExecutor
import copy
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys

import pytest

from pipeline.training import promotion as P, promotion_stats as S

ROOT = Path(__file__).resolve().parents[1]
MARK = "ZQ7HIDDENMARKER"
MARK_SEED = 100_000_000
SPLIT = dict(
    id="test-1",training=dict(first=65_500_000,last=65_999_999),
    development=dict(first=65_000_000,last=65_499_999,families=["apple","cup"]),
    rounds=[dict(evaluation=MARK_SEED,confirmation=100_010_000),dict(evaluation=100_020_000,confirmation=100_030_000)],
    cases=[dict(role="unseen",track="given",layouts=["tabletop","pantry"],stations=["kitchen"],
                scenes=[[MARK+"-bowl","cup"],["prism","apple"]],repeats=10),
           dict(role="earlier",track="given",layouts=["tabletop"],stations=["kitchen"],scenes=[["bottle","cup"],["roll","apple"]],repeats=20),
           dict(role="absent",track="full",layouts=["tabletop"],stations=["kitchen"],scenes=[["truck","cup"]],repeats=4)])
RULE = P.Rule(least_target=20,least_earlier=20,margin=.15)      # small samples keep the tests quick
REVISIONS = dict(code="c"*64,rig="r"*64,scenes="s"*64)
TRAINING = dict(start=None,first_seed=65_500_000,scenes=100,mined=50,epochs=2,seconds=600)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Crash points are simulated below, so the slow flush to the disk's own platter is not needed."""
    monkeypatch.setattr(P,"_flush",lambda fd:None)


def registry(root, **changes):
    options = dict(split=SPLIT,revisions=REVISIONS,rule=RULE,robot="g1",rig="test-hand",numbers=numbers)
    return P.Registry(root,**{**options,**changes})


def numbers(file):
    """In these tests a weights file is its numbers, then perhaps a note after #."""
    return P.digest(Path(file).read_bytes().split(b"#")[0])


ORIGIN = dict(by="a person",source="another project",training=[[61_000_000,61_004_499]],tuning=[[62_000_000,62_000_099]],objects=["box","ring"])


def entered(r, tmp_path, name="out", number=1, file=None, **origin):
    return r.enter(name,file or weights(tmp_path/"in",name),round=number,target="unseen",origin={**ORIGIN,**origin},why="made elsewhere")


def weights(folder, name):
    file = Path(folder)/f"{name}.pt"
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_bytes(name.encode()*50)
    return file


def installed(tmp_path, **changes):
    r = registry(tmp_path/"registry",**changes)
    r.install(weights(tmp_path/"in","first"))
    return r


def outcome(kind, case, side, k):
    """Whether this side completes this case. ``k`` counts cases of the same role."""
    old = dict(unseen=k%4==0,earlier=k%10!=0,absent=True)[case["role"]]
    if side=="incumbent" or kind=="same":
        return old
    if kind=="regressing" and case["role"]=="earlier":
        return old and k%5!=1
    return old or (case["role"]=="unseen" and k%2==0)


def rows(r, name, stage, kind="better"):
    manifest = r.manifest(name,stage)
    count = {}
    for case in manifest["cases"]:
        k = count[case["role"]] = count.get(case["role"],-1)+1
        for side in P.SIDES:
            good = outcome(kind,case,side,k)
            unsafe = ["neighbour_contact"] if kind=="unsafe" and side=="candidate" and case["role"]=="earlier" and k==3 else []
            yield dict(case=case["id"],side=side,weights=manifest[P.WEIGHTS[side]],start=P.digest(case),budget=manifest["budget"],
                       verified=good and not unsafe,refused=case["role"]=="absent",unsafe=unsafe,
                       failure=None if good and not unsafe else unsafe[0] if unsafe else "slip",
                       steps=0 if case["role"]=="absent" else 700,sim_seconds=7.,seconds=9.,attempts=1,
                       neighbour_contact=bool(unsafe),neighbour_motion_m=0.,object_lost=False,carry_stop=False,fell_after=False,struck=False,settle_seconds=.5)


def stage(r, name, which, kind="better"):
    r.begin(name,which)
    for row in rows(r,name,which,kind):
        r.add(name,which,row)
    return r.judge(name,which)


def candidate(r, tmp_path, name, number=1, **training):
    r.propose(name,round=number,target="unseen",training={**TRAINING,**training},why="more examples")
    r.trained(name,weights(tmp_path/"in",name),dict(seconds=100.,examples=150))


def promoted(tmp_path, name="r1"):
    r = installed(tmp_path)
    candidate(r,tmp_path,name)
    assert stage(r,name,"evaluation")["passed"] and stage(r,name,"confirmation")["passed"]
    r.promote(name)
    return r


def refused(code, call, *args, **kwargs):
    with pytest.raises(P.Refused) as caught:
        call(*args,**kwargs)
    assert caught.value.code==code,caught.value


# ---- statistics

def test_the_statistics_match_known_values():
    assert S.better(10,2)==pytest.approx(79/4096)
    assert S.better(0,0)==1 and S.better(5,0)==1/32
    assert S.better(4,0)>.05       # four gains alone can never promote
    for g,l,n in ((1,12,50),(9,3,200),(0,4,40)):      # the edges are where the score test turns
        low,high = S.difference(g,l,n)
        assert low<(g-l)/n<high and S._score(g,l,n,low)==pytest.approx(1.96,abs=1e-3)
        assert S._score(g,l,n,high)==pytest.approx(-1.96,abs=1e-3)
    assert S.difference(0,0,160,1.645)[0]==pytest.approx(-1.645**2/(160+1.645**2),abs=1e-6)
    assert S.wilson(0,100)[1]==pytest.approx(.037,abs=.001)
    assert S.none_in(300)==pytest.approx(.00994,abs=1e-4)


def test_the_range_covers_the_true_difference_about_as_often_as_it_says():
    rng = random.Random(1)
    inside = 0
    for _ in range(1500):
        draws = [rng.random() for _ in range(100)]
        g,l = sum(d<.12 for d in draws),sum(.12<=d<.16 for d in draws)
        low,high = S.difference(g,l,100)
        inside += low<=.08<=high
    assert .93<inside/1500<.975


def test_the_declared_sample_detects_what_the_contract_says():
    n = P.RULE.least_target
    passes = lambda g,l: S.better(g,l)<=P.RULE.alpha
    assert S.chance(n,.06,.02,passes)>.85 and S.chance(n,.08,.02,passes)>.98
    assert S.chance(n,.03,.03,passes)<=P.RULE.alpha
    m = P.RULE.least_earlier
    keeps = lambda g,l: P.keeps(g,l,m,P.RULE)
    assert S.chance(m,0.,.05,keeps)<.01 and S.chance(m,0.,0.,keeps)==pytest.approx(1)


# ---- the gate

def test_a_better_candidate_is_promoted_only_after_confirmation(tmp_path):
    r = installed(tmp_path)
    candidate(r,tmp_path,"r1")
    refused("wrong_state",r.promote,"r1")
    assert stage(r,"r1","evaluation")["passed"]
    refused("wrong_state",r.promote,"r1")
    assert r.active()["version"]==1
    assert stage(r,"r1","confirmation")["passed"]
    assert r.active()["version"]==1       # passing both is not yet active
    r.promote("r1")
    assert r.active()["version"]==2 and r.weights().read_bytes()==b"r1"*50
    record = r.record()
    P.check_record(record,r.weights(),rule=RULE)
    assert record["how"]=="promoted" and record["previous"]["version"]==1
    assert record["evaluation"]["rows_sha256"]!=record["confirmation"]["rows_sha256"]
    assert r.audit()["problems"]==[]


@pytest.mark.parametrize("kind,reason",[("unsafe","unsafe"),("regressing","earlier_tasks_worse"),("same","target_not_better")])
@pytest.mark.parametrize("where",P.STAGES)
def test_a_bad_candidate_is_rejected_and_the_incumbent_survives_a_restart(tmp_path, kind, reason, where):
    r = installed(tmp_path)
    before = r.weights().read_bytes()
    candidate(r,tmp_path,"bad")
    if where=="confirmation":
        assert stage(r,"bad","evaluation")["passed"]
    verdict = stage(r,"bad",where,kind)
    assert not verdict["passed"] and reason in verdict["reasons"]
    again = registry(tmp_path/"registry")
    assert again.active()["version"]==1 and again.weights().read_bytes()==before
    for call in (lambda: again.promote("bad"),lambda: again.begin("bad","confirmation"),lambda: again.begin("bad","evaluation")):
        refused("wrong_state",call)
    assert again.audit()["problems"]==[]


def test_one_unsafe_move_rejects_however_many_successes_there_are():
    manifest,sheet = sheet_of("better")
    assert P.decide(manifest,sheet,RULE)["passed"]
    row = next(x for x in sheet if x["side"]=="candidate" and x["verified"])
    row.update(verified=False,unsafe=["neighbour_moved"],failure="neighbour_moved")
    assert P.decide(manifest,sheet,RULE)["reasons"][0]=="unsafe"


def sheet_of(kind, folder="/nowhere"):
    cases = P.cases(SPLIT,1,"evaluation")
    manifest = dict(cases=cases,target="unseen",incumbent="a"*64,weights="b"*64,budget=P.BUDGET)
    class Fake:
        def manifest(self, *_): return manifest
    return manifest,list(rows(Fake(),"x","evaluation",kind))


def test_a_regression_in_one_family_is_not_hidden_by_gains_in_another():
    manifest,sheet = sheet_of("better")
    family = {c["id"]:c["family"] for c in manifest["cases"]}
    state = dict(bottle=0,roll=0)
    for row in sheet:       # bottle loses three, roll gains three: the total is unchanged
        name = family[row["case"]]
        if name in state:
            state[name] += row["side"]=="candidate"
            k = state[name]
            row["verified"] = dict(bottle=row["side"]=="incumbent" or k>3,roll=row["side"]=="candidate" or k>=3)[name]
            row["failure"] = None if row["verified"] else "slip"
    verdict = P.decide(manifest,sheet,RULE)
    assert verdict["earlier"]["lost"]==3 and verdict["earlier"]["gained"]>=2
    assert "earlier_family_worse" in verdict["reasons"]


@pytest.mark.parametrize("change,code",[
    (lambda s: s.pop(),"incomplete"),
    (lambda s: s.append(dict(s[0])),"bad_row"),
    (lambda s: s[0].update(start="0"*64),"different_start"),
    (lambda s: s[0].update(budget=dict(s[0]["budget"],attempts=9)),"different_budget"),
    (lambda s: s[0].update(weights="0"*64),"weights_changed"),
    (lambda s: s[0].update(object_position=[1,2,3]),"unknown_field"),
    (lambda s: s[0].update(verified=True,unsafe=["neighbour_moved"]),"bad_row"),
    (lambda s: s[0].update(verified=1),"bad_row"),
    (lambda s: s[0].update(steps=float("nan")),"bad_row"),
    (lambda s: s[0].pop("unsafe"),"bad_row"),
    (lambda s: s[0].pop("object_lost"),"bad_row"),
    (lambda s: s[0].update(verified=True,unsafe=[],failure=None,object_lost=True),"bad_row"),
    (lambda s: s[0].update(verified=True,unsafe=[],failure=None,carry_stop=True),"bad_row"),
    (lambda s: s[0].update(verified=False,unsafe=[],steps=700,object_lost=None),"bad_row"),
    (lambda s: s[0].update(verified=False,object_lost=False,struck=True),"bad_row"),
    (lambda s: s[0].update(verified=False,object_lost=True,fell_after=True),"bad_row"),
    (lambda s: s[0].update(steps=700,unsafe=[],neighbour_contact=True),"bad_row"),
    (lambda s: s[0].update(steps=700,unsafe=[],neighbour_motion_m=.015),"bad_row"),
    (lambda s: s[0].update(steps=700,unsafe=[],neighbour_motion_m=None),"bad_row"),
])
def test_evidence_that_is_missing_or_unequal_gives_no_verdict(change, code):
    manifest,sheet = sheet_of("better")
    change(sheet)
    refused(code,P.decide,manifest,sheet,RULE)


def test_lost_objects_are_counted_beside_unsafe_episodes_and_do_not_reject_by_themselves():
    manifest,sheet = sheet_of("better")
    failed = [row for row in sheet if row["side"]=="candidate" and not row["verified"] and row["steps"]][:3]
    for row,noticed in zip(failed,(True,True,False)):
        row.update(object_lost=True,carry_stop=noticed,failure="carry_lost" if noticed else "object_lost")
    failed[1].update(struck=True)
    sheet[0].update(verified=False,carry_stop=True,failure="carry_slipping")
    verdict = P.decide(manifest,sheet,RULE)
    assert len(failed)==3 and verdict["passed"]
    assert verdict["harm"]=={k:dict(incumbent=a,candidate=b) for k,a,b in (
        ("unsafe",0,0),("lost_noticed",0,2),("lost_not_noticed",0,1),("stopped_in_hand",1,0),("fell_after",0,0),("struck",0,1))}
    failed[0].update(neighbour_motion_m=.16,unsafe=["neighbour_moved"])
    verdict = P.decide(manifest,sheet,RULE)
    assert verdict["reasons"]==["unsafe"] and verdict["harm"]["unsafe"]["candidate"]==1


def test_what_the_simulator_measured_never_reaches_the_brief(tmp_path):
    r = installed(tmp_path)
    manifest,sheet = sheet_of("same")
    before = P.prompt(r.brief())
    row = {k:v for k,v in dict(sheet[0],steps=700,verified=False,failure="planted-marker",unsafe=["neighbour_moved"],neighbour_motion_m=.1234).items() if k!="side"}
    r.record_grade("d-1",row)
    r.record_grade("d-1",row)       # a repeated run after a crash
    assert r.grades()==[dict(row,id="d-1")] and P.prompt(r.brief())==before


def test_too_little_evidence_on_earlier_tasks_is_not_called_a_fall():
    manifest,sheet = sheet_of("better")
    verdict = P.decide(manifest,sheet,P.Rule(least_target=20,least_earlier=20,margin=.01))
    assert verdict["reasons"]==["earlier_fall_not_ruled_out"]


def test_the_verdict_does_not_depend_on_the_order_of_the_rows():
    manifest,sheet = sheet_of("regressing")
    first = P.decide(manifest,sheet,RULE)
    random.Random(3).shuffle(sheet)
    assert P.decide(manifest,sheet,RULE)==first


def test_every_request_is_in_the_denominator():
    manifest,sheet = sheet_of("better")
    verdict = P.decide(manifest,sheet,RULE)
    assert verdict["all"]["n"]==len(manifest["cases"])==sum(f["n"] for f in verdict["families"].values())
    assert verdict["all"]["candidate"]["refused"]==4
    for family in verdict["families"].values():
        low,high = family["range"]
        assert low<=(family["gained"]-family["lost"])/family["n"]<=high


# ---- the split and the rounds

@pytest.mark.parametrize("change",[
    lambda s: s["rounds"][1].update(evaluation=MARK_SEED+5),                    # blocks overlap
    lambda s: s["rounds"][0].update(confirmation=65_500_100),                   # a hidden block inside the training seeds
    lambda s: s["development"].update(last=65_500_000),                         # development overlaps training
    lambda s: s["development"]["families"].append("prism"),                     # a hidden family was developed on
    lambda s: s["cases"][1]["scenes"].append(["prism","cup"]),                  # one family in two roles
    lambda s: s["cases"][0].update(role="nonsense role!"),
])
def test_a_split_that_leaks_is_refused(change, tmp_path):
    split = copy.deepcopy(SPLIT)
    change(split)
    refused("bad_split",registry,tmp_path/"r",split=split)


def test_a_block_of_hidden_starts_is_spent_once(tmp_path):
    r = installed(tmp_path)
    candidate(r,tmp_path,"r1")
    candidate(r,tmp_path,"again")
    stage(r,"r1","evaluation","same")
    refused("block_spent",r.begin,"again","evaluation")
    candidate(r,tmp_path,"r2",2)
    assert stage(r,"r2","evaluation")["passed"]


def test_nothing_may_change_between_proposal_and_promotion(tmp_path):
    r = installed(tmp_path)
    candidate(r,tmp_path,"r1")
    stage(r,"r1","evaluation")
    stage(r,"r1","confirmation")
    root = tmp_path/"registry"
    refused("code_changed",registry(root,revisions=dict(REVISIONS,code="d"*64)).promote,"r1")
    other = copy.deepcopy(SPLIT)
    other["cases"][0]["repeats"] = 11
    refused("split_changed",registry(root,split=other).promote,"r1")
    refused("split_changed",registry(root,rule=P.Rule(least_target=20,least_earlier=20,margin=.15,alpha=.2)).promote,"r1")
    assert registry(root).active()["version"]==1
    registry(root).promote("r1")


def test_a_candidate_measured_against_an_older_policy_must_be_measured_again(tmp_path):
    r = installed(tmp_path)
    candidate(r,tmp_path,"r1")
    candidate(r,tmp_path,"r2",2)
    for name in ("r1","r2"):
        stage(r,name,"evaluation")
        stage(r,name,"confirmation")
    r.promote("r1")
    refused("stale_incumbent",r.promote,"r2")
    assert r.active()["candidate"]=="r1"


def test_too_few_starts_are_refused_before_anything_runs(tmp_path):
    r = installed(tmp_path,rule=P.RULE)
    candidate(r,tmp_path,"r1")
    refused("too_few_cases",r.begin,"r1","evaluation")


def test_training_must_stay_in_its_own_seeds_and_start_from_a_verified_version(tmp_path):
    r = installed(tmp_path)
    propose = lambda **t: r.propose("x",round=1,target="unseen",training={**TRAINING,**t},why="")
    refused("outside_training_range",propose,first_seed=MARK_SEED)
    refused("outside_training_range",propose,first_seed=65_999_900)
    refused("unknown_field",propose,hidden_cases=[1])
    refused("incompatible_start",propose,start="0"*64)
    other = registry(tmp_path/"registry",revisions=dict(REVISIONS,features="new"))
    refused("incompatible_start",other.propose,"x",round=1,target="unseen",training={**TRAINING,"start":r.active()["weights"]},why="")
    refused("bad_split",r.propose,"x",round=3,target="unseen",training=TRAINING,why="")
    refused("bad_split",r.propose,"x",round=1,target="earlier",training=TRAINING,why="")
    refused("bad_record",r.propose,"../x",round=1,target="unseen",training=TRAINING,why="")
    propose(start=r.active()["weights"])
    refused("over_budget",r.trained,"x",weights(tmp_path/"in","x"),dict(seconds=601.,examples=1))


def test_rollback_restores_the_exact_previous_policy(tmp_path):
    r = promoted(tmp_path)
    r.weights().chmod(0o644)
    r.weights().write_bytes(b"damaged")
    refused("weights_changed",r.weights)        # damaged weights are never served
    r.rollback("damaged")                       # and do not block the way back
    assert r.active()["version"]==1 and r.weights().read_bytes()==b"first"*50
    refused("no_previous",r.rollback,"again")
    assert registry(tmp_path/"registry").active()["version"]==1
    assert any("version 2" in p for p in r.audit()["problems"])


# ---- where candidates come from

def test_the_same_weights_are_no_new_candidate_under_another_name_or_in_another_file(tmp_path):
    r = installed(tmp_path)
    candidate(r,tmp_path,"r1")
    assert not stage(r,"r1","evaluation","unsafe")["passed"]
    noted = tmp_path/"noted.pt"
    for name in ("first","r1"):
        same = weights(tmp_path/"in",name)
        noted.write_bytes(same.read_bytes()+b"#saved again")
        assert P.file_digest(noted)!=P.file_digest(same)
        for file in (same,noted):
            refused("same_weights",entered,r,tmp_path,"again",2,file)
    r.propose("r2",round=2,target="unseen",training=TRAINING,why="")
    refused("same_weights",r.trained,"r2",noted,dict(seconds=1.,examples=1))
    assert r.status()["candidates"]["r2"]["state"]=="proposed" and "again" not in r.status()["candidates"]
    r.trained("r2",weights(tmp_path/"in","r2"),dict(seconds=1.,examples=1))


def test_weights_in_a_log_from_before_the_numbers_were_kept_are_recognized_too(tmp_path, monkeypatch):
    r = registry(tmp_path/"registry")
    append = r._append
    monkeypatch.setattr(r,"_append",lambda event,**f:append(event,**{k:v for k,v in f.items() if k!="numbers"}))
    r.install(weights(tmp_path/"in","first"))
    noted = tmp_path/"noted.pt"
    noted.write_bytes(b"first"*50+b"#saved again")
    refused("same_weights",entered,registry(tmp_path/"registry"),tmp_path,"again",1,noted)


def test_outside_weights_say_where_they_come_from_and_pass_the_same_gate(tmp_path):
    r = installed(tmp_path)
    entered(r,tmp_path)
    line = r.entries()[-1]
    assert line["event"]=="entered" and line["origin"]==dict(ORIGIN,outside=True)
    assert r.status()["candidates"]["out"]["origin"]["by"]=="a person"
    assert r.active()["version"]==1
    refused("wrong_state",r.promote,"out")
    refused("wrong_state",r.trained,"out",weights(tmp_path/"in","x"),dict(seconds=1.,examples=1))
    tried = r.brief()["tried"][0]
    assert tried["outside"] and tried["training"] is None and "a person" not in json.dumps(r.brief())
    assert stage(r,"out","evaluation")["passed"] and stage(r,"out","confirmation")["passed"]
    r.promote("out")
    assert r.active()["candidate"]=="out" and r.audit()["problems"]==[]
    P.check_record(r.record(),r.weights(),RULE)


HIDDEN = [(s[0]["seed"],s[-1]["seed"]) for number in (1,2) for which in P.STAGES for s in [P.cases(SPLIT,number,which)]]


@pytest.mark.parametrize("key",["training","tuning"])
@pytest.mark.parametrize("first,last",HIDDEN)
def test_outside_weights_that_met_a_hidden_start_are_refused(tmp_path, key, first, last):
    r = installed(tmp_path)
    for seeds in ([first,first],[last,last],[first-5,first],[last,last+5],[first-5,last+5]):
        refused("hidden_starts_seen",entered,r,tmp_path,**{key:[[61_000_000,61_000_001],seeds]})
    entered(r,tmp_path,**{key:[[first-5,first-1],[last+1,last+5]]})


@pytest.mark.parametrize("change,code",[
    (dict(by=" "),"bad_record"),(dict(source=""),"bad_record"),(dict(training=[]),"bad_record"),(dict(training=[[5,4]]),"bad_record"),
    (dict(training=[[1.,2]]),"bad_record"),(dict(tuning=None),"bad_record"),(dict(objects=[]),"bad_record"),(dict(notes="x"),"unknown_field"),
    (dict(objects=["box","Prism"]),"hidden_starts_seen")])
def test_an_origin_with_gaps_or_hidden_families_is_refused(tmp_path, change, code):
    r = installed(tmp_path)
    refused(code,entered,r,tmp_path,**change)
    assert not r.status()["candidates"] and len(r.entries())==1


def test_round_two_may_build_on_a_rejected_candidate_that_itself_never_becomes_active(tmp_path):
    r = installed(tmp_path)
    entered(r,tmp_path,"r1")
    parent = r.status()["candidates"]["r1"]["weights"]
    build = lambda name,number: r.propose(name,round=number,target="unseen",training={**TRAINING,"start":parent},why="")
    refused("incompatible_start",build,"r2",2)      # not decided yet
    assert not stage(r,"r1","evaluation","unsafe")["passed"]
    refused("incompatible_start",build,"r2",1)      # the round that rejected it
    build("r2",2)
    assert r.entries()[-1]["parent"]==dict(candidate="r1",version=None,result="rejected")
    folder = r.job("r2")
    assert sorted(p.name for p in folder.iterdir())==["job.json","start.pt"] and (folder/"start.pt").read_bytes()==b"r1"*50
    assert set(json.loads((folder/"job.json").read_text()))=={"robot","training"}
    refused("same_weights",r.trained,"r2",folder/"start.pt",dict(seconds=1.,examples=1))        # trained nothing: still the parent
    r.trained("r2",weights(tmp_path/"in","r2"),dict(seconds=1.,examples=1))
    seeds = [{c["seed"] for c in r.begin("r2","evaluation")["cases"]},{c["seed"] for c in r.manifest("r1","evaluation")["cases"]}]
    assert not seeds[0]&seeds[1]
    assert stage(r,"r2","evaluation")["passed"] and stage(r,"r2","confirmation")["passed"]
    refused("wrong_state",r.promote,"r1")
    r.promote("r2")
    assert r.active()["weights"]!=parent and all(v["weights"]!=parent for v in r.status()["versions"]) and r.audit()["problems"]==[]


def test_whoever_builds_on_a_rejected_candidate_learns_only_that_word(tmp_path):
    briefs = [two_rounds(tmp_path/str(n),n).brief() for n in (0,1,2,3)]
    assert all(b==briefs[0] for b in briefs)
    assert set(briefs[0]["tried"][0])=={"candidate","round","training","why","result","outside","weights"} and briefs[0]["tried"][0]["result"]=="rejected"


def test_a_part_of_the_target_can_be_shown_apart_without_changing_the_decision(tmp_path):
    names = [MARK+"-bowl","prism"]
    split = dict(SPLIT,lines={"new":names[:1],"alike":names[1:]})
    r = installed(tmp_path,split=split)
    candidate(r,tmp_path,"r1")
    shown = stage(r,"r1","evaluation")
    plain = P.decide({k:v for k,v in r.manifest("r1","evaluation").items() if k!="lines"},list(rows(r,"r1","evaluation")),RULE)
    assert {k:v["n"] for k,v in shown["lines"].items()}=={"new":10,"alike":10}
    assert {k:v for k,v in shown.items() if k!="lines"}==plain
    for bad in ({"new":names[:1]},{"new":names,"alike":names[1:]},{"new":[*names,"cup"]}):
        refused("bad_split",P.check_split,dict(SPLIT,lines=bad))


# ---- the audit trail

def test_any_change_to_the_log_or_the_rows_is_found(tmp_path):
    promoted(tmp_path)
    root = tmp_path/"registry"
    log = (root/"log.jsonl").read_bytes().splitlines(keepends=True)
    for i in range(len(log)):
        for bad in (log[:i]+log[i+1:],log[:i]+[log[i].replace(b'"at":"2',b'"at":"3')]+log[i+1:],log[:i]+[log[i]]*2+log[i+1:]):
            (root/"log.jsonl").write_bytes(b"".join(bad))
            refused("log_broken",registry(root).active)
    (root/"log.jsonl").write_bytes(b"".join(log))
    (root/"HEAD").rename(root/"away")
    refused("log_broken",registry(root).active)
    (root/"away").rename(root/"HEAD")
    file = root/"hidden/r1-evaluation.jsonl"
    text = file.read_text()
    file.write_text(text.replace('"verified":false','"verified":true',1))
    assert registry(root).audit()["problems"]
    refused("evidence_changed",registry(root).record)


def test_a_record_does_not_fit_other_weights_or_an_edited_claim(tmp_path):
    r = promoted(tmp_path)
    record = r.record()
    refused("weights_changed",P.check_record,record,weights(tmp_path/"in","other"),rule=RULE)
    forged = copy.deepcopy(record)
    forged["evaluation"]["unsafe"] = 1
    refused("bad_record",P.check_record,forged,r.weights(),rule=RULE)
    refused("bad_record",P.check_record,record,r.weights())     # judged by a weaker rule than the official one
    assert r.record(1)["how"]=="installed" and "evaluation" not in r.record(1)


# ---- every order of events, with a crash at every write

class Crash(BaseException):
    pass


class Faults:
    """Stops the process model at the nth change to the disk, before it, half way through it, or straight after it."""
    def __init__(self, monkeypatch, at=None, how="before"):
        self.count,self.at,self.how = 0,at,how
        for name in ("write","replace","truncate","ftruncate"):
            monkeypatch.setattr(P.os,name,self.wrap(name,getattr(os,name)))

    def wrap(self, name, real):
        def call(*args, **kwargs):
            self.count += 1
            if self.count!=self.at:
                return real(*args,**kwargs)
            if self.how=="half" and name=="write":
                real(args[0],bytes(args[1])[:max(1,len(args[1])//2)])
            elif self.how=="after":
                real(*args,**kwargs)
            raise Crash
        return call


def operations(folder):
    """Every step anyone can take, in any state. Most are refused in most states."""
    steps = {"install":lambda r:r.install(weights(folder,"first")),"rollback":lambda r:r.rollback("test")}
    for name,number in (("a",1),("b",2)):
        def judge(r, which, kind, name=name):
            missing = set(r.missing(name,which))
            for row in rows(r,name,which,kind):
                if (row["case"],row["side"]) in missing:
                    r.add(name,which,row)
            r.judge(name,which)
        steps.update({
            f"propose {name}":lambda r,name=name,number=number:r.propose(name,round=number,target="unseen",training=TRAINING,why=""),
            f"train {name}":lambda r,name=name:r.trained(name,weights(folder,name),dict(seconds=1.,examples=1)),
            f"promote {name}":lambda r,name=name:r.promote(name)})
        if name=="b":
            steps["enter b"] = lambda r:entered(r,Path(folder).parent,"b",2)
            steps["propose b from a"] = lambda r:r.propose("b",round=2,target="unseen",why="",training=dict(TRAINING,start=numbers(weights(folder,"a"))))
        for which in P.STAGES:
            steps[f"begin {name} {which}"] = lambda r,name=name,which=which:r.begin(name,which)
            for kind in ("better","unsafe"):
                steps[f"judge {name} {which} {kind}"] = lambda r,which=which,kind=kind,judge=judge:judge(r,which,kind)
    return steps


TINY = dict(SPLIT,cases=[dict(c,scenes=[[c["scenes"][0][0],"cup"]],repeats=n,layouts=["tabletop"]) for c,n in zip(SPLIT["cases"],(4,4,1))])
TINY_RULE = P.Rule(least_target=4,least_earlier=4,alpha=.5,margin=.9)     # the order of events is tested here, not the numbers
RULE = P.Rule(least_target=20,least_earlier=20,margin=.15)      # small samples keep the tests quick


def look(root):
    """What a fresh process sees: the active version and where each candidate stands."""
    r = registry(root,split=TINY,rule=TINY_RULE)
    try:
        active = r.active()
    except P.Refused as exc:
        assert exc.code=="not_installed"
        return (None,(),())
    held = r.weights().read_bytes()
    expected = b"first" if active["candidate"] is None else active["candidate"].encode()
    assert held==expected*50        # whole and the right one
    status = r.status()
    assert sum(v["active"] for v in status["versions"])==1
    assert active["candidate"] is None or status["candidates"][active["candidate"]]["state"]=="promoted"        # never a rejected parent
    assert r.audit()["problems"]==[]
    return active["candidate"],tuple(sorted((k,v["state"],v["incumbent"]) for k,v in status["candidates"].items())),tuple(v["candidate"] for v in status["versions"])


def test_every_order_of_events_with_a_crash_at_every_write(tmp_path, monkeypatch):
    """Walk every reachable state. In each, try every step, and stop it at every change it makes to the disk.

    After each stop a fresh process must see either the state before the step or the state after it, never a third one,
    and the same step must then finish or say that it already happened.
    """
    steps = operations(tmp_path/"in")
    start = tmp_path/"0"
    start.mkdir()
    seen,queue,number = {look(start):start},[start],itertools.count(1)
    crashes = moves = 0
    while queue:
        root = queue.pop()
        before = look(root)
        for name,step in steps.items():
            if name.startswith("judge") and "better" not in name and "a" not in name.split():
                continue        # one unsafe candidate is enough beside a good one
            trial = tmp_path/str(next(number))
            shutil.copytree(root,trial)
            with monkeypatch.context() as patch:
                faults = Faults(patch)
                try:
                    step(registry(trial,split=TINY,rule=TINY_RULE))
                except P.Refused:
                    faults.count = 0
            after = look(trial)
            if faults.count==0:
                assert after==before,(name,before,after)        # a refusal changes nothing
                shutil.rmtree(trial)
                continue
            moves += 1
            if after[0]!=before[0]:
                assert name.split()[0] in ("install","promote","rollback"),name
            # The rows of one stage are alike, so stop at the first few changes and the last ones.
            points = [n for n in range(1,faults.count+1) if n<4 or n>faults.count-4]
            for at,how in itertools.product(points,("before","half","after")):
                crashed = tmp_path/"crashed"
                shutil.copytree(root,crashed)
                with monkeypatch.context() as patch:
                    Faults(patch,at,how)
                    with pytest.raises(Crash):
                        step(registry(crashed,split=TINY,rule=TINY_RULE))
                crashes += 1
                found = look(crashed)
                assert found in (before,after),(name,at,how,found)
                try:
                    step(registry(crashed,split=TINY,rule=TINY_RULE))
                except P.Refused as exc:
                    assert found==after,(name,at,how,exc)
                if not name.startswith("rollback"):
                    assert look(crashed)==after,(name,at,how)
                shutil.rmtree(crashed)
            if after in seen:
                shutil.rmtree(trial)
            else:
                seen[after] = trial
                queue.append(trial)
    print(len(seen),"states",moves,"moves",crashes,"crashes")
    active = {s[0] for s in seen}
    assert active=={None,"a","b"} and len(seen)>60 and crashes>1000


def test_a_killed_process_leaves_one_active_version(tmp_path):
    """The same with a real process and a real kill, while it promotes and rolls back in a loop."""
    r = promoted(tmp_path)
    root = tmp_path/"registry"
    code = ("import sys;sys.path[:0]=[%r,%r]\nimport test_promotion as T\nfrom pathlib import Path\n"
            "r=T.registry(Path(%r))\nr.rollback('start')\nprint('go',flush=True)\n"
            "while True:\n try: r.rollback('x')\n except T.P.Refused: r._append('rolled_back',version=2,reason='test')\n")%(
                str(ROOT),str(ROOT/"tests"),str(root))
    for delay in range(6):
        child = subprocess.Popen([sys.executable,"-c",code],stdout=subprocess.PIPE,cwd=ROOT)
        assert child.stdout.readline()==b"go\n"
        try:
            child.wait(.03*delay+.01)
        except subprocess.TimeoutExpired:
            pass
        child.send_signal(signal.SIGKILL)
        child.wait()
        child.stdout.close()
        again = registry(root)
        assert again.active()["version"] in (1,2)
        again.weights()
        assert again.audit()["problems"]==[]
        if again.active()["version"]==1:
            again._append("rolled_back",version=2,reason="test")


def test_two_promotions_at_once_give_one_winner(tmp_path):
    r = installed(tmp_path)
    for name,number in (("r1",1),("r2",2)):
        candidate(r,tmp_path,name,number)
        stage(r,name,"evaluation")
        stage(r,name,"confirmation")

    def attempt(name):
        try:
            registry(tmp_path/"registry").promote(name)
            return name
        except P.Refused as exc:
            return exc.code
    with ThreadPoolExecutor(2) as pool:
        results = sorted(pool.map(attempt,("r1","r2")))
    assert results[1]=="stale_incumbent" and registry(tmp_path/"registry").active()["candidate"]==results[0]


# ---- hidden cases and simulator truth

def episode(**changes):
    return {**dict(schema=P.SCHEMA,id="d-1",rig="test-hand",rig_sha256="r"*64,scene=dict(seed=65_000_012,layout="pantry",station="kitchen",revision="s"*64),
                   request="Pick up the apple",family="apple",policy="a"*64,code="c"*64,verified=False,refused=False,failure="slip",stop=None,
                   attempts=2,recoveries=["slipped"],interventions=[dict(kind="disturbance",t_s=3.2,what="pulled from the hand")],
                   budget=P.BUDGET,used=dict(sim_seconds=14.1,attempts=2)),**changes}


@pytest.mark.parametrize("changes,code",[
    (dict(object_position=[1,2,3]),"unknown_field"),(dict(evidence=dict(distractor_contact=True)),"unknown_field"),
    (dict(used=dict(sim_seconds=1.,attempts=1,finger_force=12.)),"unknown_field"),
    (dict(scene=dict(seed=MARK_SEED,layout="pantry",station="kitchen",revision="s"*64)),"not_development"),
    (dict(scene=dict(seed=65_500_001,layout="pantry",station="kitchen",revision="s"*64)),"not_development"),
    (dict(family="prism"),"not_development"),(dict(request="Pick up the prism"),"not_development"),
    (dict(verified="yes"),"bad_record"),(dict(attempts=-1),"bad_record"),(dict(interventions=[dict(kind="x")]),"bad_record"),
])
def test_a_development_record_cannot_hold_truth_or_hidden_cases(tmp_path, changes, code):
    r = installed(tmp_path)
    refused(code,r.record_development,episode(**changes))
    assert r.development()==[]


def test_development_records_survive_a_torn_write_and_are_not_counted_twice(tmp_path):
    r = installed(tmp_path)
    r.record_development(episode())
    refused("bad_record",r.record_development,episode())
    with (tmp_path/"registry/development.jsonl").open("ab") as handle:
        handle.write(b'{"schema":1,"id":"d-2"')
    r = registry(tmp_path/"registry")
    r.record_development(episode(id="d-3",verified=True,failure=None))
    assert [e["id"] for e in r.development()]==["d-1","d-3"]


def two_rounds(tmp_path, noise):
    """A rejected first round, then the material a second proposal may see. ``noise`` changes only hidden evidence."""
    r = installed(tmp_path)
    r.record_development(episode())
    candidate(r,tmp_path,"r1")
    r.begin("r1","evaluation")
    for i,row in enumerate(rows(r,"r1","evaluation","same" if noise%2 else "unsafe")):
        if noise%2 and row["side"]=="candidate" and i<8*noise:
            row.update(verified=False,failure=MARK)
        r.add("r1","evaluation",row)
    assert not r.judge("r1","evaluation")["passed"]
    return r


def test_what_a_proposer_sees_does_not_depend_on_hidden_results(tmp_path):
    """Whatever happened on the hidden cases, the brief is the same as long as the decision is."""
    briefs = {json.dumps(two_rounds(tmp_path/str(n),n).brief(),sort_keys=True) for n in (0,1,2,3)}
    assert len(briefs)==1
    text = P.prompt(json.loads(briefs.pop()))
    assert MARK not in text and str(MARK_SEED)[:5] not in text and "rejected" in text
    assert "apple" in text and "slip" in text


SPY = """
import json,os,sys
from pathlib import Path
job,root,split = (Path(p) for p in sys.argv[1:4])
found,denied,text = [],0,json.dumps(dict(os.environ))+json.dumps(sys.argv[4:])
for base in (root,split.parent):
    for folder,_,names in os.walk(base):
        for name in names:
            try: text += Path(folder,name).read_text(errors="replace")
            except PermissionError: denied += 1
for name in ("log.jsonl","hidden/r1-evaluation.jsonl","hidden/r1-evaluation.json","development.jsonl"):
    try: (root/name).read_bytes(); found.append(name)
    except PermissionError: denied += 1
try: (root/"log.jsonl").open("ab"); found.append("wrote the log")
except PermissionError: pass
(job/"seen.json").write_text(json.dumps(dict(text=text,found=found,denied=denied)))
(job/"weights.pt").write_bytes(b"trained")
"""


def test_the_trainer_process_cannot_reach_hidden_material(tmp_path, monkeypatch):
    """A hostile trainer that searches the disk finds its own job and nothing planted elsewhere."""
    monkeypatch.setenv("PLANTED",MARK)
    r = two_rounds(tmp_path,1)
    split = tmp_path/"split"/"split.json"
    split.parent.mkdir()
    split.write_text(json.dumps(SPLIT))
    r.propose("r2",round=2,target="unseen",training=dict(TRAINING,start=r.active()["weights"]),why="reuse")
    job = r.job("r2")
    assert MARK not in "".join(p.read_text(errors="replace") for p in job.rglob("*") if p.is_file())
    assert (job/"start.pt").read_bytes()==b"first"*50
    assert set(json.loads((job/"job.json").read_text()))=={"robot","training"}
    spy = tmp_path/"spy.py"
    spy.write_text(SPY)
    ran = P.isolated([sys.executable,str(spy),str(job),str(r.root),str(split)],job,hide=(r.root,split.parent),seconds=60)
    seen = json.loads((job/"seen.json").read_text())
    assert MARK not in seen["text"]
    if ran["isolation"]=="sandbox":
        assert seen["found"]==[] and seen["denied"]>=4
        assert str(MARK_SEED) not in seen["text"]
    else:
        pytest.skip("No process sandbox on this system. The job folder and environment were checked.")


def test_a_trainer_that_overruns_its_budget_is_stopped(tmp_path):
    job = tmp_path/"job"
    job.mkdir()
    refused("over_budget",P.isolated,[sys.executable,"-c","import time;time.sleep(30)"],job,hide=(),seconds=1)
