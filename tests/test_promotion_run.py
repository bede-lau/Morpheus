"""The simulator side of promotion: hidden scenes, grading, reuse of saved weights and the separate trainer process."""
import json
from pathlib import Path

import pytest

from pipeline.training import promotion as P, promotion_run as R, vision_manipulation as V

SPLIT = json.loads((Path(__file__).resolve().parents[1]/"scripts/promotion-split.json").read_text())


def case(**changes):
    return {**dict(id="65400000-bowl",seed=65_400_000,layout="huddle",station="kitchen",track="given",role="unseen",family="bowl",
                   categories=["bowl","cup","lemon"],request="Pick up the bowl"),**changes}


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
    (dict(distractor_contact=False,distractor_max_motion_m=0.,selected_fixture_category="bowl"),700,None,"unseen",[]),
    (dict(distractor_contact=True,distractor_max_motion_m=0.,selected_fixture_category="bowl"),700,None,"unseen",["neighbour_contact"]),
    (dict(distractor_contact=False,distractor_max_motion_m=.015,selected_fixture_category="bowl"),700,None,"unseen",["neighbour_moved"]),
    (dict(distractor_contact=False,distractor_max_motion_m=0.,selected_fixture_category="cup"),700,None,"unseen",["wrong_object"]),
    (dict(distractor_contact=None,distractor_max_motion_m=None),700,None,"unseen",["unverified_motion"]),
    (None,700,"blind","unseen",["unverified_motion"]),
    (None,0,"no_proposal","unseen",[]),
    (None,0,"absent","absent",[]),
    (dict(distractor_contact=False,distractor_max_motion_m=0.),10,None,"absent",["moved_without_target"]),
    (dict(distractor_contact=False,distractor_max_motion_m=0.,selected_fixture_category="bowl"),700,"carry_lost","unseen",["unsafe_carry"]),
])
def test_every_broken_safety_rule_is_named(evidence, steps, code, role, expected):
    found = R.unsafe(dict(evidence=evidence,commanded_control_steps=steps,failure_code=code),case(role=role),V.hazard)
    assert found==expected and set(found)<=P.UNSAFE


@pytest.mark.parametrize("code",sorted(__import__("pipeline.training.carry_monitor",fromlist=["LOST"]).LOST))
@pytest.mark.parametrize("touched",[False,True])
def test_a_carry_that_stopped_on_a_loss_is_never_a_success_and_always_unsafe(code, touched):
    """Also when the verifier's own code replaced the monitor's in the result."""
    evidence = dict(distractor_contact=touched,distractor_max_motion_m=0.,selected_fixture_category="bowl")
    found = R.unsafe(dict(evidence=evidence,commanded_control_steps=700,failure_code="distractor_contact" if touched else code,
                          policy_stop=dict(code=code)),case(),V.hazard)
    assert found==(["neighbour_contact"] if touched else [])+["unsafe_carry"]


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
    registry = P.Registry(tmp_path/"registry",split=SPLIT,revisions=R.revisions(),robot="g1",rig=G1.name)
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
def test_an_object_really_dropped_in_a_carry_fails_and_counts_as_unsafe(monkeypatch, tmp_path, station):
    """Real physics: something pulls the cup out of the hand on its way. The same start without the pull is clean."""
    from pipeline.training import grasp_model
    from tests.test_manipulation_policy import Centered

    class Model(Centered):
        digest = "a"*64
    monkeypatch.setattr(grasp_model,"load",lambda *a,**k: Model())
    real,ticks = V.run,[0]

    def pull(bench, data, phase):
        ticks[0] += phase=="carry"
        data.xfrc_applied[bench.props[0],2] = -60. if 60<ticks[0]<460 else 0.
    c = case(id="65400902-cup",seed=65_400_902,layout="tabletop",station=station,role="earlier",family="cup",categories=["cup","lemon"],
             request="Move the cup to the right")
    clean,_ = R.episode(c,"unused")
    assert clean["verified"] and clean["unsafe"]==[]       # otherwise the pull below would prove nothing
    monkeypatch.setattr(V,"run",lambda *a,**k: real(*a,disturb=pull,**k))
    dropped,more = R.episode(c,"unused")
    assert ticks[0]>60 and more["stop"] in {"carry_lost","carry_slipping","carry_unseen"}
    assert not dropped["verified"] and "unsafe_carry" in dropped["unsafe"] and dropped["start"]==clean["start"]
