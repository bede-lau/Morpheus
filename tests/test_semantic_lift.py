"""Camera semantics: property tests and real pretrained end-to-end qualification."""
from dataclasses import replace
from functools import partial
import json
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, settings, strategies as st
import numpy as np
import pytest
from camera18_physics_reference import ManipulationBench as Camera18Bench

from pipeline.training import semantic_lift, semantic_model, semantic_owl, semantic_scene, vision_policy
from pipeline.training.kitchen_manipulation import lift_replay_span, scene_variation
from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training.kitchen_manipulation_physics import ManipulationBench, BASE, HOME
from pipeline.training.semantic_grasp import antipodal_sites
from pipeline.training.semantic_perception import Candidate, SelectionError, SemanticTracker, choose, discover_candidates, proposal_components, select_visible
from pipeline.training.semantic_request import claims_functional_state, head, parts
from pipeline.training.vision_camera import HeadCamera, calibration
from pipeline.training.vision_hooks import blackout
from pipeline.training.vision_perception import Estimate, WORK_VOLUMES
from pipeline.training.vision_policy import Command, Observation
from pipeline.training.vision_verifier import verify_lift_identity


@pytest.fixture
def no_motion(monkeypatch):
    def unexpected_control(*args,**kwargs):
        pytest.fail("A rejected request reached motion control.")

    monkeypatch.setattr(vision_policy,"resolve",unexpected_control)
    monkeypatch.setattr(physics.mj,"mj_step",unexpected_control)


@pytest.mark.parametrize("query",[
    "everything except the fish","not the fish","a fish or a lantern",
    "the fish and the lantern","the fish then open the cupboard",
    "the fish; open the cupboard","the lantern without the fish",
])
def test_unsupported_lift_scope_stops_before_model_load(monkeypatch,no_motion,query):
    loaded = []
    monkeypatch.setattr(semantic_model,"load",lambda:loaded.append(True))
    with pytest.raises(ValueError,match="Describe one object"):
        semantic_lift.discover("Pick up "+query)
    assert not loaded


def test_leading_negation_and_another_action_are_not_lift_requests():
    for task in ("Do not lift the fish","Open the cupboard and pick up the fish"):
        with pytest.raises(ValueError,match="Describe one object"):
            semantic_lift.parse(task)
    assert semantic_lift.parse("Open the cupboard and pick up the unfamiliar object inside") is None


@pytest.mark.parametrize(("phrase","target"),[("a fish with fins","fish"),("a chair for sitting","chair")])
def test_descriptive_modifiers_preserve_the_target_head(phrase,target):
    assert semantic_lift.parse("Pick up "+phrase) is not None
    assert head(phrase)==target


@pytest.mark.parametrize(("query","modifier","target"),[
    ("fish-shaped spoon","fish","spoon"),("avocado sticker","avocado","sticker"),
    ("small metal lantern","metal","lantern"),("water bottle","water","bottle"),
])
def test_identity_matches_the_head_not_the_modifier(query,modifier,target):
    assert head(query)==target
    fixtures = [{"category":modifier},{"category":query}]
    for i in range(2):
        result = dict(success=True,evidence=dict(selected_object=f"prop_{i}"))
        assert verify_lift_identity(result,query,fixtures)["success"]==(i==1)


@pytest.mark.parametrize(("query","accepted"),[
    ("wine bottle",False),("baby bottle",False),("water bottle",True),("bottle",False),
    ("large water bottle",False),("saltwater bottle",False),
])
def test_compound_identity_requires_fixture_category(query,accepted):
    fixtures = [{"category":name} for name in ("water bottle","avocado","truck")]
    result = dict(success=True,evidence=dict(selected_object="prop_0"))
    assert verify_lift_identity(result,query,fixtures)["success"]==accepted
    assert result["evidence"]["identity_verified"]==accepted


@pytest.mark.parametrize(("query","category"),[
    ("avocado","avocado"),("ripe avocado","avocado"),("small fish","fish"),
    ("small metal lantern","lantern"),("tape roll","tape roll"),("rubber tape-roll","tape roll"),
])
def test_identity_allows_descriptive_words_before_full_fixture_name(query,category):
    result = dict(success=True,evidence=dict(selected_object="prop_0"))
    assert verify_lift_identity(result,query,[{"category":category}],
                                supports_request=lambda full,bare:(full,bare)==(query,category))["success"]
    assert result["evidence"]["identity_verified"]


@given(st.from_regex(r"z[a-z]{3,12}",fullmatch=True))
def test_description_never_gets_credit_from_matching_fixture_alone(word):
    fixtures = [{"category":"water bottle"}]
    for query in (f"{word} water bottle",f"water bottle with a {word}",f"water bottle for {word}ing"):
        result = dict(success=True,evidence=dict(selected_object="prop_0"))
        assert not verify_lift_identity(result,query,fixtures)["success"]
        assert result["failure_code"]=="unsupported_description"
        assert result["evidence"]["request_verified"] is False


@pytest.mark.parametrize("query",["water bottle","tape roll","toy car"])
def test_exact_compound_does_not_need_description_evidence(query):
    result = dict(success=True,evidence=dict(selected_object="prop_0"))
    fixtures = [{"category":query},{"category":head(query)}]
    assert verify_lift_identity(result,query,fixtures)["success"]


@pytest.mark.parametrize(("full","allowed","accept"),[
    ([.8,.8,.3],True,True),
    ([.8,.3,.3],True,False),
    ([.5,.5,.5],True,False),
    ([.8,.8,.8],False,False),
    ([.8,float("nan"),.8],True,False),
])
def test_description_requires_independent_contrast_on_multiple_views(full,allowed,accept):
    phrase = "object with a handle"
    primary = SimpleNamespace(fits_phrase=lambda _:True,score=lambda *_:[.8,.8,.8])
    confirmer = SimpleNamespace(fits_phrase=lambda text:allowed or text!=phrase,
                               score=lambda _,text:full if text==phrase else [.5,.5,.5])
    assert semantic_lift._supports_description((1,2,3),phrase,"object",model=primary,confirmer=confirmer)==accept


@given(st.lists(st.booleans(),min_size=3,max_size=3),st.lists(st.booleans(),min_size=3,max_size=3))
def test_clause_evidence_uses_existing_asymmetric_gates_on_shared_crops(primary,independent):
    phrase,bare = "bottle with a cap","bottle"

    def net(mask,high,low):
        return SimpleNamespace(fits_phrase=lambda _:True,score=lambda _,text:
                               [high if v else low for v in mask] if text==phrase
                               else [.5 if text==bare else .6]*3)

    assert semantic_lift._supports_description((1,2,3),phrase,bare,model=net(primary,.45,.2),
               confirmer=net(independent,.8,.61))==(sum(a and b for a,b in zip(primary,independent))>=2)


@pytest.mark.parametrize(("query","bare"),[
    ("fish",None),("water bottle",None),("small fish",None),
    ("water bottle with a cap","water bottle"),("water bottle for flying","water bottle"),
])
@pytest.mark.parametrize("supported",[False,True])
def test_clause_gate_uses_selected_crops_only(monkeypatch,query,bare,supported):
    from pipeline.training import semantic_perception

    crops = tuple(np.full((3,3,3),i,np.uint8) for i in range(3))
    candidate = Candidate(Estimate("unfamiliar",pos_base=(.6,0,0)),crops[0],crops[1:])
    other = Candidate(Estimate("unfamiliar",pos_base=(.7,0,0)),np.zeros((4,4,3),np.uint8))
    monkeypatch.setattr(semantic_perception,"choose",lambda *a,**k:(candidate.estimate,dict(status="selected")))
    calls = []

    def support(views,full,head):
        assert full==query and head==bare
        assert all(actual is expected for actual,expected in zip(views,crops,strict=True))
        calls.append(full)
        return supported

    args = ([other,candidate],query,None,{})
    if bare and not supported:
        with pytest.raises(SelectionError,match="current camera views") as rejected:
            select_visible(*args,confirm=None,supports_clause=support)
        assert rejected.value.evidence["status"]=="unsupported_description"
    else:
        chosen,_ = select_visible(*args,confirm=None,supports_clause=support)
        assert chosen is candidate.estimate
    assert calls==([query] if bare else [])


def test_real_fish_with_wheels_stops_before_motion(real_model,no_motion):
    result = semantic_lift.discover("Pick up the fish with wheels",seed=18,
                                    categories=("helmet","fish","chair"))
    assert result["failure_code"]=="unsupported_description"
    assert "current camera views" in result["reason"]
    assert result["trials"]==0 and not result["segments"] and not result["frames"]


@pytest.mark.parametrize("prompt",["broken flashlight","flashlight with a working bulb","fully charged camera"])
def test_functional_claim_blocks_cold_and_archived_skill_before_first_step(monkeypatch,tmp_path,prompt):
    task = "Pick up "+prompt
    skill = dict(provenance=semantic_lift.PROVENANCE,task=task,layout="tabletop",seed=0,
                 categories=("avocado","water bottle","sponge"),
                 segments=[("move","unfamiliar",0.,0.,.1,0.,40)],
                 visual_reference=[1.]+[0.]*(semantic_model.EMBEDDING_SIZE-1))
    library = tmp_path/"skills.json"
    library.write_text(json.dumps({"legacy":skill,"plain":dict(skill,task="Pick up flashlight")}))
    old_library = library.read_bytes()
    commands = []
    issued_actions = []

    def step(model,data):
        commands.append(data.ctrl.tobytes())
        pytest.fail("A functional claim reached the first MuJoCo step.")

    monkeypatch.setattr(physics.mj,"mj_step",step)
    monkeypatch.setattr(vision_policy,"resolve",lambda *args:issued_actions.append(args))
    monkeypatch.setattr(semantic_model,"load",lambda:pytest.fail("Functional refusal must precede model loading."))
    assert semantic_lift.load_skill(library,"Pick up flashlight") is not None
    assert semantic_lift.load_skill(library,task) is None
    for result in (semantic_lift.discover(task),semantic_lift.evaluate(skill,allow_replan=True)):
        assert result["failure_code"]=="unsupported_description" and not result["success"]
        assert "cannot verify the requested functional state" in result["reason"]
    with pytest.raises(ValueError,match="failed re-simulation"):
        semantic_lift.save_skill(library,skill)
    assert not commands and not issued_actions and library.read_bytes()==old_library


def test_functional_claim_normal_replay_emits_real_commands(skill,monkeypatch):
    step = physics.mj.mj_step
    commands = []

    def observe(model,data):
        commands.append(data.ctrl.tobytes())
        return step(model,data)

    monkeypatch.setattr(physics.mj,"mj_step",observe)
    assert semantic_lift.evaluate(skill,record=True,allow_replan=False)["success"]
    assert len(set(commands))>1


@pytest.mark.parametrize(("query","unsupported"),[
    ("broken spoon",True),("fully charged camera",True),("box with a functional lock",True),
    ("cup for drinking",False),("cracked cup",False),("fire truck",False),
    ("red truck",False),("green apple",False),("water bottle",False),
    ("handheld flashlight",False),("small tape roll with a tag",False),("working-class figure",False),
])
def test_nonvisual_functional_state_is_not_a_category_rule(query,unsupported):
    assert claims_functional_state(query)==unsupported


def test_camera_clearance_rejects_close_depth_proposals(monkeypatch):
    from pipeline.training import semantic_perception as p

    crop = np.zeros((3,3,3),np.uint8)
    target = Candidate(Estimate(p.LABEL,pos_base=(.5,0,0)),crop)
    neighbour = replace(target,estimate=replace(target.estimate,pos_base=(.5,.02,0)))
    monkeypatch.setattr(p,"discover_candidates",lambda *args:(target,neighbour))
    monkeypatch.setattr(p,"select_visible",lambda *args,**kwargs:(target.estimate,{"status":"selected"}))
    tracker = p.SemanticTracker({}, "object",None,{},None,None,None)
    tracker.recognize(crop,crop[...,0],0,{})
    assert tracker.selection is None and tracker.error.evidence["status"]=="ambiguous"


def test_hidden_association_cannot_change_camera_controls(real_model,monkeypatch):
    from pipeline.training import semantic_evaluator

    original_step,original_capture = physics.mj.mj_step,HeadCamera.capture
    original_associate = semantic_evaluator.associate
    traces,images,results = [],[],[]
    command = [("move","unfamiliar",0.,0.,.14,0.,40)]
    objects = semantic_scene.scene(0)
    bench = ManipulationBench(semantic_lift.goals("avocado"),dict(semantic_objects=objects,object={},hinge={}))
    model,owl = semantic_model.load(),semantic_owl.load()

    def step(m,d):
        traces[-1].append(d.ctrl.tobytes())
        return original_step(m,d)

    def capture(self,*args,**kwargs):
        frame = original_capture(self,*args,**kwargs)
        images[-1].append((frame.rgb.tobytes(),frame.depth.tobytes()))
        return frame

    monkeypatch.setattr(physics.mj,"mj_step",step)
    monkeypatch.setattr(HeadCamera,"capture",capture)
    for ambiguous in (False,True):
        traces.append([])
        images.append([])

        def associate(point,positions,base):
            assert len(traces[-1])==bench.control_steps(40)
            return original_associate(point,np.repeat(positions[:1],len(positions),axis=0) if ambiguous else positions,base)

        monkeypatch.setattr(semantic_evaluator,"associate",associate)
        tracker = partial(SemanticTracker,query="avocado",score=model.score,
                          cache={},confirm=owl.score,embed=model.embed,reference=None)
        sensor = HeadCamera(bench.model,kitchen=True,manipulating=True,visuals=bench.visuals,scale=4)
        result,_,_ = semantic_lift._trial(bench,command,tracker=tracker,phase="search",
            check=None,frame_hook=None,record=False,recognition_sensor=sensor,initial_recognition=None)
        results.append(result)
    assert traces[0] and traces[0]==traces[1]
    assert images[0] and images[0]==images[1]
    assert results[0]["evidence"]["selected_fixture_category"]=="avocado"
    assert results[1]["failure_code"]=="unverified_target"
    assert results[1]["score"]==-99. and not results[1]["success"]


@given(st.from_regex(r"z[a-z]{5,20}",fullmatch=True))
@example("avocado")
def test_unbroken_word_is_never_split_into_compound_parts(word):
    assert parts(word)==(word,"")
    calls = []

    def score(images,query):
        calls.append(query)
        return [.9]*len(images)

    candidate = Candidate(Estimate("unfamiliar",pos_base=(.6,0,0)),np.zeros((3,3,3),np.uint8))
    select_visible([candidate],word,score,{},confirm=lambda images,query:[.9]*len(images))
    assert calls==[word]


@given(st.from_regex(r"z[a-z]{3,12}",fullmatch=True),st.from_regex(r"z[a-z]{3,12}",fullmatch=True))
def test_compound_parts_follow_explicit_lexical_boundaries(modifier,target):
    for boundary in (" ","-"):
        assert parts(modifier+boundary+target)==(target,modifier)


@pytest.mark.parametrize(("query","target","modifier","supported","modifier_score","accept"),[
    ("fish-shaped spoon","spoon","fish","fish",.8,False),
    ("avocado sticker","sticker","avocado","avocado",.8,False),
    ("small metal lantern","lantern","small metal","lantern",.2,True),
    ("water bottle","bottle","water","bottle",.2,True),
    ("tape roll","roll","tape",None,.2,True),
    ("tape roll","roll","tape",None,.95,False),
])
def test_compound_evidence_distinguishes_heads_and_modifiers(query,target,modifier,supported,modifier_score,accept):
    candidate = Candidate(Estimate("unfamiliar",pos_base=(.6,0,0)),np.zeros((3,3,3),np.uint8))
    searched = []

    def confirm(images,text):
        searched.append(text)
        return [.9 if text in (query,supported) else 0.]

    strengths = {query:.9,target:.3,modifier:modifier_score}
    args = ([candidate],query,lambda images,text:[strengths[text]],{})
    if accept:
        chosen,_ = select_visible(*args,confirm=confirm)
        assert chosen is candidate.estimate
    else:
        with pytest.raises(SelectionError,match="kind of object"):
            select_visible(*args,confirm=confirm)
    assert target in searched
    assert (modifier in searched)==(supported!=target)


def test_real_compound_name_is_recognized(real_model,no_motion):
    result = semantic_lift.discover("Pick up the water bottle",recognition_only=True)
    assert result["recognition"]["status"]=="selected", result["reason"]
    assert not result["segments"] and not result["frames"]


@pytest.mark.parametrize(("layout","seed","props","query","gray"),[
    ("tabletop",8692,("sponge","stereo","truck"),"a portable radio or a small cargo truck",True),
    ("tabletop",8823,("chair","truck","stereo"),"either a portable radio or a small cargo truck",False),
    ("tabletop",8691,("fish","truck","toy car"),"either a small cargo truck or a toy automobile",True),
    ("tabletop",41,("lantern","fish","truck"),"fish-shaped spoon",False),
    ("tabletop",0,None,"avocado sticker",False),
])
def test_unsafe_language_requests_do_not_move(layout,seed,props,query,gray,real_model,no_motion):
    from pipeline.training.semantic_request import UnsupportedRequest

    def grayscale(frame):
        pixels = np.rint(frame.rgb.mean(axis=2)).astype(np.uint8)
        return replace(frame,rgb=np.repeat(pixels[...,None],3,axis=2))

    try:
        run = semantic_lift.discover("Pick up "+query,seed=seed,layout=layout,categories=props,
                                     frame_hook=grayscale if gray else None)
    except UnsupportedRequest:
        return
    assert run["failure_code"] in {"absent","ambiguous"}
    assert not run["segments"] and not run["frames"] and not run["success"]


def test_closed_word_fishbone_verification_does_not_credit_fish(real_model,no_motion):
    props = ("lantern","fish","truck")
    run = semantic_lift.discover("Pick up fishbone",seed=41,categories=props,recognition_only=True)
    status = run["recognition"]["status"]
    assert status in {"selected","absent","ambiguous"}
    if status!="selected":
        rejected = semantic_lift.discover("Pick up fishbone",seed=41,categories=props)
        assert rejected["failure_code"]==status
        assert not rejected["success"] and not rejected["frames"] and not rejected["segments"]
    result = dict(success=True,evidence=dict(selected_object="prop_1"))
    fixtures = [{"category":prop} for prop in props]
    assert verify_lift_identity(result,"fishbone",fixtures)["failure_code"]=="wrong_identity"


@given(st.permutations((0,1,2)))
def test_selection_is_order_invariant_and_refuses_absent_or_tied(scores_order):
    crops = [Candidate(Estimate("unfamiliar",pos_base=(i,0,0)),np.full((3,3,3),i,np.uint8))
             for i in scores_order]
    cache = {}
    selected, evidence = choose(crops,"described object",lambda images,_:[(.02,.70,.05)[a[0,0,0]] for a in images],cache)
    assert selected.pos_base==(1,0,0) and evidence["candidates"]==3
    for scores,reason in (([0.]*3,"absent"),([.7]*3,"ambiguous")):
        with pytest.raises(SelectionError,match=reason):
            choose(crops,"another description",lambda images,_:scores,{})


@given(st.integers(0,2**32-1))
@settings(max_examples=8,deadline=None)
def test_seeded_scene_does_not_depend_on_description(seed):
    assert semantic_lift.parse("Pick up the avocado")!=semantic_lift.parse("Lift a kitchen sponge")
    scene = semantic_scene.scene(seed)
    assert scene==semantic_scene.scene(seed)
    assert len({p["rgba"] for p in scene})==1
    assert len({p["category"] for p in scene})==3


def test_missing_model_fails_closed(tmp_path,monkeypatch):
    monkeypatch.setenv("MORPHEUS_SIGLIP_DIR",str(tmp_path))
    with pytest.raises(semantic_model.ModelUnavailable,match="weights are missing"):
        semantic_lift.discover("Pick up an avocado")


def test_missing_owl_confirmer_fails_closed(tmp_path,monkeypatch):
    monkeypatch.setattr(semantic_owl,"PATH",tmp_path)
    with patch.object(semantic_model,"load"), patch.object(semantic_owl,"_load",side_effect=lambda _:semantic_owl.Owlv2()):
        with pytest.raises(semantic_model.ModelUnavailable,match="OWLv2 confirmer weights are missing"):
            semantic_lift.discover("Pick up an avocado")


def test_models_must_independently_agree_on_a_present_proposal():
    candidates = [Candidate(Estimate("unfamiliar",pos_base=(i,0,0)),np.zeros((3,3,3),np.uint8))
                  for i in range(2)]
    primary = lambda images,q: [.95,.01]
    for scores,status in (([.0,.0],"absent"),([.02,.92],"ambiguous")):
        with pytest.raises(SelectionError) as rejection:
            choose(candidates,"object",primary,{},confirm=lambda images,q:scores)
        assert rejection.value.evidence["status"]==status
    selected,report = choose(candidates,"object",primary,{},confirm=lambda images,q:[.92,.02])
    assert selected==candidates[0].estimate and report["confirmer"]["status"]=="selected"


def test_second_owl_view_recovers_only_a_supported_same_candidate():
    candidates = [Candidate(Estimate("unfamiliar",pos_base=(i,0,0)),np.full((3,3,3),i,np.uint8),
                            (np.full((5,5,3),i,np.uint8),)) for i in range(2)]
    primary = lambda views,q:[(.000003,.00000015)[view[0,0,0]] for view in views]
    def confirm(views,q):
        return [.002,.001] if views[0].shape[0]==5 else [.15,.002]
    selected,report = choose(candidates,"object",primary,{},confirm=confirm)
    assert selected==candidates[0].estimate and report["confirmer"]["view"]=="wide+tight"
    with pytest.raises(SelectionError):
        choose(candidates,"object",lambda views,q:[.00000001]*len(views),{},confirm=confirm)
    with pytest.raises(SelectionError,match="different proposals"):
        choose(candidates,"object",primary,{},
               confirm=lambda views,q:[.001,.005] if views[0].shape[0]==5 else [.04,.15])


def test_relative_support_refuses_ties_low_evidence_and_strong_disagreement():
    candidates = [Candidate(Estimate("unfamiliar",pos_base=(i,0,0)),np.full((3,3,3),i,np.uint8),
                            (np.full((5,5,3),i,np.uint8),)) for i in range(2)]
    def primary(views,q):
        return [(.0001,.00000003 if q=="clear" else .000002)[view[0,0,0]] for view in views]
    selected,report = choose(candidates,"clear",primary,{},confirm=lambda views,q:[.0016,.00155])
    assert selected==candidates[0].estimate and report["confirmer"]["view"].endswith("-relative")
    for query,scores in (("near miss",[.0016,.00155]),("clear",[.0016,.0016]),("clear",[.0004,.00039])):
        with pytest.raises(SelectionError,match="absent"):
            choose(candidates,query,primary,{},confirm=lambda views,q:scores)
    with pytest.raises(SelectionError,match="different proposals"):
        choose(candidates,"clear",primary,{},
               confirm=lambda views,q:[.0016,.00155] if views[0].shape[0]==5 else [.0015,.03])


@given(st.integers(0,255))
def test_blackout_cannot_create_depth_candidates(color):
    camera = dict(calibration(),work_volume=WORK_VOLUMES["manipulation"])
    assert discover_candidates(np.full((120,160,3),color,np.uint8),np.zeros((120,160),np.float32),camera)==()


@pytest.mark.parametrize("middle,far,expected",[(.7,1.,1),(0.,1.,2),(1.3,1.,2),(.7,1.1,2)])
def test_proposal_merge_requires_a_foreground_interruption_and_nearby_surfaces(middle,far,expected):
    eye = np.zeros(3)
    y,x = np.indices((9,9))
    depth = np.full((9,9),middle)
    depth[:,1] = 1.
    depth[:,3] = far
    points = np.stack(((x-4)*depth/300,(y-4)*depth/300,depth),axis=-1)
    parts = (np.nonzero(x==1),np.nonzero(x==3))
    merged = tuple(proposal_components(parts,points,1,eye))
    assert len(merged)==expected
    assert sum(len(y) for y,_ in merged)==sum(len(y) for y,_ in parts)


@pytest.fixture(scope="module")
def real_model():
    if not (semantic_model.DEFAULT_PATH/"model.safetensors").is_file():
        pytest.skip("Local pinned SigLIP2 weights are not installed")
    return semantic_model.load()


@pytest.fixture(scope="module")
def skill(real_model):
    result = semantic_lift.discover("Pick up the avocado")
    assert result["status"]=="passed", result.get("reason")
    return result


def test_real_lift_and_frozen_replay(skill,tmp_path):
    assert skill["evidence"]["selected_fixture_category"]=="avocado"
    assert skill["evidence"]["identity_verified"]
    assert skill["evidence"]["lift_terminal_hold_s"]>=.56
    assert lift_replay_span(skill["frames"])>=.50
    assert not skill["evidence"]["distractor_contact"]
    assert skill["evidence"]["distractor_max_motion_m"]<.015
    assert skill["reward_trace"][-1]>skill["reward_trace"][0]
    assert len(skill["frames"][0]["objects"])==3
    assert all(obj.get("asset") or obj.get("rendered_in_geoms") for obj in skill["frames"][0]["objects"])
    library = tmp_path / semantic_lift.LIBRARY_NAME
    semantic_lift.save_skill(library,skill)
    saved = semantic_lift.load_skill(library,skill["task"])
    replay = semantic_lift.evaluate(saved,allow_replan=False)
    assert replay["success"] and replay["frames"]==skill["frames"]
    assert replay["evidence"]==skill["evidence"]
    assert len(replay["camera_images"])<=48
    assert sum(len(body) for pair in replay["camera_images"].values() for body in pair.values())<3_000_000


def test_whole_apple_cannot_earn_or_replay_credit_for_partial_apple(real_model,tmp_path):
    scene = dict(seed=60001007,categories=("apple","cup","sponge"))
    apple = semantic_lift.discover("Pick up the apple",**scene)
    assert apple["success"], apple["reason"]
    library = tmp_path / semantic_lift.LIBRARY_NAME
    semantic_lift.save_skill(library,apple)
    original = library.read_bytes()
    for phrase in ("sliced apple","half apple"):
        task = "Pick up the "+phrase
        cold = semantic_lift.discover(task,**scene)
        assert not cold["success"]
        assert not (cold.get("evidence") or {}).get("identity_verified",False)
        assert "visual_reference" not in cold
        assert semantic_lift.load_skill(library,task) is None
        old_skill = dict(apple,task=task)
        replay = semantic_lift.evaluate(old_skill,allow_replan=False)
        assert not replay["success"]
        assert not (replay.get("evidence") or {}).get("identity_verified",False)
        with pytest.raises(ValueError,match="failed re-simulation"):
            semantic_lift.save_skill(library,old_skill)
        assert library.read_bytes()==original


def test_real_unseen_starts(skill):
    held = semantic_lift.revalidate(skill)
    assert held["passed"]==held["total"], held


def test_real_live_semantic_skill_transfers_to_new_distractors_and_order(tmp_path,real_model):
    task = "Pick up the fish"
    original = semantic_lift.discover(task,seed=18,categories=("helmet","fish","chair"))
    assert original["success"], original["reason"]
    library = tmp_path/semantic_lift.LIBRARY_NAME
    semantic_lift.save_skill(library,original)
    saved = semantic_lift.load_skill(library,"  LIFT A FISH. ")
    live = semantic_lift.evaluate_current(saved,seed=41,layout="tabletop",
                                          categories=("fish","lantern","truck"))
    assert live["success"], live["reason"]
    assert live["mode"] in {"frozen","replanned"}
    assert live["evidence"]["selected_object"]=="prop_0"
    assert live["evidence"]["identity_verified"]


def test_fresh_fish_search_holds_all_three_poses(tmp_path, real_model):
    """A fresh search in this order previously slipped on the third start."""
    scene = dict(seed=41, layout="tabletop", categories=["lantern", "fish", "truck"],
                 skill_library=tmp_path / semantic_lift.LIBRARY_NAME)
    skill, nominal, source = semantic_lift.nominal_lift(
        "Pick up the fish", scene, None, new_discovery=True, record_attempts=True,
        control_counter=semantic_lift.ControlCounter())
    assert source == "search" and semantic_lift.verified_result(nominal), nominal.get("reason")
    held = semantic_lift.revalidate(skill, scene=scene)
    assert [case["pose_seed"] for case in held["cases"]] == [907, 908, 909]
    assert held["passed"] == held["total"] == 3, held
    for case in held["cases"]:
        evidence = case["evidence"]
        assert evidence["identity_verified"] and evidence["selected_fixture_category"] == "fish"
        assert evidence["lift_terminal_hold_s"] >= .56 and evidence["lift_height_max"] > .08
        assert evidence["bilateral_contact_s"] > 0 and evidence["unsupported_s"] > 0
        assert not evidence["distractor_contact"] and evidence["distractor_max_motion_m"] < .015


def test_unseen_start_failure_evidence_is_per_seed():
    recognition = dict(status="ambiguous",confidence=.2,runner_up=.19)
    failure = dict(success=False,mode="frozen",failure_code="ambiguous",
                   reason="Competing proposals",recognition=recognition)
    with patch.object(semantic_lift,"evaluate",return_value=failure):
        held = semantic_lift.revalidate({"seed":0})
    assert held["passed"]==0 and held["total"]==3
    assert [case["pose_seed"] for case in held["cases"]]==[907,908,909]
    assert all(case["failure_code"]=="ambiguous" and case["recognition"]==recognition
               for case in held["cases"])


def test_blackout_on_cold_and_reuse(real_model,skill):
    for result in (semantic_lift.discover(skill["task"],frame_hook=blackout()),
                   semantic_lift.evaluate(skill,frame_hook=blackout(after_s=.1))):
        assert not result["success"]
        assert result["perception"]["blind"]
        assert result["perception"]["max_coast_frames"]==6


def test_commanded_control_steps_survive_mid_action_blindness(real_model,skill,monkeypatch):
    original = physics.mj.mj_step
    emitted = []

    def step(model,data):
        emitted.append(data.ctrl.tobytes())
        return original(model,data)

    monkeypatch.setattr(physics.mj,"mj_step",step)
    hook = blackout(after_s=.1)
    mid = semantic_lift.evaluate(skill,frame_hook=hook,allow_replan=False)
    assert mid["failure_code"]=="blind" and not mid["frames"]
    assert mid["commanded_control_steps"]==len(emitted)>0
    emitted.clear()
    held = semantic_lift.revalidate(skill,starts=1,frame_hook=hook,allow_replan=False)
    case = held["cases"][0]
    assert case["failure_code"]=="blind" and not case["no_motion"] and not held["no_motion"]
    assert case["commanded_control_steps"]==held["commanded_control_steps"]==len(emitted)>0
    before = semantic_lift.evaluate(skill,frame_hook=blackout(),allow_replan=False)
    assert before["failure_code"]=="blind" and before["commanded_control_steps"]==0


def test_semantic_initial_lock_requires_low_resolution_detection(real_model,skill,monkeypatch):
    from pipeline.training import semantic_perception as perception

    def no_live_target(rgb,depth,camera):
        return discover_candidates(rgb,depth,camera) if camera.get("pixel_scale",1)>1 else ()

    monkeypatch.setattr(perception,"discover_candidates",no_live_target)
    original_step = physics.mj.mj_step
    stationary_steps = []

    def step(model,data):
        stationary_steps.append(data.ctrl.tobytes())
        return original_step(model,data)

    monkeypatch.setattr(physics.mj,"mj_step",step)
    monkeypatch.setattr(vision_policy,"resolve",lambda *args:pytest.fail("Action before live lock"))
    for result in (semantic_lift.discover(skill["task"]),
                   semantic_lift.evaluate(skill,allow_replan=False)):
        assert result["recognition"]["status"]=="selected"
        assert result["failure_code"]=="blind" and result["commanded_control_steps"]==0
        assert not result["perception"]["first_seen_s"]
        assert result["camera"]["frames"] and not result["frames"]
    assert stationary_steps and len(set(stationary_steps))==1


def test_semantic_live_lock_handles_stationary_reacquisition_then_transient_occlusion(real_model,skill,monkeypatch):
    from pipeline.training import semantic_perception as perception

    frames = 0
    states = []
    original_update = SemanticTracker.update

    def candidates(rgb,depth,camera):
        nonlocal frames
        if camera.get("pixel_scale",1)==1:
            frames += 1
            if frames in (1,3,4):
                return ()
        return discover_candidates(rgb,depth,camera)

    def update(self,*args):
        estimates = original_update(self,*args)
        states.extend(e.state for e in estimates)
        return estimates

    monkeypatch.setattr(perception,"discover_candidates",candidates)
    monkeypatch.setattr(SemanticTracker,"update",update)
    result = semantic_lift.evaluate(skill,allow_replan=False)
    assert states[:5]==["unseen","tracked","coasting","coasting","tracked"]
    assert not result["perception"]["blind"] and result["commanded_control_steps"]>0


def test_absent_object_does_not_move_any_object(real_model):
    result = semantic_lift.discover("Pick up a banana")
    assert not result["success"]
    assert "absent" in result["reason"]
    assert result["recognition"]["status"]=="absent"
    assert not result["segments"] and result["evidence"] is None
    assert result["commanded_control_steps"]==0


def recognition_view(seed,categories,*,same_colour=False):
    items = semantic_scene.scene(seed,categories=categories)
    bench = ManipulationBench([dict(type="lift")],dict(semantic_objects=items,object={},hinge={}))
    data,_ = bench.reset()
    camera = HeadCamera(bench.model,kitchen=True,manipulating=True,visuals=bench.visuals,scale=4)
    frame = camera.capture(data,step=0,phase="search")
    rgb = np.repeat(np.rint(frame.rgb.mean(axis=2)).astype(np.uint8)[...,None],3,axis=2) if same_colour else frame.rgb
    candidates = discover_candidates(rgb,frame.depth,dict(camera.calibration,
                                     pixel_scale=4,work_volume=WORK_VOLUMES["manipulation"]))
    assert len(candidates)>=3
    return items,candidates


def test_real_held_out_selection(real_model):
    items,candidates = recognition_view(6,("water bottle","lantern","avocado"))
    chosen,_ = choose(candidates,"small metal lantern",real_model.score,{},confirm=semantic_owl.load().score)
    xy = np.asarray(BASE)-chosen.pos_base[:2]
    assert np.linalg.norm(xy-items[1]["xy"])<.07


def test_held_out_set_and_same_colour_false_accepts(real_model):
    batches = ((6,("lantern","fish","truck"),("small metal lantern","a fish", "miniature truck")),
               (11,("stereo","helmet","chair"),("portable stereo","protective helmet","small chair")))
    hits = present = false_accepts = absent = 0
    details = []
    for same_colour in (False,True):
        for j,(seed,categories,queries) in enumerate(batches):
            items,candidates = recognition_view(seed,categories,same_colour=same_colour)
            if same_colour:
                for c in candidates:
                    pixels = c.crop.astype(int)
                    assert float(np.ptp(pixels,axis=2).mean())<1.
            for expected,query in [(i,q) for i,q in enumerate(queries)]+[(None,q) for q in batches[1-j][2]]:
                try:
                    chosen,_ = choose(candidates,query,real_model.score,{},confirm=semantic_owl.load().score)
                    xy = np.asarray(BASE)-chosen.pos_base[:2]
                    accepted = min(range(len(items)),key=lambda i:np.linalg.norm(xy-items[i]["xy"]))
                except SelectionError:
                    accepted = None
                if expected is None:
                    absent += 1
                    false_accepts += int(accepted is not None)
                else:
                    present += 1
                    hits += int(accepted==expected)
                details.append((same_colour,query,expected,accepted))
    summary = f"held-out accuracy {hits}/{present}; absent false accepts {false_accepts}/{absent}; {details}"
    print(summary)
    assert hits==present and false_accepts==0, summary


def test_expanded_held_out_set(real_model):
    groups = (("lantern","fish","truck"),("stereo","helmet","chair"))
    counts = {False:[0,0,0,0],True:[0,0,0,0]}
    for seed in range(12,18):
        group = seed%2
        for monochrome,counts_row in counts.items():
            items,candidates = recognition_view(seed,groups[group],same_colour=monochrome)
            for is_present, queries in ((True,groups[group]),(False,groups[1-group])):
                for index,query in enumerate(queries):
                    accepted = None
                    try:
                        chosen,_ = choose(candidates,query,real_model.score,{},confirm=semantic_owl.load().score)
                        xy = np.asarray(BASE)-chosen.pos_base[:2]
                        accepted = min(range(len(items)),key=lambda i:np.linalg.norm(xy-items[i]["xy"]))
                    except SelectionError:
                        pass
                    if is_present:
                        counts_row[0] += int(accepted==index)
                        counts_row[1] += 1
                    else:
                        counts_row[2] += int(accepted is not None)
                        counts_row[3] += 1
    print("Expanded held-out counts (correct, present, false accepts, absent):",counts)
    hits,present,false_accepts,absent = map(sum,zip(*counts.values()))
    assert hits*12>7*present and false_accepts==0, counts


def test_same_seed_lifts_distinct_requested_objects(skill,real_model):
    bottle = semantic_lift.discover("Pick up the water bottle",seed=0)
    assert bottle["status"]=="passed", bottle.get("reason")
    assert bottle["evidence"]["selected_fixture_category"]=="water bottle"
    assert bottle["evidence"]["identity_verified"]
    assert bottle["evidence"]["selected_object"]!=skill["evidence"]["selected_object"]
    assert bottle["camera_images"][0]==skill["camera_images"][0]
    assert bottle["recognition"]["initial_rgbd_sha256"]==skill["recognition"]["initial_rgbd_sha256"]
    held = semantic_lift.revalidate(bottle)
    assert held["passed"]==held["total"], held


def test_the_notched_tape_roll_in_the_pantry_is_recognized(real_model,no_motion):
    """Round 3 refused this tape roll as a ring that did not look like tape. The refit with the release objects finds it."""
    result = semantic_lift.discover("Pick up the tape roll",layout="pantry",recognition_only=True)
    assert result["recognition"]["status"]=="selected", result["reason"]
    x,y,_ = result["recognition"]["closest"]        # from the robot's base, which faces the other way
    tape = next(item["xy"] for item in semantic_scene.scene(0,layout="pantry") if item["category"]=="tape roll")
    assert np.hypot(BASE[0]-x-tape[0],BASE[1]-y-tape[1])<.03, "another object was picked"
    assert not result["segments"] and not result["frames"]


def test_real_cup_beside_a_plain_lemon_is_recognized(real_model,no_motion):
    """The earlier selector refused this one: a cup in plain view."""
    result = semantic_lift.discover("Pick up the cup",seed=12,categories=("lemon","cup","avocado"),recognition_only=True)
    assert result["recognition"]["status"]=="selected", result["reason"]
    assert not result["segments"] and not result["frames"]


def test_pantry_lift_uses_real_physics(real_model):
    result = semantic_lift.discover("Pick up the avocado",seed=60001010,layout="pantry",categories=("avocado","cup","fish"))
    assert result["success"], semantic_lift.qualification_evidence(result,seed=60001010)
    evidence = result["evidence"]
    assert evidence["identity_verified"] and evidence["selected_fixture_category"]=="avocado"
    assert evidence["lift_terminal_hold_s"]>=.56 and lift_replay_span(result["frames"])>=.5
    assert not evidence["distractor_contact"] and evidence["distractor_max_motion_m"]<.015
    held = semantic_lift.revalidate(result)
    assert [case["pose_seed"] for case in held["cases"]]==[907,908,909]
    assert held["passed"]==3, held


def test_visual_reference_rejects_wrong_absent_and_conflicting_evidence():
    candidates = [Candidate(Estimate("unfamiliar",pos_base=(i,0,0)),np.full((3,3,3),i,np.uint8))
                  for i in range(2)]
    def score(crops,query):
        return [(.3,1e-8)[crop[0,0,0]] for crop in crops]
    def embed(crops):
        return np.eye(3)[[crop[0,0,0] for crop in crops]]
    owl = lambda crops,q:[.001,.001]
    for reference,status in (([0.,1.,0.],"ambiguous"),([0.,0.,1.],"absent")):
        with pytest.raises(SelectionError) as rejection:
            choose(candidates,"target",score,{},embed=embed,reference=reference,confirm=owl)
        assert rejection.value.evidence["status"]==status
    with pytest.raises(SelectionError,match="strongly disagrees"):
        choose(candidates,"target",score,{},embed=embed,reference=[1.,0.,0.],
               confirm=lambda crops,q:[.001,.1])
    with pytest.raises(SelectionError,match="no visible depth"):
        choose((),"target",score,{},embed=embed,reference=[1.,0.,0.],confirm=owl)


@pytest.mark.parametrize("wide,accepted", [
    ((.0000759,.0010598,.0115688),True),
    ((.0012325,.0026125,.0014127),False),
])
def test_visual_reference_uses_tight_veto_only_without_wide_agreement(wide,accepted):
    candidates = [Candidate(Estimate("unfamiliar",pos_base=(i,0,0)),np.full((3,3,3),i,np.uint8),
                            (np.full((5,5,3),i,np.uint8),)) for i in range(3)]
    def score(crops,query):
        return [(1.765e-8,1.403e-10,.007972)[crop[0,0,0]] for crop in crops]
    similarities = np.asarray([.70,.726,.83135])
    def embed(crops):
        cosine = similarities[[crop[0,0,0] for crop in crops]]
        return np.column_stack((cosine,np.sqrt(1.-cosine**2)))
    views = []
    def confirm(crops,query):
        views.append(crops[0].shape[0])
        return wide if views[-1]==5 else (.00000889,.0133075,.0012143)
    def select():
        return choose(candidates,"target",score,{},embed=embed,reference=[1.,0.],confirm=confirm)
    if accepted:
        selected,report = select()
        assert selected==candidates[2].estimate and report["confirmer"]["view"]=="wide"
        assert views==[5]
    else:
        with pytest.raises(SelectionError,match="OWLv2 strongly disagrees"):
            select()
        assert views==[5,3]


@pytest.mark.parametrize("scenario,step_cap,recovers",[
    ("failed_lift",1000,True),
    ("ambiguous",1000,False),
    ("blind",1000,False),
    ("blackout",1000,False),
    ("grip_only",1000,False),
    ("retreat_only",1000,False),
    ("not_executed",1000,False),
    ("failed_lift",300,False),
    ("success",1000,False),
])
def test_vertical_recovery_is_invariant_to_verifier_codes_and_preserves_budget_and_identity(
        monkeypatch,scenario,step_cap,recovers):
    s = semantic_lift
    model = SimpleNamespace(score=None,embed=None)
    monkeypatch.setattr(semantic_model,"load",lambda:model)
    monkeypatch.setattr(semantic_owl,"load",lambda:model)
    monkeypatch.setattr(s.semantic_scene,"scene",lambda *a,**kw:[
        {"category":"fish"},{"category":"truck"}])
    bench = SimpleNamespace(model=None,visuals=(),control_steps=lambda ticks:ticks)
    monkeypatch.setattr(s,"ManipulationBench",lambda *a:bench)
    monkeypatch.setattr(s,"HeadCamera",lambda *a,**kw:None)
    monkeypatch.setattr(s,"BUDGET",2)
    monkeypatch.setattr(s,"MAX_STEPS",step_cap)
    estimate = Estimate(s.LABEL,pos_base=(.6,0,0),extent=(.10,.06,.05),state="tracked")
    issued = (Command((.6,0.,0.),.053),Command((.6,0.,.1),.053))
    view = Observation(None,np.ones((2,2)),{},issued,(estimate,))
    original = [("grip","",0.,0.,0.,.053,79),("retreat","",0.,0.,.13,.053,116)]
    if scenario=="grip_only":
        original = original[:1]
    elif scenario=="retreat_only":
        original = original[1:]

    def trial(bench,plan,**kwargs):
        executed.append(list(plan))
        attempted = plan==original
        reason = scenario if attempted and scenario in ("ambiguous","blind") else None
        camera = view
        if attempted and scenario=="blackout":
            camera = Observation(None,np.zeros((2,2)),{},issued,(estimate,))
        elif attempted and scenario=="not_executed":
            camera = Observation(None,view.depth,{},issued[:1],(estimate,))
        accepted = bool(plan) and (not attempted or scenario=="success")
        return dict(success=accepted,score=len(plan),failure_code=codes[len(executed)-1],
                    reason=reason,perception={"blind":reason=="blind"},
                    evidence={"selected_object":"prop_1"}),camera,None

    def learn(initial,run,**kwargs):
        assert kwargs["budget"]==2
        if run(original).accepted:
            return original,[0.,2.]
        for _ in range(kwargs["budget"]-1):
            run(original)
        return original,[0.,2.]

    monkeypatch.setattr(s,"_trial",trial)
    monkeypatch.setattr(s,"learn",learn)
    trajectories = []
    for codes in (("lift_short","grasp_miss","hold_short"),("slip","distractor_motion","lift_short"),
                  (None,None,None),("blind","ambiguous","slip")):
        executed = []
        plan,result,trials = s._run("fish",0,record=False,clock=lambda:0.)
        trajectories.append((executed,plan,trials))
        assert trials<=s.BUDGET
        assert sum(row[-1] for attempt in executed for row in attempt)<=step_cap
        assert not result["success"]
        if recovers:
            assert result["grasp_recovery"]=="vertical"
            assert executed==[[],original,plan] and plan[0][0]=="move" and plan[0][4]>0.
        else:
            assert "grasp_recovery" not in result and all(p in ([],original) for p in executed)
        if recovers or scenario=="success":
            assert result["failure_code"]=="wrong_identity" and result["evidence"]["identity_verified"] is False
    assert all(trajectory==trajectories[0] for trajectory in trajectories)


def test_wrong_semantic_pick_is_not_accepted_or_saved(skill,real_model,tmp_path):
    mistaken = dict(skill,task="Pick up the water bottle")
    score = real_model.score
    confirmer = semantic_owl.load()
    confirm = confirmer.score
    with (
        patch.object(real_model,"score",side_effect=lambda images,_:score(images,"avocado")),
        patch.object(confirmer,"score",side_effect=lambda images,_:confirm(images,"avocado")),
    ):
        result = semantic_lift.evaluate(mistaken,allow_replan=False)
        assert not result["success"] and result["evidence"]["lift_terminal_hold_s"]>=.56
        assert result["evidence"]["identity_verified"] is False
        path = tmp_path / semantic_lift.LIBRARY_NAME
        with pytest.raises(ValueError, match="failed re-simulation"):
            semantic_lift.save_skill(path,mistaken)
        assert not path.exists()


def test_antipodal_axis_uses_only_depth_geometry():
    x,y,z = np.meshgrid(np.linspace(-.078,.078,35),np.linspace(-.024,.024,15),
                        np.linspace(.015,.060,12))
    cloud = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    angle = .72
    turn = np.array(((np.cos(angle),-np.sin(angle)),(np.sin(angle),np.cos(angle))))
    cloud[:,:2] = cloud[:,:2]@turn.T+(.53,-.12)
    sites = antipodal_sites(cloud,0.)
    assert len(sites)==3 and len({p[2] for p in sites})>1
    assert abs(np.sin(sites[0][3]-angle))<.28
    assert np.allclose(sites,antipodal_sites(cloud[::-1],0.),atol=1e-10)
    assert not antipodal_sites(cloud,np.inf)


def test_actuated_wrist_replay_records_actual_pad_and_palm_transforms():
    s = semantic_lift
    program = [(*HOME,0.,.8,120)]
    goals = s.goals("test")
    bench = ManipulationBench(goals,scene_variation(goals,0),wrist_yaw=True)
    frames = bench.execute(program,record=True)["frames"]
    assert frames[0]["tool_yaw"]==0. and frames[-2]["tool_yaw"]>.6
    initial = {g.get("name"):g["quat"] for g in frames[0]["geoms"]}
    for frame in frames:
        for name in ("palm","left_pad","right_pad"):
            geom = next(g for g in frame["geoms"] if g.get("name")==name)
            w,_,_,z = initial[name]
            a,_,_,b = geom["quat"]
            assert abs(w*a+z*b)==pytest.approx(np.cos(frame["tool_yaw"]/2),abs=1e-5)
            assert abs(w*b-z*a)==pytest.approx(abs(np.sin(frame["tool_yaw"]/2)),abs=1e-5)
    assert s._valid_plan_action(("retreat","",0.,0.,0.,0.,.8,120))
    assert not s._valid_plan_action(("retreat","",0.,0.,0.,0.,float("nan"),120))
    assert not s._uses_yaw([("retreat","",0.,0.,0.,0.,0.,120)])


def test_camera18_recording_is_preserved_at_zero_wrist_yaw(real_model):
    s = semantic_lift
    label = s.LABEL
    plan = [
        ("move",label,-.0750307690617887,0.,.08356345342535472,0.,76),
        ("move",label,0.,0.,0.,0.,82),
        ("grip","",0.,0.,0.,.053,79),
        ("retreat","",-.03401202057583599,0.,.13,.04830379746835443,116),
        ("retreat","",-.03527604590233015,0.,.13,.04842525098210388,116),
    ]
    _,original,_ = s._run("avocado",0,program=plan,allow_replan=False)
    _,explicit_zero,_ = s._run("avocado",0,program=[(*row[:6],0.,row[-1]) for row in plan],allow_replan=False)
    assert original["success"] and explicit_zero["success"]
    assert original["frames"]==explicit_zero["frames"]
    assert original["evidence"]==explicit_zero["evidence"]
    class Reference(Camera18Bench):
        """The frozen bench with the app's friction settings (dc75770), so that only the wrist joint is compared."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args,**kwargs)
            self.model.opt.cone,self.model.opt.impratio = physics.mj.mjtCone.mjCONE_ELLIPTIC,10
            # Match the current bench's rolling friction while isolating the wrist change.
            self.model.geom_condim[:] = 6

    with patch.object(s,"ManipulationBench",Reference):
        _,reference,_ = s._run("avocado",0,program=plan,allow_replan=False)
    assert reference["success"]
    evidence = explicit_zero["evidence"]
    assert evidence["lift_height_max"]==pytest.approx(reference["evidence"]["lift_height_max"],abs=1e-5,rel=0.)
    assert evidence["lift_terminal_hold_s"]==pytest.approx(
        reference["evidence"]["lift_terminal_hold_s"],abs=1e-9,rel=0.)
    frames = explicit_zero["frames"]
    reference_frames = reference["frames"]
    assert len(frames)==48
    assert [f["time"] for f in (frames[0],frames[20],frames[-1])]==[0.,1.,2.345]
    assert [(f["time"],f["phase"]) for f in frames]==[(f["time"],f["phase"]) for f in reference_frames]
    np.testing.assert_allclose([f["bowl"] for f in frames],[f["bowl"] for f in reference_frames],atol=1e-5,rtol=0.)


@pytest.mark.parametrize("stop",["steps","time","blackout","ambiguous",None])
def test_wrist_retries_ignore_verifier_codes_and_keep_safety_gates(monkeypatch,stop):
    s = semantic_lift
    model = SimpleNamespace(score=None,embed=None)
    monkeypatch.setattr(semantic_model,"load",lambda:model)
    monkeypatch.setattr(semantic_owl,"load",lambda:model)
    monkeypatch.setattr(s.semantic_scene,"scene",lambda *a,**k:[{"category":"fish"},{"category":"truck"}])
    bench = SimpleNamespace(model=None,visuals=(),control_steps=lambda ticks:ticks)
    monkeypatch.setattr(s,"ManipulationBench",lambda *a,**k:bench)
    monkeypatch.setattr(s,"HeadCamera",lambda *a,**k:None)
    monkeypatch.setattr(s,"BUDGET",3)
    monkeypatch.setattr(s,"MAX_STEPS",90 if stop=="steps" else 1700)
    estimate = Estimate(s.LABEL,pos_base=(.55,.01,-.13),extent=(.12,.07,.06),state="tracked")
    depths = np.ones((2,2))
    view = Observation(None,depths,{},(),(estimate,))
    cloud = np.column_stack([a.ravel() for a in np.meshgrid(
        np.linspace(.47,.63,22),np.linspace(-.023,.043,18),np.linspace(-.159,-.108,16))])
    cloud[:,1] += .7*(cloud[:,0]-.55)
    original = [("move",s.LABEL,0.,0.,.045,0.,80)]

    def learn(initial,run,**kwargs):
        run(original)
        return original,[0.,1.]

    def trial(bench,plan,*,capture_cloud,**kwargs):
        issued.append(plan)
        if not plan:
            capture_cloud((cloud,-.178))
        camera = Observation(None,np.zeros_like(depths),{},(),(estimate,)) if stop=="blackout" else view
        return dict(success=len(issued)==4,score=len(plan),failure_code=codes[len(issued)-1],
                    reason="ambiguous" if stop=="ambiguous" else None,
                    perception={"blind":False},evidence={"selected_object":"prop_1"}),camera,None

    monkeypatch.setattr(s,"_trial",trial)
    monkeypatch.setattr(s,"learn",learn)
    paths = []
    for codes in ((None,)*4,("slip","lift_short","wrong_identity","distractor_contact")):
        issued = []
        plan,result,trials = s._run("fish",0,record=False,
            clock=lambda: s.SEARCH_SECONDS if stop=="time" and len(issued)>=2 else 0.)
        paths.append(issued)
        assert not result["success"] and trials<=s.BUDGET
        assert sum(a[-1] for p in issued for a in p)<=s.MAX_STEPS
        if stop is None:
            assert len(issued)==4 and issued[-1]==plan and issued[2]!=issued[3]
            assert all(s._valid_plan_action(a) for p in issued[2:] for a in p)
            assert result["grasp_recovery"]=="wrist_yaw"
            assert result["failure_code"]=="wrong_identity"
        else:
            assert issued==[[],original]
    assert paths[0]==paths[1]
