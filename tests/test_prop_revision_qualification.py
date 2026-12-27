import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import local_props, semantic_lift as lift, semantic_scene
from pipeline.training import semantic_perception as perception
from pipeline.training.discovery_service import DiscoveryJobs
from pipeline.training.vision_perception import Estimate
from test_improved_props import ID, ORIGINAL, digest, install, props
from test_local_props import FACES, TETRA, glb, mesh_glb


SCRIPTS = Path(__file__).resolve().parents[1]/"scripts"
TASK = "Pick up the mug"


def test_offline_source_accepts_dense_mesh_without_raising_runtime_caps():
    importer = runpy.run_path(str(SCRIPTS/"import-improved-prop.py"))
    positions = np.resize(TETRA,(117_587,3))
    faces = np.resize(FACES,(97_684,3))
    doc,buf = mesh_glb(positions,faces,texture=True)
    source = glb(doc,buf)
    importer["validate_source"](source)
    with pytest.raises(ValueError,match="resource limit"):
        local_props._decode(source)
    for index,key in ((0,"MAX_SOURCE_VERTICES"),(1,"MAX_SOURCE_TRIANGLES")):
        count = doc["accessors"][index]["count"]
        doc["accessors"][index]["count"] = importer[key]*(3 if index==1 else 1)+1
        with pytest.raises(ValueError,match="resource limit"):
            importer["validate_source"](glb(doc,buf))
        doc["accessors"][index]["count"] = count


@pytest.mark.parametrize("selection",["original","improved","sha"])
def test_cli_and_service_use_same_revision_for_preview_search_held_and_reuse(
        props,monkeypatch,capsys,selection):
    cli = runpy.run_path(str(SCRIPTS/"qualify-semantic-lift.py"))["main"]
    repair = install()["improved_sha256"]
    requested = repair if selection=="sha" else selection
    expected = digest(ORIGINAL) if selection=="original" else repair
    seen = []
    def inspect(categories,revision):
        loaded = semantic_scene.scene(6,categories=categories,prop_revision=revision)
        assert semantic_scene.revisions(loaded)=={ID:expected}
        return {ID:expected}

    def preview(seed,*,layout,categories,prop_revision):
        seen.append(("preview",inspect(categories,prop_revision)))
        return {"rgb":b"png"},None,None

    def nominal(task,scene,skill,**kwargs):
        revisions = inspect(scene["categories"],scene["prop_revision"])
        seen.append(("reuse" if skill else "search",revisions))
        report = dict(success=True,frames=[],prop_revisions=revisions,segments=[],
                      camera_backdrop=dict(status="registered_scan",registered_kitchen=True))
        return skill or report,report,"frozen_replay" if skill else "search"

    def held(skill,*,scene,**kwargs):
        seen.append(("held",inspect(scene["categories"],scene["prop_revision"])))
        assert skill["prop_revisions"]=={ID:expected}
        return dict(passed=3,total=3,registered_kitchen_passed=3)

    monkeypatch.setattr(lift,"preview",preview)
    monkeypatch.setattr(lift,"nominal_lift",nominal)
    monkeypatch.setattr(lift,"revalidate",held)
    monkeypatch.setattr(lift,"save_skill",lambda *a,**k:None)
    saved = {}
    monkeypatch.setattr(lift,"load_skill",lambda *a:saved or None)
    cli_args = ["--props",ID,"--prop-revision",requested]
    assert cli([*cli_args,"--preview",str(props/"preview")])==0
    job = DiscoveryJobs(props)
    run = dict(task=TASK,seed=6,layout="tabletop",props=[ID],prop_revision=requested,progress={})
    for mode in ("search","reuse"):
        if mode=="reuse":
            saved["prop_revisions"] = {ID:expected}
            saved["segments"] = []
        assert cli([*cli_args,"--query",TASK,"--skill-library",str(props/"skills.json")])==0
        assert json.loads(capsys.readouterr().out)["cases"][0]["prop_revisions"]=={ID:expected}
        result = {}
        job._semantic(run,result,check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None,
                      control_counter=lift.ControlCounter())
        assert result["prop_revisions"]=={ID:expected}
    assert [mode for mode,_ in seen]==["preview","search","held","search","held","reuse","held","reuse","held"]


def test_invalid_cli_revision_and_exact_replay_mismatch_refuse(props,monkeypatch,capsys):
    cli = runpy.run_path(str(SCRIPTS/"qualify-semantic-lift.py"))["main"]
    with pytest.raises(SystemExit) as exc:
        cli(["--props",ID,"--prop-revision","../file.glb","--query",TASK])
    assert exc.value.code==2
    repair = install()["improved_sha256"]
    skill = dict(task=TASK,provenance=lift.PROVENANCE,categories=[ID],prop_revisions={ID:repair},
                 segments=[["hold","",0,0,0,0,40]],
                 visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1))
    monkeypatch.setattr(lift,"load_skill",lambda *a:skill)
    def unused(*args,**kwargs):
        pytest.fail("A mismatched revision must not reach recognition or motion")
    monkeypatch.setattr(lift,"_run",unused)
    assert cli(["--props",ID,"--prop-revision",digest(ORIGINAL),"--query",TASK,
                "--skill-library",str(props/"skills.json")])==1
    case = json.loads(capsys.readouterr().out)["cases"][0]
    assert case["failure_code"]=="prop_revision_mismatch" and case["no_motion"]
    with pytest.raises(semantic_scene.PropRevisionError):
        lift.evaluate_current(skill,seed=6,layout="tabletop",categories=[ID],prop_revision="original")


def test_default_unpinned_skill_transfers_across_scene_categories(monkeypatch):
    skill = dict(task=TASK,provenance=lift.PROVENANCE,categories=["cup"],
                 segments=[["hold","",0,0,0,0,40]],
                 visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1))
    def replay(task,seed,*,categories,reference,**kwargs):
        assert categories==["fish","cup"] and reference==skill["visual_reference"]
        assert "prop_revision" not in kwargs
        return [],dict(success=True),1
    monkeypatch.setattr(lift,"_run",replay)
    _,_,source = lift.nominal_lift(TASK,dict(seed=1,layout="tabletop",categories=["fish","cup"]),
                                   skill,control_counter=lift.ControlCounter())
    assert source=="frozen_replay"


def test_rediscovery_keeps_pinned_asset_bytes(props,monkeypatch):
    repair = install()["improved_sha256"]
    skill = dict(prop_revisions={ID:repair})
    monkeypatch.setattr(lift,"evaluate_current",lambda *a,**k:dict(success=False))
    def rediscover(task,*,categories,prop_revision,**kwargs):
        assert prop_revision==skill["prop_revisions"]
        return dict(prop_revisions=semantic_scene.revisions(
            semantic_scene.scene(6,categories=categories,prop_revision=prop_revision)))
    monkeypatch.setattr(lift,"discover",rediscover)
    _,run,source = lift.nominal_lift(TASK,dict(seed=6,layout="tabletop",categories=[ID]),
                                    skill,control_counter=lift.ControlCounter())
    assert source=="rediscovery" and run["prop_revisions"]=={ID:repair}


@pytest.mark.parametrize("selection,prior,repair,skip",[
    ("improved","legacy",True,"visual_mismatch"),
    ("improved","legacy",True,None),
    ("original","legacy",False,None),
    ("improved","legacy",False,None),
    ("improved","other_set",True,None),
    ("original","pinned_repair",True,None),
    ("improved","pinned_repair",True,None),
])
def test_new_discovery_uses_visual_gate_independent_of_revision_in_service_and_cli(
        props,monkeypatch,capsys,selection,prior,repair,skip):
    improved = install()["improved_sha256"] if repair else None
    revision = improved if selection=="improved" and repair else digest(ORIGINAL)
    skill = dict(task=TASK,provenance=lift.PROVENANCE,categories=[] if prior=="other_set" else [ID],
                 segments=[["hold","",0,0,0,0,40]],
                 visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1))
    if prior=="pinned_repair":
        skill["prop_revisions"] = {ID:improved}
    library = props/"skills.json"
    library.write_text(json.dumps({"saved":skill}))
    monkeypatch.setattr(lift,"load_skill",lambda *a:skill)
    seen = []

    def camera(query,seed,*,categories,prop_revision,reference=None,program=None,**kwargs):
        assert prop_revision=={ID:revision}
        assert semantic_scene.load_revision(ID,prop_revision).revision==revision
        assert lift._skill_references(library)=={lift.parse(TASK):skill["visual_reference"]}
        seen.append(program)
        if program is not None:
            assert reference==skill["visual_reference"] and program==skill["segments"]
            if skip:
                return [],dict(success=False,frames=[],reason="No visual match.",prop_revisions=prop_revision,
                               recognition={"reference_mismatch":True}),1
        else:
            assert skip and reference is None
        return [],dict(success=False,frames=[],reason="Camera refused.",prop_revisions={ID:revision}),1

    monkeypatch.setattr(lift,"_run",camera)
    job = DiscoveryJobs(props)
    run = dict(task=TASK,seed=6,layout="tabletop",props=[ID],prop_revision=selection,progress={})
    result = {}
    job._semantic(run,result,check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None,
                  control_counter=lift.ControlCounter())
    cli = runpy.run_path(str(SCRIPTS/"qualify-semantic-lift.py"))["main"]
    assert cli(["--props",ID,"--prop-revision",selection,"--query",TASK,"--skill-library",str(library)])==1
    case = json.loads(capsys.readouterr().out)["cases"][0]
    for report in (result,case):
        assert report["source"]==("search" if skip else "frozen_replay")
        assert report.get("reuse_skip_reason")==skip
        assert report["prop_revisions"]=={ID:revision}
        if selection=="improved" and not repair:
            assert report["prop_revision_diagnostics"]=={ID:"improved_unavailable_for_current_base"}
    assert seen==([skill["segments"],None]*2 if skip else [skill["segments"]]*2)


def test_current_scene_reuse_receives_only_camera_inputs(monkeypatch,tmp_path):
    task = TASK
    anchor = [1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1)
    other = [0.,1.]+anchor[2:]
    skill = dict(task=task,provenance=lift.PROVENANCE,categories=["local-old"],
                 prop_revisions={"local-old":"a"*64},
                 segments=[["hold","",0,0,0,0,40]],visual_reference=anchor)
    rgb = np.zeros((3,3,3),dtype=np.uint8)
    depth = np.ones((3,3))
    camera = dict(width=3,height=3)
    observations = []
    scenes = []

    def fixtures(seed,*,categories,prop_revision,**kwargs):
        scenes.append((categories,prop_revision))
        return [dict(asset=name,asset_revision=prop_revision[name],category=name) for name in categories]

    monkeypatch.setattr(semantic_scene,"scene",fixtures)
    monkeypatch.setattr(semantic_scene,"load_revision",lambda name,*args:
                        SimpleNamespace(revision=("b" if name=="local-mug" else "c")*64))
    model = SimpleNamespace(score=lambda crops,query:[.99 if not crop.any() else .0001 for crop in crops],
                            embed=lambda crops:[anchor if not crop.any() else other for crop in crops])
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(lift,"ManipulationBench",lambda *args,**kwargs:SimpleNamespace(model=None,visuals=()))
    monkeypatch.setattr(lift,"HeadCamera",lambda *args,**kwargs:None)

    def candidates(image,metric,calibration):
        observations.append((image.tobytes(),metric.tobytes(),calibration.copy()))
        target = perception.Candidate(Estimate(perception.LABEL,pos_base=(.5,0.,.2)),np.zeros_like(image))
        if image.any():
            return (target,perception.Candidate(Estimate(perception.LABEL,pos_base=(.7,0.,.2)),image))
        return (target,)

    monkeypatch.setattr(perception,"discover_candidates",candidates)
    def trial(bench,plan,*,tracker,**kwargs):
        track = tracker(camera)
        assert track.reference==anchor and track.skill_references=={lift.parse(task):anchor}
        track.recognize(rgb,depth,0.,camera)
        assert track.error is None
        return dict(success=False,reason="Stop before motion.",perception={"blind":False},
                    recognition=track.selection),SimpleNamespace(depth=depth),()

    monkeypatch.setattr(lift,"_trial",trial)
    library = tmp_path/"skills.json"
    library.write_text(json.dumps({"saved":skill}))
    def run(categories):
        _,report,source = lift.nominal_lift(task,dict(seed=6,layout="tabletop",categories=categories,
                                                     skill_library=library,prop_revision="improved"),
                                             skill,new_discovery=True,control_counter=lift.ControlCounter())
        assert source=="frozen_replay" and report["commanded_control_steps"]==0
        return report

    first = run(["local-mug"])
    renamed = run(["local-renamed"])
    assert scenes[0]!=scenes[1]
    assert observations[0]==observations[1] and first["recognition"]==renamed["recognition"]
    rgb[0,0,0] = 1
    with_distractor = run(["local-distractor","local-renamed"])
    assert with_distractor["recognition"]["candidates"]==2
    assert with_distractor["recognition"]["proposal"]==first["recognition"]["proposal"]

    model.embed = lambda crops:[other]*len(crops)
    tracker = perception.SemanticTracker(camera,lift.parse(task),model.score,{},model.score,model.embed,anchor)
    tracker.recognize(rgb,depth,0.,camera)
    assert tracker.selection is None
    assert tracker.error.evidence["reference_mismatch"] is True
