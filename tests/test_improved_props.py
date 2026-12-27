from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch

import pytest
import numpy as np

from pipeline.training import local_props, semantic_lift, semantic_scene
from pipeline.training.vision_camera import HeadCamera
import test_discovery_service
from test_local_props import FACES, TETRA, glb, mesh_glb


ID = "local-mug"
PREFIX = test_discovery_service.PREFIX


def mesh(color, *, texture=False, offset=0.):
    return glb(*mesh_glb(TETRA+offset,FACES,color=color,texture=texture))


ORIGINAL = mesh((.2,.4,.6,1))
BETTER = mesh((.6,.4,.2,1))
NEW = mesh((.5,.4,.3,1))


def digest(data):
    return sha256(data).hexdigest()


def install(data=BETTER, *, replace=False):
    colors = local_props._decode(data)[2]
    return local_props.import_improved(ID,lambda original:(colors,{},None),replace=replace,
                                       created="2026-01-01T00:00:00Z",source_sha=digest(data),
                                       converter=dict(name="swatches",version="test",args={}))


@pytest.fixture
def props(tmp_path,monkeypatch):
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(tmp_path))
    (tmp_path/"Mug.glb").write_bytes(ORIGINAL)
    return tmp_path


def test_original_preserved_replacement_retains_old_revisions_and_stale_override_is_ignored(props,monkeypatch):
    manifest = install()
    better = manifest["improved_sha256"]
    assert manifest["original_sha256"]==digest(ORIGINAL)
    assert local_props.load(ID).revision==digest(ORIGINAL)
    assert local_props.load(ID,"improved").revision==better
    with pytest.raises(ValueError,match="--replace"):
        install(NEW)
    new = install(NEW,replace=True)["improved_sha256"]
    assert local_props.load(ID,"improved").revision==new
    assert local_props.load(ID,better).revision==better
    base = props/"Mug.glb"
    assert base.read_bytes()==ORIGINAL
    assert set(p.name for p in props.iterdir())=={"Mug.glb",".improved"}
    base.write_bytes(mesh((.1,.2,.3,1)))
    diagnostics = {}
    assert local_props.load(ID,"improved",diagnostics=diagnostics).revision==digest(base.read_bytes())
    assert diagnostics=={ID:"improved_unavailable_for_current_base"}
    assert local_props.load(ID,digest(ORIGINAL)).revision==digest(ORIGINAL)
    (props/"Cup.glb").write_bytes(ORIGINAL)
    with pytest.raises(ValueError,match="unavailable"):
        local_props.load("local-cup",better)
    separate = props/"other"
    separate.mkdir()
    (separate/"Mug.glb").write_bytes(ORIGINAL)
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(separate))
    with pytest.raises(ValueError,match="unavailable"):
        local_props.load(ID,better)
    assert local_props.load(ID,"improved").revision==digest(ORIGINAL)


@pytest.mark.parametrize("damage",["bad_base","oversized","converter","bad_output","symlink"])
def test_failed_import_does_not_publish(props,damage):
    base = props/"Mug.glb"
    outside = props/"outside"
    converted = local_props._decode(BETTER)[2]
    if damage=="bad_base":
        base.write_bytes(b"not a glb")
    elif damage=="oversized":
        converted = np.zeros((local_props.MAX_TRIANGLES+1,3),dtype=np.uint8)
    elif damage=="bad_output":
        converted = BETTER[:30]
    elif damage=="symlink":
        outside.mkdir()
        (props/".improved").symlink_to(outside,target_is_directory=True)
    expected = base.read_bytes()

    def convert(_):
        if damage=="converter":
            raise ValueError("converter refused input")
        return converted,{},None

    with pytest.raises((ValueError,OSError)):
        local_props.import_improved(ID,convert,source_sha=digest(BETTER),converter={},created="test")
    assert base.read_bytes()==expected
    assert not list(outside.glob("*"))
    assert not list((props/".improved").glob(f"{ID}/*"))


@pytest.mark.parametrize("damage",["truncated","wrong_hash","path","manifest_symlink","blob_symlink",
                                  "collision","wrong_count","oversized"])
def test_invalid_sidecars_use_original_or_refuse_exact_replay(props,damage):
    record = install()
    sidecar = props/".improved"/ID
    edited = record["improved_sha256"]
    blob = sidecar/(edited+".rgb")
    manifest = sidecar/(digest(ORIGINAL)+".json")
    if damage=="truncated":
        blob.write_bytes(blob.read_bytes()[:30])
    elif damage in ("wrong_hash","collision"):
        blob.write_bytes(ORIGINAL)
    elif damage=="path":
        manifest.write_text(json.dumps(dict(original_sha256=digest(ORIGINAL),improved_sha256="../../Mug")))
    elif damage in ("wrong_count","oversized"):
        data = blob.read_bytes()
        if damage=="oversized":
            data = b"0"*(local_props.MAX_COLOR_BYTES+1)
        else:
            size, = struct.unpack_from("<I",data)
            header = json.loads(data[4:4+size])
            header["faces"] -= 1
            new_header = json.dumps(header).encode()
            data = struct.pack("<I",len(new_header))+new_header+data[4+size:-3]
        edited = digest(data)
        blob.unlink()
        (sidecar/(edited+".rgb")).write_bytes(data)
        manifest.write_text(json.dumps(dict(original_sha256=digest(ORIGINAL),improved_sha256=edited)))
    else:
        target = manifest if damage=="manifest_symlink" else blob
        destination = props/target.name
        target.rename(destination)
        target.symlink_to(destination)
    diagnostics = {}
    assert local_props.load(ID,"improved",diagnostics=diagnostics).revision==digest(ORIGINAL)
    assert diagnostics=={ID:"invalid_improved_revision"}
    if damage not in ("path","manifest_symlink"):
        with pytest.raises(ValueError,match="unavailable"):
            local_props.load(ID,edited)
    if damage=="collision":
        with pytest.raises(ValueError,match="hash"):
            install()
        assert blob.read_bytes()==ORIGINAL


def test_saved_skill_pins_revisions_and_legacy_ignores_override(props,monkeypatch):
    improved = install()["improved_sha256"]
    task = "Pick up the mug"
    skill = dict(task=task,seed=6,layout="tabletop",categories=[ID],provenance=semantic_lift.PROVENANCE,
                 visual_reference=[1.]+[0.]*(semantic_lift.semantic_model.EMBEDDING_SIZE-1),
                 segments=[["hold","",0,0,0,0,40]])

    def recognition(query,seed,*,categories,layout,prop_revision=None,**kwargs):
        objects = semantic_scene.scene(seed,categories=categories,layout=layout,prop_revision=prop_revision)
        return [],dict(success=True,prop_revisions=semantic_scene.revisions(objects)),1

    monkeypatch.setattr(semantic_lift,"_run",recognition)
    assert semantic_lift.evaluate(skill)["prop_revisions"]=={ID:digest(ORIGINAL)}
    library = props/"skills.json"
    for revision in (digest(ORIGINAL),improved):
        skill["prop_revisions"] = {ID:revision}
        semantic_lift.save_skill(library,skill)
        saved = semantic_lift.load_skill(library,task)
        assert semantic_lift.evaluate(saved)["prop_revisions"]=={ID:revision}
    (props/"Mug.glb").write_bytes(NEW)
    assert semantic_lift.evaluate(saved)["prop_revisions"]=={ID:improved}
    (props/".improved"/ID/(improved+".rgb")).unlink()
    with pytest.raises(ValueError,match="unavailable"):
        semantic_lift.evaluate(saved)


@pytest.mark.parametrize("misaligned",[False,True])
def test_real_cli_reuses_swatches_without_writing_outside_archive(props,misaligned):
    pytest.importorskip("fast_simplification")
    pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    source = props/"source.tmp"
    source.write_bytes(mesh((1,1,1,1),texture=True,offset=.2 if misaligned else 0.))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,"-B",str(root/"scripts/import-improved-prop.py"),ID,str(source)],
                            env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(root),os.environ.get("PYTHONPATH","")))),
                            capture_output=True,text=True,timeout=60)
    if misaligned:
        assert result.returncode==1 and "bounds do not align" in result.stderr
        assert not (props/".improved").exists()
        return
    assert result.returncode==0,result.stderr
    revision = json.loads(result.stdout)
    assert not revision["converter"]["args"]["source_z_up"]
    assert local_props.load(ID,"improved").revision==revision["improved_sha256"]
    assert Path(revision["qa_image"]).read_bytes().startswith(b"\x89PNG")
    assert (props/"Mug.glb").read_bytes()==ORIGINAL
    assert set(p.name for p in props.iterdir())=={"Mug.glb","source.tmp",".improved"}


def test_face_color_revision_preserves_visual_and_collision_geometry_and_depth(props):
    install()
    benches = []
    for revision in (None,"improved"):
        objects = semantic_scene.scene(6,categories=[ID],prop_revision=revision)
        bench = semantic_lift.ManipulationBench(semantic_lift.goals("mug"),
                                                 dict(semantic_objects=objects,object={},hinge={}))
        data,_ = bench.reset()
        camera = HeadCamera(bench.model,kitchen=True,manipulating=True,visuals=bench.visuals,scale=4)
        benches.append((objects[0],bench,camera.capture(data,step=0,phase="preview")))
    (base,old,a),(repaired,new,b) = benches
    before,after = base["local_mesh"],repaired["local_mesh"]
    for field in ("vertices","triangles"):
        assert getattr(before,field).tobytes()==getattr(after,field).tobytes()
    assert before.factor==after.factor and base["asset_scale"]==repaired["asset_scale"]
    for field in ("mesh_vert","mesh_face","mesh_pos","mesh_quat","geom_size","geom_pos","body_mass"):
        assert getattr(old.model,field).tobytes()==getattr(new.model,field).tobytes()
    assert old.visuals[0][1].tobytes()==new.visuals[0][1].tobytes()
    assert after.colors.tobytes()==local_props._decode(BETTER)[2].tobytes()
    assert a.depth.tobytes()==b.depth.tobytes()
    assert a.rgb.tobytes()!=b.rgb.tobytes()
    assert (props/"Mug.glb").read_bytes()==ORIGINAL


class ImprovedPropRoutesTest(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = test_discovery_service.DiscoveryRoutesTest.asyncSetUp
    asyncTearDown = test_discovery_service.DiscoveryRoutesTest.asyncTearDown

    async def test_improved_launch_tries_legacy_visual_reuse_then_searches_on_mismatch(self):
        root = self.storage
        (root/"Mug.glb").write_bytes(ORIGINAL)
        task = "Pick up the mug"
        legacy = dict(task=task,provenance=semantic_lift.PROVENANCE,categories=[ID],
                      segments=[["hold","",0,0,0,0,40]],
                      visual_reference=[1.]+[0.]*(semantic_lift.semantic_model.EMBEDDING_SIZE-1))
        library = root/semantic_lift.LIBRARY_NAME
        library.write_text(json.dumps({"legacy":legacy}))

        def search(query,seed,*,prop_revision,skill_library,program=None,reference=None,**kwargs):
            assert semantic_lift._skill_references(skill_library)=={
                semantic_lift.parse(task):legacy["visual_reference"]}
            assert prop_revision=={ID:improved}
            if program is not None:
                assert program==legacy["segments"] and reference==legacy["visual_reference"]
                return [],dict(success=False,frames=[],reason="No visual match.",prop_revisions=prop_revision,
                               recognition={"reference_mismatch":True}),1
            assert reference is None
            return [],dict(success=False,frames=[],reason="Camera found no match.",
                           prop_revisions=prop_revision),1

        with patch.dict(os.environ,{"MORPHEUS_LOCAL_PROPS":str(root)}):
            improved = install()["improved_sha256"]
            with patch.object(semantic_lift,"_run",side_effect=search) as camera:
                reply = await self.client.post(PREFIX,json=dict(room="kitchen",task=task,props=[ID],
                                                               prop_revision="improved"))
                assert reply.status==202
                await self.jobs.task
                assert camera.call_count==2
        job = self.jobs.current
        assert job["source"]=="search" and job["reuse_skip_reason"]=="visual_mismatch"
        assert job["error"]=="Camera found no match." and job["prop_revisions"]=={ID:improved}
        assert job["commanded_control_steps"]==0

    async def test_original_and_opt_in_jobs_and_exact_replay(self):
        root = self.storage
        (root/"Mug.glb").write_bytes(ORIGINAL)
        with patch.dict(os.environ,{"MORPHEUS_LOCAL_PROPS":str(root)}):
            improved = install()["improved_sha256"]
            body = dict(room="kitchen",task="Pick up the mug",props=[ID],seed=6)
            uri = PREFIX+"/props/"+ID
            original = await self.client.get(uri)
            assert original.status==200
            original_body = await original.read()
            for revision in (digest(ORIGINAL),improved):
                exact = await self.client.get(uri,params={"revision":revision})
                assert exact.status==200
                assert ((await exact.read())==original_body)==(revision==digest(ORIGINAL))
            assert (await self.client.get(uri,params={"revision":"../Mug.glb"})).status==404
            assert (await self.client.post(PREFIX,json=dict(body,props=["../Mug.glb"],
                                                          prop_revision="improved"))).status==400

            def recognize(task,scene,skill,**kwargs):
                revisions = semantic_scene.revisions(semantic_scene.scene(
                    scene["seed"],layout=scene["layout"],categories=scene["categories"],
                    prop_revision=scene.get("prop_revision")))
                return None,dict(frames=[],success=False,prop_revisions=revisions),"search"

            with patch.object(semantic_lift,"nominal_lift",side_effect=recognize):
                for revision,options in ((digest(ORIGINAL),{}),(improved,{"prop_revision":"improved"}),
                                         (digest(ORIGINAL),{"prop_revision":"original"}),
                                         (improved,{"prop_revision":improved})):
                    preview = dict(room=body["room"],props=body["props"],seed=body["seed"],**options)
                    reply = await self.client.post(PREFIX+"/preview",json=preview)
                    assert reply.status==200
                    image = await reply.json()
                    assert image["rgb"].startswith("data:image/png;base64,")
                    if options:
                        assert image["prop_revisions"]=={ID:revision}
                    else:
                        assert "prop_revisions" not in image
                    response = await self.client.post(PREFIX,json=dict(body,**options))
                    assert response.status==202
                    await self.jobs.task
                    assert self.jobs.current["prop_revisions"]=={ID:revision}
                for invalid in (dict(prop_revision="../Mug.glb"),dict(prop_revision="0"*64),
                                dict(prop_revision=None),dict(props=["../Mug.glb"],prop_revision="improved")):
                    preview = {key:value for key,value in body.items() if key!="task"}
                    launch = await self.client.post(PREFIX,json=dict(body,**invalid))
                    reply = await self.client.post(PREFIX+"/preview",json=dict(preview,**invalid))
                    assert launch.status==reply.status==400
                    assert await launch.json()==await reply.json()
            (root/"Mug.glb").write_bytes(NEW)
            exact = await self.client.get(uri,params={"revision":digest(ORIGINAL)})
            assert exact.status==200 and await exact.read()==original_body
