"""Offline GLB validation, scenery, RGB-D boundaries and real physics."""
from io import BytesIO
import json
import math
import struct
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import numpy as np
from PIL import Image
import pytest

from pipeline.training import local_props, semantic_lift, semantic_model, semantic_owl, semantic_perception, semantic_scene
from pipeline.training.kitchen_manipulation_physics import ManipulationBench
from pipeline.training.vision_camera import HeadCamera
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Observation


def glb(doc, payload):
    meta = json.dumps(doc).encode()
    meta += b" "*(-len(meta)%4)
    payload += b"\0"*(-len(payload)%4)
    return (struct.pack("<4sII",b"glTF",2,28+len(meta)+len(payload))
            +struct.pack("<I4s",len(meta),b"JSON")+meta+struct.pack("<I4s",len(payload),b"BIN\0")+payload)


def mesh_glb(pos, triangles, *, texture=False, color=(.27,.59,.75,1)):
    pos = np.asarray(pos,dtype="<f4")
    indices = np.asarray(triangles,dtype="<u2").ravel()
    payload = pos.tobytes()+indices.tobytes()
    primitive = {"attributes":{"POSITION":0},"indices":1,"material":0}
    pbr = {"baseColorFactor":list(color)}
    doc = dict(asset={"version":"2.0"},scene=0,scenes=[{"nodes":[0]}],nodes=[{"mesh":0}],
               meshes=[{"primitives":[primitive]}],materials=[{"pbrMetallicRoughness":pbr}],
               bufferViews=[dict(buffer=0,byteLength=pos.nbytes),
                            dict(buffer=0,byteOffset=pos.nbytes,byteLength=indices.nbytes)],
               accessors=[dict(bufferView=0,componentType=5126,count=len(pos),type="VEC3"),
                          dict(bufferView=1,componentType=5123,count=len(indices),type="SCALAR")])
    if texture:
        uv = np.column_stack((.5 + pos[:,0]*3.,.1 + pos[:,1]*8.)).astype("<f4")
        pixels = np.full((32,32,3),(89,180,201),np.uint8)
        pixels[:9] = (229,236,229)
        pixels[23:] = (203,224,225)
        image = BytesIO()
        Image.fromarray(pixels).save(image,format="PNG")
        payload += b"\0"*(-len(payload)%4)
        doc["bufferViews"].extend([dict(buffer=0,byteOffset=len(payload),byteLength=uv.nbytes),
                                   dict(buffer=0,byteOffset=len(payload)+uv.nbytes,byteLength=len(image.getvalue()))])
        doc["accessors"].append(dict(bufferView=2,componentType=5126,count=len(pos),type="VEC2"))
        primitive["attributes"]["TEXCOORD_0"] = 2
        doc.update(images=[dict(bufferView=3,mimeType="image/png")],textures=[dict(source=0)])
        pbr.update(baseColorFactor=[1,1,1,1],baseColorTexture={"index":0})
        payload += uv.tobytes()+image.getvalue()
    doc["buffers"] = [dict(byteLength=len(payload))]
    return doc,payload


def mug_glb():
    angles = np.arange(24)*math.tau/24
    sides = len(angles)
    points,faces = [],[]

    def tube(rings,closed=False):
        n = len(points)
        for ring in rings:
            points.extend(ring)
        for i in range(len(rings) if closed else len(rings)-1):
            for j in range(sides):
                a,b = n+i*sides+j,n+i*sides+(j+1)%sides
                c,d = n+((i+1)%len(rings))*sides+j,n+((i+1)%len(rings))*sides+(j+1)%sides
                faces.extend(((a,b,c),(b,d,c)))

    rings = [(r*np.cos(angles),np.full(sides,z),r*np.sin(angles))
             for r,z in ((.004,0),(.028,0),(.033,.063),(.027,.063),(.022,.009),(.004,.009))]
    tube([np.stack(r,axis=-1) for r in rings],closed=True)
    for inner in (0,5):
        center = len(points)
        points.append((0,rings[inner][1][0],0))
        faces.extend((center,inner*sides+j,inner*sides+(j+1)%sides) for j in range(sides))
    handle = []
    for angle in angles:
        r = .015+.004*np.cos(angles)
        handle.append(np.stack((.034+r*np.cos(angle),.033+r*np.sin(angle),.004*np.sin(angles)),axis=-1))
    tube(handle,closed=True)
    return glb(*mesh_glb(points,faces,texture=True))


def apple_glb():
    angles = np.arange(24)*math.tau/24
    n = len(angles)
    vertices, faces = [], []
    for rings in (
        ((.009,0),(.022,.004),(.033,.020),(.034,.038),(.031,.050),(.020,.059),(.004,.056)),
        ((.003,.052),(.002,.069)),
    ):
        start = len(vertices)
        for radius,z in rings:
            vertices.extend(zip(radius*np.cos(angles),np.full(n,z),radius*np.sin(angles)))
        for i in range(len(rings)-1):
            for j in range(n):
                a,b = start+i*n+j,start+i*n+(j+1)%n
                faces.extend(((a,b,a+n),(b,b+n,a+n)))
        for i in (0,len(rings)-1):
            center = len(vertices)
            vertices.append((0,rings[i][1],0))
            faces.extend((center,start+i*n+j,start+i*n+(j+1)%n) for j in range(n))
        if start==0:
            body_count = len(faces)
    doc,payload = mesh_glb(vertices,faces)
    stem_offset = body_count*3*2
    doc["materials"] = [{"pbrMetallicRoughness":{"baseColorFactor":color}}
                        for color in ((.76,.24,.10,1),(.28,.17,.07,1))]
    first = doc["accessors"][1]
    doc["accessors"].append(dict(first,byteOffset=stem_offset,count=first["count"]-body_count*3))
    first["count"] = body_count*3
    doc["meshes"][0]["primitives"].append({"attributes":{"POSITION":0},"indices":2,"material":1})
    return glb(doc,payload)


TETRA = np.array(((0,0,0),(1,0,0),(0,1,0),(0,0,1)),dtype=float)
FACES = ((0,1,2),(0,3,1),(1,3,2),(2,3,0))


@pytest.fixture
def mug(tmp_path,monkeypatch):
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(tmp_path))
    (tmp_path/"Mug.glb").write_bytes(mug_glb())
    return "local-mug"


@pytest.mark.parametrize("kind",["malformed","uri","oversized","nan","degenerate","bounds","cycle"])
def test_invalid_glb_stops_with_clear_error(tmp_path,monkeypatch,kind):
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(tmp_path))
    path = tmp_path/"Box.glb"
    points = TETRA.copy()
    if kind=="nan":
        points[0,0] = np.nan
    if kind=="degenerate":
        points[-1] = (1,1,0)
    doc,payload = mesh_glb(points,FACES)
    if kind=="uri":
        doc["buffers"][0]["uri"] = "outside.bin"
    if kind=="bounds":
        doc["accessors"][0]["count"] = local_props.MAX_VERTICES+1
    if kind=="cycle":
        doc["nodes"][0]["children"] = [0]
    path.write_bytes(b"invalid" if kind=="malformed" else glb(doc,payload))
    if kind=="oversized":
        with path.open("r+b") as stream:
            stream.truncate(local_props.MAX_BYTES+1)
    with pytest.raises(ValueError,match="Local GLB local-box:"):
        local_props.load("local-box")


def test_ids_do_not_accept_paths_or_symlinks(tmp_path,monkeypatch):
    root = tmp_path/"props"
    root.mkdir()
    source = tmp_path/"Box.glb"
    source.write_bytes(glb(*mesh_glb(TETRA,FACES)))
    (root/"Box.glb").symlink_to(source)
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(root))
    assert local_props.listing()=={}
    for path in ("local-box","../Box.glb",str(source),"https://example.invalid/Box.glb"):
        with pytest.raises(ValueError,match="asset ID"):
            local_props.load(path)
    with pytest.raises(ValueError,match="asset IDs"):
        semantic_scene.validate_categories(["../Box.glb"])


@settings(max_examples=40)
@given(st.floats(1e-4,1e4),st.tuples(*(st.floats(-100,100) for _ in range(3))))
def test_normalization_has_grounded_grasp_scale(length,offset):
    doc,payload = mesh_glb(TETRA*length+offset,FACES)
    _,triangles,_,_,factor = local_props._decode(glb(doc,payload))
    assert .075<=factor<=.11
    assert triangles[:,:,2].min()==0
    np.testing.assert_allclose(np.ptp(triangles,axis=(0,1)).max(),1.,atol=1e-6)
    np.testing.assert_allclose((triangles.min(axis=(0,1))+triangles.max(axis=(0,1)))[:2],0.,atol=1e-6)


def test_mug_rgbd_and_mass_come_from_geometry(mug):
    prop = local_props.load(mug)
    assert local_props.listing()=={mug:"mug"}
    assert len(np.unique(prop.colors,axis=0))>=2
    assert local_props.replay_glb(prop)[:4]==b"glTF"
    assert b'"uri"' not in local_props.replay_glb(prop)
    objects = semantic_scene.scene(0,categories=[mug])
    bench = ManipulationBench(semantic_lift.goals("mug"),dict(semantic_objects=objects,object={},hinge={}))
    data,_ = bench.reset()
    body, = bench.props
    assert bench.model.nmesh==1 and bench.model.body_mass[body]>0
    assert (bench.model.body_inertia[body]>0).all()
    camera = HeadCamera(bench.model,kitchen=True,manipulating=True,visuals=bench.visuals,scale=4)
    rendered = camera.capture(data,step=0,phase="preview")
    camera.visuals = ()
    background = camera.capture(data,step=0,phase="preview")
    assert np.count_nonzero(rendered.depth!=background.depth)>50
    assert np.count_nonzero(rendered.rgb!=background.rgb)>100


def images_glb(count, *, triangles=28_184, unused_width=12):
    faces = np.resize(FACES,(triangles,3))
    doc,payload = mesh_glb(TETRA,faces,texture=True)
    for index in range(1,count):
        image = BytesIO()
        Image.new("RGB",(unused_width,12),(index,2,3)).save(image,format="PNG")
        payload += b"\0"*(-len(payload)%4)
        doc["images"].append(dict(bufferView=len(doc["bufferViews"]),mimeType="image/png"))
        doc["textures"].append(dict(source=index))
        doc["bufferViews"].append(dict(buffer=0,byteOffset=len(payload),byteLength=len(image.getvalue())))
        payload += image.getvalue()
    doc["buffers"][0]["byteLength"] = len(payload)
    return glb(doc,payload)


def test_detailed_glb_only_decodes_used_base_color(monkeypatch):
    original = Image.Image.convert
    conversions = []

    def convert(image,*args,**kwargs):
        conversions.append(image.size)
        return original(image,*args,**kwargs)

    monkeypatch.setattr(Image.Image,"convert",convert)
    _,triangles,colors,_,_ = local_props._decode(images_glb(6))
    assert len(triangles)==len(colors)==28_184
    assert conversions==[(32,32)]


@pytest.mark.parametrize(("images","faces","width","message"),[
    (9,28_184,12,"eight embedded images or textures"),
    (6,28_184,1025,"texture size or frame limit"),
    (6,32_001,12,"resource limit"),
])
def test_detailed_glb_limits(images,faces,width,message):
    with pytest.raises(ValueError,match=message):
        local_props._decode(images_glb(images,triangles=faces,unused_width=width))


def test_aggregate_triangle_budget_is_unchanged(tmp_path,monkeypatch):
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(tmp_path))
    content = images_glb(8,triangles=32_000,unused_width=1024)
    ids = []
    for letter in "bcdefg":
        (tmp_path/f"box-{letter}.glb").write_bytes(content)
        ids.append("local-box-"+letter)
    scene = semantic_scene.scene(13,categories=ids[:5])
    assert sum(len(prop["local_mesh"].triangles) for prop in scene)==160_000
    with pytest.raises(ValueError,match="RGB-D triangle budget"):
        semantic_scene.scene(13,categories=ids)


def test_live_policy_boundary_does_not_see_local_label_or_mesh(mug,monkeypatch):
    seen = []
    def score(images,query):
        assert query=="avocado"
        assert all(isinstance(rgb,np.ndarray) and rgb.shape[-1]==3 for rgb in images)
        return [0.]*len(images)
    model = SimpleNamespace(score=score,embed=None)
    learn = semantic_lift.learn
    def audit(initial,*args,**kwargs):
        seen.append(initial.observation)
        return learn(initial,*args,**kwargs)
    monkeypatch.setattr(semantic_model,"load",lambda:model)
    monkeypatch.setattr(semantic_owl,"load",lambda:model)
    monkeypatch.setattr(semantic_lift,"learn",audit)
    result = semantic_lift.discover("Pick up the avocado",categories=[mug])
    assert result["failure_code"]=="absent" and not result["frames"]
    observation, = seen
    assert isinstance(observation,Observation)
    assert set(vars(observation))=={"rgb","depth","calibration","commands","estimates"}
    assert all(e.label==semantic_lift.LABEL for e in observation.estimates)


def test_real_local_apple_lift_replays_with_the_same_revision(tmp_path,monkeypatch):
    if not (semantic_model.DEFAULT_PATH/"model.safetensors").is_file():
        pytest.skip("Local pinned SigLIP2 weights are not installed")
    # The calibrated selector refuses this plain apple as a tomato (docs/RECOGNITION.md). This test is about replay.
    monkeypatch.setattr(semantic_perception,"SELECTOR","cascade")
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(tmp_path))
    (tmp_path/"Apple.glb").write_bytes(apple_glb())
    scene = dict(seed=56356,layout="tabletop",categories=["local-apple","cup","sponge"])
    task = "Pick up the apple"
    learned = semantic_lift.discover(task,**scene)
    assert learned["success"], learned["reason"]
    assert learned["evidence"]["identity_verified"] and not learned["evidence"]["distractor_contact"]
    assert learned["evidence"]["lift_height_max"]>=.08
    library = tmp_path/"skills.json"
    semantic_lift.save_skill(library,learned)
    result = semantic_lift.evaluate_current(semantic_lift.load_skill(library,task),
                                           allow_replan=False,**scene)
    assert result["success"] and result["mode"]=="frozen"
    assert result["frames"]==learned["frames"]
    assert result["frames"][0]["objects"][0]["asset_revision"]==local_props.load("local-apple").revision


def test_more_than_fifteen_small_props_fit_and_have_bounded_count(tmp_path,monkeypatch):
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS",str(tmp_path))
    content = glb(*mesh_glb(TETRA*.01,FACES))
    ids = []
    for letter in "bcdefghijklmnopqrstuvwxy":
        (tmp_path/f"box-{letter}.glb").write_bytes(content)
        ids.append("local-box-"+letter)
    objects = semantic_scene.scene(13,categories=ids[:16])
    assert len(objects)==16 and len({obj["xy"] for obj in objects})==16
    assert semantic_scene._fits(objects,semantic_scene._footprints(objects))
    with pytest.raises(ValueError,match="model budget"):
        semantic_scene.validate_categories(ids+ids)


def test_dense_recognition_keeps_global_runner_up_across_bounded_batches():
    s = semantic_perception
    candidates = [s.Candidate(Estimate(s.LABEL),np.full((2,2,3),i,np.uint8))
                  for i in range(16)]
    calls = []
    def score(images,query):
        return [.8 if int(rgb[0,0,0])==15 else 0. for rgb in images]
    def confirm(images,query):
        calls.append(len(images))
        return [.6 if int(rgb[0,0,0])==15 else .1 for rgb in images]
    selected,report = s.choose(candidates,"apple",score,{},confirm=confirm)
    assert selected is candidates[-1].estimate
    assert report["confirmer"]["runner_up"]==.1 and report["candidates"]==16
    assert calls==[6,6,4]


@pytest.mark.parametrize("texture",[False,True])
def test_wrong_json_types_anywhere_fail_with_value_error(texture):
    pos=[[0,0,0],[.05,0,0],[0,.05,0],[0,0,.05]]
    doc,payload=mesh_glb(pos,[[0,1,2],[0,1,3],[0,2,3],[1,2,3]],texture=texture)
    local_props._decode(glb(doc,payload))
    def paths(value,path=()):
        yield path
        items = value.items() if isinstance(value,dict) else enumerate(value) if isinstance(value,list) else ()
        for key,child in items:
            yield from paths(child,path+(key,))
    for path in list(paths(doc))[1:]:
        for replacement in ("x",3,-1,1.5,[],{},None,True,[1,2],{"a":1}):
            mutated = json.loads(json.dumps(doc))
            parent = mutated
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = replacement
            try:
                local_props._decode(glb(mutated,payload))
            except ValueError:
                pass
