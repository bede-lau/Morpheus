"""Scenes for calibrating and testing recognition: the frame the selector sees, plus truth only the evaluator reads."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
ROOT = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("MORPHEUS_CODE_ROOT",ROOT))      # another checkout, to compare its pipeline on the same scenes
sys.path[:0] = [str(CODE),str(ROOT/"scripts")]
import numpy as np

import recognition_props

WORK = ROOT/".morpheus/training/recognition"
CATALOGUE = ("fish","apple","water bottle","avocado","lemon","cup","sponge")
DEVELOPMENT = (*CATALOGUE,*recognition_props.DEVELOPMENT)
FIRST_DEVELOPMENT_SEED = 60000000
# Every kind of the two held-out sets that have been seen. Their scenes stay regression checks; new scenes are drawn here.
WIDER = (*DEVELOPMENT,*recognition_props.HELD_OUT,*recognition_props.SIMREADY,*recognition_props.FRESH)
FIRST_WIDER_SEED = 60001000
# The things of the first release. A room's own mug, cup and book are drawn as in the measured test rooms.
SPOKEN = {"room mug":"mug","room cup":"cup","room book":"book"}
RELEASE = ("cup","mug","sponge","bottle","water bottle","tape roll","box",*SPOKEN)
ALIKE = ({"cup","mug","room mug","room cup"},{"bottle","water bottle"},{"book","room book"})    # one word fits all of a group
FIRST_RELEASE_SEED,FIRST_RELEASE_TEST_SEED = 60004000,60005000
BOX_COLOURS = ((41,112,184),(176,132,86),(225,222,212),(186,44,40),(58,128,74),(235,190,60))
# The third held-out set, and the everyday things of the action policy's split, have been seen too.
POLICY = ("bottle","truck","tape roll","helmet","toy car","lantern","stereo","chair")
WIDEST = (*WIDER,*recognition_props.THIRD,*POLICY)
NEWEST = (*recognition_props.THIRD,*POLICY,*POLICY)         # twice, for more scenes of each
FIRST_NEWEST_SEED = 60003000


def props(kinds):
    """Export procedural objects and point the local prop loader at them. Call before the scene module is used."""
    folder = WORK/"props"
    kinds = [k for k in kinds if k not in (*CATALOGUE,*POLICY)]
    missing = [k for k in kinds if not (folder/(recognition_props.asset_id(k).removeprefix("local-")+".glb")).exists()]
    if missing:
        recognition_props.export(folder,missing)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(folder)


def asset(kind):
    return kind if kind in CATALOGUE or kind not in {**recognition_props.DEVELOPMENT,**recognition_props.HELD_OUT,**recognition_props.FRESH,**recognition_props.THIRD,
                                                   **recognition_props.SIMREADY,**recognition_props.MEASURED,"box":None} else recognition_props.asset_id(kind)


def development(count=480, kinds=None, first=FIRST_DEVELOPMENT_SEED):
    rng = np.random.default_rng(first)
    rows,bag = [],[]
    for i in range(count):
        size,group = (3,3,3,4,5,2)[i%6],[]
        while len(group)<size:
            if not bag:
                bag = list(rng.permutation(kinds or DEVELOPMENT))
            kind = str(bag.pop())
            if kind not in group:
                group.append(kind)
        rows.append(dict(seed=first+i,layout=("tabletop","pantry")[i//2%2],wide=bool(i%2),
                         station="workshop" if i%8==7 else "kitchen",categories=[asset(k) for k in group],
                         duplicate=group[0] if (i%5==4 if i<240 else i%2) else None))
    return rows


def release(count, first):
    """Every second scene holds only things of the release; the others mix one or two of them with other kinds."""
    rng = np.random.default_rng(first)
    bags = {True:[],False:[]}
    kinds = {True:RELEASE,False:tuple(k for k in WIDER if k not in RELEASE and k!="book")}
    def draw(ours, group):
        while True:
            if not bags[ours]:
                bags[ours] = [str(k) for k in rng.permutation(kinds[ours])]
            for i,kind in enumerate(bags[ours]):
                if kind not in group and not any(kind in same and same&set(group) for same in ALIKE):
                    return bags[ours].pop(i)
            bags[ours] = []
    rows = []
    for i in range(count):
        group = []
        for ours in (True,True,True) if i%2==0 else (True,False,False) if i%4==1 else (True,True,False,False):
            group.append(draw(ours,group))
        rows.append(dict(seed=first+i,layout=("tabletop","pantry")[i//2%2],wide=bool(i//4%2),station=("kitchen","workshop")[i//8%2],
                         categories=[asset(k) for k in group],duplicate=group[0] if i%6==5 else None))
    return rows


def measured(items, job):
    """Give the things of a measured room the size and look that the camera sees there, and a plain box one of a few colours."""
    from pipeline.room_shapes import model
    rng,changed = np.random.default_rng(job["seed"]+77),False
    for item in items:
        kind = item["category"]
        if kind in recognition_props.MEASURED:
            ident,size = recognition_props.MEASURED[kind]
            shape,colours = model(ident)
        elif item.get("asset")=="local-box":
            size = recognition_props.BOX
            shape = recognition_props.box((1.,1.,1.),None)[0]
            colours = np.tile(np.array(BOX_COLOURS[rng.integers(len(BOX_COLOURS))],np.uint8),(len(shape),1))
        else:
            continue
        changed = True
        item.update(scale=1.,asset_scale=max(size),triangles=((shape+(0,0,.5))*size).astype(np.float32),colours=colours)
    return changed


def arrange(items, job):
    """Wide poses, and a second copy of the named object in place of another one."""
    from pipeline.training import semantic_scene
    if measured(items,job) and not job.get("wide"):
        semantic_scene._place(items,semantic_scene._footprints(items),np.random.default_rng(job["seed"]+98))
    if job.get("wide"):
        rng = np.random.default_rng(job["seed"]+99)
        for item in items:
            item["yaw"] = float(rng.uniform(-math.pi,math.pi))
        semantic_scene._place(items,semantic_scene._footprints(items),rng)
    if job.get("duplicate"):
        target = next(i for i in items if i["category"]==job["duplicate"])
        other = next(i for i in items if i["category"]!=job["duplicate"])
        kept = dict(xy=other["xy"],yaw=other["yaw"])
        other.clear()
        other.update(target,**kept)
    return items


def capture(job, scale=4):
    """The first recognition frame, and which prop each pixel shows."""
    from pipeline.training import semantic_scene
    from pipeline.training.kitchen_manipulation_physics import STATIONS, ManipulationBench
    from pipeline.training.vision_camera import HeadCamera, mount
    from pipeline.training.vision_perception import WORK_VOLUMES
    items = arrange(semantic_scene.scene(job["seed"],categories=job["categories"],layout=job["layout"]),job)
    station = STATIONS[job.get("station","kitchen")]
    bench = ManipulationBench([dict(type="lift",description="object",min_height=.08)],
                              dict(semantic_objects=items,object={},hinge={},station=station.name),wrist_yaw=True)
    sensor = HeadCamera(bench.model,kitchen=station.kitchen,manipulating=True,visuals=bench.visuals,scale=scale,
                        pose=None if station.camera is None else mount(*station.camera))
    data,_ = bench.reset()
    frame = sensor.capture(data,step=0,phase="approach")
    owner = {geom:i for i,body in enumerate(bench.props) for geom in bench.parts[body]}
    body = {b:i for i,b in enumerate(bench.props)}
    sensor.kitchen = False
    meshes = tuple((g,t,np.full(3,owner[g]+1 if g in owner else 0,np.uint8)) for g,t,_ in sensor.meshes)
    visuals = tuple((b,t,np.full((len(t),3),body[b]+1,np.uint8)) for b,t,_ in sensor.visuals)
    def ids(meshes, visuals):
        sensor.meshes,sensor.visuals = meshes,visuals
        return sensor.capture(data,step=0,phase="approach").rgb[...,0].copy()
    shown = ids(meshes,visuals)
    unhidden = [int((ids(tuple(m for m in meshes if owner.get(m[0])==i),
                         tuple(v for v in visuals if body[v[0]]==i))==i+1).sum()) for i in range(len(items))]
    camera = dict(sensor.calibration,work_volume=WORK_VOLUMES["manipulation"],pixel_scale=sensor.pixel_scale)
    truth = dict(names=[SPOKEN.get(i["category"],i["category"]) for i in items],unhidden=unhidden,
                 visible=[int((shown==i+1).sum()) for i in range(len(items))])
    return frame.rgb,frame.depth,shown,camera,truth


def save_cache(path, **arrays):
    """Parallel renderers may finish the same scene. Never expose their partial files to readers."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        part = Path(stream.name)
        try:
            np.savez_compressed(stream,**arrays)
            stream.close()
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)


def frame(job, scale=4):
    """``scale`` 4 is the first look (640x480), 8 a closer one (1280x960)."""
    fields = {k:job.get(k) for k in ("seed","layout","categories","wide","station","duplicate")}
    if scale!=4:
        fields["scale"] = scale
    path = WORK/"frames"/(hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()[:16]+".npz")
    if not path.exists():
        rgb,depth,shown,camera,truth = capture(job,scale)
        save_cache(path,rgb=rgb,depth=depth,shown=shown,camera=json.dumps(camera),truth=json.dumps(truth))
    with np.load(path,allow_pickle=False) as saved:
        return (saved["rgb"],saved["depth"],saved["shown"],json.loads(str(saved["camera"])),json.loads(str(saved["truth"])))


def owner(candidate, shown, camera):
    """Evaluator only: the prop most of a proposal's pixels belong to, or -1."""
    from pipeline.training.semantic_ranking import _pixels
    return int(np.bincount(shown[_pixels(candidate,camera)]).argmax())-1


def clear_copies(truth, name):
    """Both copies are at least half visible and large enough to recognise."""
    pairs = [(v,u) for n,v,u in zip(truth["names"],truth["visible"],truth["unhidden"]) if n==name]
    return len(pairs)>1 and all(v>=100 and 2*v>=u for v,u in pairs)
