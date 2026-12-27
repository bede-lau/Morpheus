"""Scenes for calibrating and testing recognition: the frame the selector sees, plus truth only the evaluator reads."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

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
                                                   **recognition_props.SIMREADY} else recognition_props.asset_id(kind)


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


def arrange(items, job):
    """Wide poses, and a second copy of the named object in place of another one."""
    from pipeline.training import semantic_scene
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
    truth = dict(names=[i["category"] for i in items],unhidden=unhidden,
                 visible=[int((shown==i+1).sum()) for i in range(len(items))])
    return frame.rgb,frame.depth,shown,camera,truth


def frame(job, scale=4):
    """``scale`` 4 is the first look (640x480), 8 a closer one (1280x960)."""
    fields = {k:job.get(k) for k in ("seed","layout","categories","wide","station","duplicate")}
    if scale!=4:
        fields["scale"] = scale
    path = WORK/"frames"/(hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()[:16]+".npz")
    if not path.exists():
        rgb,depth,shown,camera,truth = capture(job,scale)
        path.parent.mkdir(parents=True,exist_ok=True)
        part = path.with_suffix(".part.npz")
        np.savez_compressed(part,rgb=rgb,depth=depth,shown=shown,camera=json.dumps(camera),truth=json.dumps(truth))
        part.replace(path)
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
