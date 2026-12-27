"""Pick the requested object with one calibrated score per visible depth proposal.

The camera draws objects in flat colour, so their shape shows only in depth. Each proposal is therefore shaded from its
own depth before SigLIP2 sees it. The request is scored against a list of rival names for the same crop, and scores are
centred on what this camera's crops look like in general. ``semantic_ranking.npz`` holds that centre, the encoded rival
names, a few weights and the threshold. ``scripts/calibrate-recognition.py`` fits them on development objects.
"""
from functools import lru_cache
from hashlib import sha256
import io
from pathlib import Path

import numpy as np

from . import room_pictures
from .semantic_request import parts

CALIBRATION = Path(__file__).with_name("semantic_ranking.npz")
RIVALS = Path(__file__).with_name("semantic_rivals.txt")
LIGHT = np.array([-.4,-.5,-1.])/np.linalg.norm([-.4,-.5,-1.])
MAX_STEP = .012         # m between neighbouring pixels of one surface
SCALE = 1.25            # crop side over the proposal's longer side
GREY = 150
TEMPLATES = ("{}","a photo of a {}.","a 3D render of a {}.","an icon of a {}.")
SAME = (("cup","mug"),("bag","purse"),("kettle","teapot"),("box","carton"),("glasses","sunglasses"),
        ("jug","pitcher"),("couch","sofa"),("bucket","pail"),("knife","blade"),("cloth","towel"))  # two names, one thing
# A second copy of the requested object. Its score is in centred similarity units, where a clear match reaches 7 to 10.
COPY_PIXELS = 60
COPY_SCORE = 5.                         # it matches the request by itself
COPY_LIKENESS = (.60,.20)               # it looks like the chosen object and has this share of its pixels
COPY_PARTIAL = (3.5,.35)                # it does both, less clearly
COPY_CONFIDENCE = .30                   # unless it looks the same, no rival name may explain it much better
ALONE_BONUS = 1.5                       # crops on plain grey score this much lower than crops in context
# A saved skill's own picture may stand in for a weaker name match, but never for a missing one.
REMEMBERED = (.90,.025)                 # similarity, and lead over every other proposal
REMEMBERED_CONFIDENCE = .10
NAMEABLE = 3.                           # below this a proposal is too unlike the request to be worth naming
MAX_CANDIDATES = 32
BATCH = 16


@lru_cache(maxsize=1)
def calibration():
    data = CALIBRATION.read_bytes()
    with np.load(io.BytesIO(data),allow_pickle=False) as saved:
        values = {k:saved[k] for k in saved.files}
    if tuple(values["names"])!=rivals() or tuple(values["templates"])!=TEMPLATES:
        raise ValueError("The recognition calibration is for other rival names. Run scripts/calibrate-recognition.py.")
    return dict(centre=values["centre"].astype(float),centre_alone=values["centre_alone"].astype(float),
                rivals=values["rivals"].astype(float),weights=values["weights"],threshold=float(values["threshold"]),
                digest=sha256(data).hexdigest())


def digest():
    """Identifies the fitted selector. Skills saved with another one are not reused."""
    return calibration()["digest"][:16]


@lru_cache(maxsize=1)
def rivals():
    lines = RIVALS.read_text(encoding="ascii").splitlines()
    return tuple(line for line in lines if line and not line.startswith("#"))


def _pixels(candidate, camera):
    transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    x,y,z = ((candidate.grasp_cloud[0]-transform[:3,3])@transform[:3,:3]).T
    return (np.rint(y/z*camera["fy"]+camera["cy"]).astype(int),np.rint(x/z*camera["fx"]+camera["cx"]).astype(int))


def _brightness(depth, mask, camera):
    """Lambert shading of the masked surface from its depth, between 0 and 1. Pixels without a normal get .8."""
    v,u = np.indices(depth.shape)
    z = np.where(mask,depth,0.)
    x0,y0 = camera["origin"]
    points = np.stack(((u+x0-camera["cx"])*z/camera["fx"],(v+y0-camera["cy"])*z/camera["fy"],z),axis=-1)
    dx,dy = np.zeros_like(points),np.zeros_like(points)
    across = np.diff(points,axis=1)*(mask[:,1:]&mask[:,:-1]&(np.abs(np.diff(z,axis=1))<=MAX_STEP))[...,None]
    down = np.diff(points,axis=0)*(mask[1:]&mask[:-1]&(np.abs(np.diff(z,axis=0))<=MAX_STEP))[...,None]
    dx[:,:-1] += across
    dx[:,1:] += across
    dy[:-1] += down
    dy[1:] += down
    normals = np.cross(dy,dx)
    length = np.linalg.norm(normals,axis=-1)
    good = mask&(length>0.)
    shade = np.full(depth.shape,.8)
    shade[good] = np.clip((normals[good]/length[good,None])@LIGHT,0.,1.)
    return shade


def views(candidate, rgb, depth, camera):
    """The shaded object in its surroundings, and the same object alone on grey."""
    ys,xs = _pixels(candidate,camera)
    height,width = depth.shape
    side = int(min(height,width,round(SCALE*(max(np.ptp(ys),np.ptp(xs))+1)+4)))
    top = int(np.clip(round((ys.min()+ys.max())/2-side/2),0,height-side))
    left = int(np.clip(round((xs.min()+xs.max())/2-side/2),0,width-side))
    window = np.s_[top:top+side,left:left+side]
    mask = np.zeros((side,side),dtype=bool)
    inside = (ys>=top)&(ys<top+side)&(xs>=left)&(xs<left+side)
    mask[ys[inside]-top,xs[inside]-left] = True
    lit = rgb[window]*(.35+.75*_brightness(depth[window],mask,dict(camera,origin=(left,top))))[...,None]
    lit = np.clip(np.rint(lit),0,255).astype(np.uint8)
    context,alone = rgb[window].copy(),np.full((side,side,3),GREY,np.uint8)
    context[mask] = alone[mask] = lit[mask]
    return context,alone


def rival_mask(query, names):
    """Which names may compete: not the request, not a wider or narrower form of it, and not another word for it."""
    words = set(query.replace("-"," ").split())
    same = {name for pair in SAME if words.intersection(pair) for name in pair}
    return np.array([not set(name.split())<=words and not words<=set(name.split()) and name not in same
                     for name in names])


def features(similarity, rival_similarity):
    """How well each proposal matches the request, and its margin over the best rival name."""
    return np.stack((similarity,similarity-rival_similarity.max(axis=1)),axis=1)


def copies(best, scores, likeness, pixels, confidence):
    """Other proposals that could also be the requested object."""
    large = pixels>=COPY_PIXELS
    alike = (likeness>=COPY_LIKENESS[0])&(pixels>=COPY_LIKENESS[1]*pixels[best])
    partial = (scores>=COPY_PARTIAL[0])&(likeness>=COPY_PARTIAL[1])
    found = large&(alike|((scores>=COPY_SCORE)|partial)&(confidence>=COPY_CONFIDENCE))
    found[best] = False
    return np.flatnonzero(found)


def remembered(similarity, limit=REMEMBERED[0]):
    """The proposal a saved picture clearly matches, or None."""
    best = int(np.argmax(similarity))
    rest = np.delete(similarity,best)
    lead = similarity[best]-rest.max() if len(rest) else np.inf
    return best if similarity[best]>=limit and lead>=REMEMBERED[1] else None


def decide(query, request, context, alone, pixels, fitted, *, modifier=None, memory=None):
    """Choose from image embeddings. Returns the index or None, a status, and the evidence for it.

    ``modifier`` is the text vector of the request without its head noun. It competes like a rival name, so a fish does
    not pass for a "fish-shaped spoon". ``memory`` is the proposal a saved picture matches.
    """
    allowed = rival_mask(query,rivals())
    names = [name for name,ok in zip(rivals(),allowed) if ok]
    encoded = fitted["rivals"][allowed]
    if modifier is not None:
        names,encoded = [*names,None],np.vstack((encoded,modifier))
    context = context-fitted["centre"]
    alone = alone-fitted["centre_alone"]
    similarity,others = 100.*context@request,100.*context@encoded.T
    rows = features(similarity,others)
    confidence = 1./(1.+np.exp(-(rows@fitted["weights"][:-1]+fitted["weights"][-1])))
    order = np.argsort(-confidence,kind="stable")
    best = int(order[0])
    evidence = dict(confidence=float(confidence[best]),runner_up=float(confidence[order[1]]) if len(order)>1 else 0.,
                    threshold=fitted["threshold"],similarity=float(similarity[best]),margin=float(rows[best,1]),
                    nearest_name=names[others[best].argmax()] if rows[best,1]<0. and similarity[best]>=NAMEABLE else None)
    if not confidence[best]>=fitted["threshold"]:
        if memory!=best or not confidence[best]>=REMEMBERED_CONFIDENCE:
            return None,"absent",evidence
        evidence["branch"] = "saved-picture"
    if modifier is not None and others[best,-1]>=similarity[best]:
        return None,"absent",evidence       # an avocado is not an "avocado sticker"
    unit = alone/np.maximum(np.linalg.norm(alone,axis=1,keepdims=True),1e-9)
    # The parked gripper's crop can contain the object, so a copy must also match on its own.
    own = np.minimum(similarity,100.*alone@request+ALONE_BONUS)
    rest = copies(best,own,unit@unit[best],pixels,confidence)
    evidence["copies"] = len(rest)
    return (None,"ambiguous",evidence) if len(rest) else (best,"selected",evidence)


def explain(query, status, evidence):
    """What the camera saw and what the person can try."""
    if status=="ambiguous":
        return (f'More than one object in view could be "{query}". '
                "Leave one of them in view, or ask for a detail that only one of them has.")
    if "margin" not in evidence:
        return f'"{query}" is absent: no separate object is visible. Move it into clear view.'
    seen = f' The closest object looks more like "{evidence["nearest_name"]}".' if evidence["nearest_name"] else ""
    return (f'"{query}" is absent or not recognisable in the camera view.{seen} '
            "Try its everyday name, or move it into clear view.")


def _embed(model, crops):
    return np.concatenate([model.embed(crops[i:i+BATCH]) for i in range(0,len(crops),BATCH)])


def select(candidates, query, rgb, depth, camera, model, *, reference=None, album=None):
    """The chosen proposal and its evidence, or None and the reason. Reads only the camera frame and the request.

    ``album`` (``room_pictures.Album``) holds pictures of the model that a person chose for this name. They count only when the
    name alone finds nothing, and the evidence then says ``matched_by="picture"``.
    """
    fitted = calibration()
    base = dict(query=query,method="calibrated",branch="calibrated",candidates=len(candidates),
                calibration=digest())
    visible = [c for c in candidates if c.grasp_cloud is not None and len(c.grasp_cloud[0])]
    if not visible:
        return None,dict(base,status="absent")
    if len(visible)>MAX_CANDIDATES:
        return None,dict(base,status="ambiguous",confidence=0.,runner_up=0.)
    crops = [v for c in visible for v in views(c,rgb,depth,camera)]
    embedded = _embed(model,crops).reshape(len(visible),2,-1)
    pixels = np.array([len(c.grasp_cloud[0]) for c in visible])
    modifier = parts(query)[1]
    alike = None if reference is None else _embed(model,[c.crop for c in visible])@np.asarray(reference,dtype=float)
    def ask(memory):
        return decide(query,model.describe(query,TEMPLATES),embedded[:,0],embedded[:,1],pixels,fitted,
                      modifier=model.describe(modifier,TEMPLATES) if modifier else None,memory=memory)

    index,status,evidence = ask(None if alike is None else remembered(alike))
    if album is not None and status=="absent":
        looks = album.alike([c.crop if c.foreground is None else c.foreground for c in visible],model)
        found = remembered(looks,room_pictures.ALIKE)
        if found is not None:
            index,status,evidence = ask(found)
        evidence["picture"] = dict(similarity=float(looks.max()),limit=room_pictures.ALIKE)
    if index is not None:
        evidence["matched_by"] = "picture" if evidence.get("branch")=="saved-picture" else "name"
    if alike is not None and index is not None:
        rest = np.delete(alike,index)
        rival = float(rest.max()) if len(rest) else -1.
        evidence["memory"] = dict(similarity=float(alike[index]),margin=float(alike[index]-rival))
    return None if index is None else visible[index],dict(base,**evidence,status=status)
