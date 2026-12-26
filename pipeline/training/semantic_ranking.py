"""Pick the requested object with one calibrated score per visible depth proposal.

The camera draws objects in flat colour, so their shape shows only in depth. Each proposal is therefore shaded from its
own depth before SigLIP2 sees it. Scores are centred on what this camera's crops look like in general, and directions in
which crops of one and the same object vary are damped. The request is then compared with a list of rival names.
``semantic_ranking.npz`` holds the centre, the damping, the encoded rival names, a few weights and the threshold.
``scripts/calibrate-recognition.py`` fits them on development objects.

``select`` finds one named object, ``locate`` several in one view. A person can also show an object once or more
(``example``); it is then found by how it looked, which works for plain shapes that no name describes.
"""
from functools import lru_cache
from hashlib import sha256
import io
from pathlib import Path

import numpy as np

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
# Another proposal that could also be the requested object. Units of GAP and JOINT are log odds.
COPY_PIXELS = 60
COPY_LIKENESS = .30                     # it looks like the chosen object
COPY_GAP = 2.                           # or it nearly passes for the request itself
JOINT = 2.                              # one name of several may be this much weaker, if every other name is settled
# A saved skill's own picture may stand in for a weaker name match, but never for a missing one.
REMEMBERED = (.90,.025)                 # similarity, and lead over every other proposal
REMEMBERED_GAP = 2.
NAMEABLE = 1.3                          # below this a proposal is too unlike the request to be worth naming
MAX_CANDIDATES = 32
BATCH = 16


@lru_cache(maxsize=1)
def calibration():
    data = CALIBRATION.read_bytes()
    with np.load(io.BytesIO(data),allow_pickle=False) as saved:
        values = {k:saved[k] for k in saved.files}
    if tuple(values["names"])!=rivals() or tuple(values["templates"])!=TEMPLATES:
        raise ValueError("The recognition calibration is for other rival names. Run scripts/calibrate-recognition.py.")
    return dict({k:values[k].astype(float) for k in ("centre","centre_alone","damping","damping_alone","rivals")},
                weights=values["weights"],threshold=float(values["threshold"]),shown=values["shown"],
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


def damp(vectors, centre, damping):
    """Centre crop embeddings and shrink the directions in which crops of the same object differ."""
    vectors = vectors-centre
    return vectors-(vectors@damping.T)@damping


def unit(vectors):
    return vectors/np.maximum(np.linalg.norm(vectors,axis=-1,keepdims=True),1e-9)


def copies(best, margins, likeness, pixels):
    """Other proposals that could also be the requested object."""
    found = (pixels>=COPY_PIXELS)&((likeness>=COPY_LIKENESS)|(margins>=-COPY_GAP))
    found[best] = False
    return np.flatnonzero(found)


def remembered(similarity):
    """The proposal a saved picture clearly matches, or None."""
    best = int(np.argmax(similarity))
    rest = np.delete(similarity,best)
    lead = similarity[best]-rest.max() if len(rest) else np.inf
    return best if similarity[best]>=REMEMBERED[0] and lead>=REMEMBERED[1] else None


def decide(query, request, context, alone, pixels, fitted, *, modifier=None, memory=None, shown=None, slack=0.):
    """Choose from damped image embeddings. Returns the index or None, a status, and the evidence for it.

    ``modifier`` is the text vector of the request without its head noun. It competes like a rival name, so a fish does
    not pass for a "fish-shaped spoon". ``memory`` is the proposal a saved picture matches. ``shown`` holds damped
    pictures of the object that a person has shown. ``slack`` lowers the bar, in log odds.
    """
    allowed = rival_mask(query,rivals())
    names = [name for name,ok in zip(rivals(),allowed) if ok]
    encoded = fitted["rivals"][allowed]
    if modifier is not None:
        names,encoded = [*names,None],np.vstack((encoded,modifier))
    similarity,others = 100.*context@request,100.*context@encoded.T
    rows = features(similarity,others)
    bar = float(np.log(fitted["threshold"]/(1.-fitted["threshold"])))
    margins = rows@fitted["weights"][:-1]+fitted["weights"][-1]-bar     # log odds above the threshold
    by_name = margins
    if shown is not None and len(shown):
        slope,offset = fitted["shown"]
        margins = np.maximum(margins,slope*(unit(context)@unit(shown).T).max(axis=1)+offset)
    order = np.argsort(-margins,kind="stable")
    best = int(order[0])
    confidence = 1./(1.+np.exp(-np.clip(margins+bar,-50.,50.)))
    evidence = dict(confidence=float(confidence[best]),runner_up=float(confidence[order[1]]) if len(order)>1 else 0.,
                    threshold=fitted["threshold"],closest=best,similarity=float(similarity[best]),margin=float(rows[best,1]),
                    nearest_name=names[others[best].argmax()] if rows[best,1]<0. and similarity[best]>=NAMEABLE else None)
    if not margins[best]>=0.:
        if margins[best]>=-slack:
            evidence["branch"] = "joint"
        elif memory==best and margins[best]>=-REMEMBERED_GAP:
            evidence["branch"] = "saved-picture"
        else:
            return None,"absent",evidence
    if margins[best]>by_name[best]:
        evidence["branch"] = "shown"
    elif modifier is not None and others[best,-1]>=similarity[best]:
        return None,"absent",evidence       # an avocado is not an "avocado sticker"
    look = unit(alone)
    rest = copies(best,margins,look@look[best],pixels)
    evidence["copies"] = len(rest)
    return (None,"ambiguous",evidence) if len(rest) else (best,"selected",evidence)


def _place(evidence, visible):
    """Turn the best match's index into where it is, so a person can be asked whether it is the object."""
    if "closest" in evidence:
        evidence["closest"] = [float(v) for v in visible[evidence["closest"]].estimate.pos_base]
    return evidence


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


def _look(candidates, rgb, depth, camera, model, fitted):
    """Damped embeddings of every proposal: in context, and alone."""
    crops = [v for c in candidates for v in views(c,rgb,depth,camera)]
    embedded = _embed(model,crops).reshape(len(candidates),2,-1)
    return (damp(embedded[:,0],fitted["centre"],fitted["damping"]),
            damp(embedded[:,1],fitted["centre_alone"],fitted["damping_alone"]))


def example(candidate, rgb, depth, camera, model):
    """What to keep when a person points at a proposal and names it. Pass a list of these as ``examples``."""
    fitted = calibration()
    return _look([candidate],rgb,depth,camera,model,fitted)[0][0].tolist()


def _shown(examples):
    if not examples:
        return None
    values = np.asarray(examples,dtype=float)
    if values.ndim!=2 or not np.isfinite(values).all() or not np.linalg.norm(values,axis=1).all():
        raise ValueError("A shown object needs finite picture vectors from semantic_ranking.example.")
    return values


def _visible(candidates):
    return [c for c in candidates if c.grasp_cloud is not None and len(c.grasp_cloud[0])]


def _base(query, candidates):
    return dict(query=query,method="calibrated",branch="calibrated",candidates=len(candidates),calibration=digest())


def _ask(query, look, pixels, model, fitted, **options):
    modifier = parts(query)[1]
    return decide(query,model.describe(query,TEMPLATES),*look,pixels,fitted,
                  modifier=model.describe(modifier,TEMPLATES) if modifier else None,**options)


def select(candidates, query, rgb, depth, camera, model, *, reference=None, examples=None):
    """The chosen proposal and its evidence, or None and the reason. Reads only the camera frame and the request."""
    fitted = calibration()
    base,visible = _base(query,candidates),_visible(candidates)
    if not visible:
        return None,dict(base,status="absent")
    if len(visible)>MAX_CANDIDATES:
        return None,dict(base,status="ambiguous",confidence=0.,runner_up=0.)
    look = _look(visible,rgb,depth,camera,model,fitted)
    pixels = np.array([len(c.grasp_cloud[0]) for c in visible])
    alike = None if reference is None else _embed(model,[c.crop for c in visible])@np.asarray(reference,dtype=float)
    index,status,evidence = _ask(query,look,pixels,model,fitted,shown=_shown(examples),
                                 memory=None if alike is None else remembered(alike))
    if alike is not None and index is not None:
        rest = np.delete(alike,index)
        rival = float(rest.max()) if len(rest) else -1.
        evidence["memory"] = dict(similarity=float(alike[index]),margin=float(alike[index]-rival))
    return None if index is None else visible[index],dict(base,**_place(evidence,visible),status=status)


def settle(ask, names):
    """Decide several names together. ``ask(name, slack)`` is ``decide`` for one name.

    Two names never share an object. When every other name is settled, the last one may match a little less clearly.
    """
    found = {name:ask(name,0.) for name in names}
    open_names = [name for name in names if found[name][0] is None]
    if len(names)>1 and len(open_names)==1 and found[open_names[0]][1]=="absent":
        found[open_names[0]] = ask(open_names[0],JOINT)
    chosen = [index for index,_,_ in found.values() if index is not None]
    return {name:(None,"ambiguous",dict(evidence,shared=True)) if index is not None and chosen.count(index)>1
            else (index,status,evidence) for name,(index,status,evidence) in found.items()}


def locate(candidates, names, rgb, depth, camera, model, *, examples=None):
    """Find several named objects in one view: ``{name: (proposal or None, evidence)}``. Act only if none is None.

    ``examples`` maps a name to a list of ``example`` results.
    """
    names,fitted = list(dict.fromkeys(names)),calibration()
    visible = _visible(candidates)
    if not visible or len(visible)>MAX_CANDIDATES:
        return {name:select(candidates,name,rgb,depth,camera,model) for name in names}
    look = _look(visible,rgb,depth,camera,model,fitted)
    pixels = np.array([len(c.grasp_cloud[0]) for c in visible])
    shown = {name:_shown((examples or {}).get(name)) for name in names}
    found = settle(lambda name,slack:_ask(name,look,pixels,model,fitted,shown=shown[name],slack=slack),names)
    return {name:(None if index is None else visible[index],{**_base(name,candidates),**_place(evidence,visible),"status":status})
            for name,(index,status,evidence) in found.items()}
