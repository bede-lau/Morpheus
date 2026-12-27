"""Pick the requested object with one calibrated score per visible depth proposal.

The camera draws objects in flat colour, so their shape shows only in depth. Each proposal is therefore shaded from its
own depth before SigLIP2 sees it. Scores are centred on what this camera's crops look like in general, directions in
which crops of one and the same object vary are damped, and a small trained step moves crops towards their names.
The request is then compared with a long list of rival names.

There are three outcomes. A sure match in the first picture is taken. Otherwise the same camera takes a closer picture,
and both together either pass the bar or are refused with a reason. Only when nothing in view fits the request well
and the closest object fits no other name either, the answer is ``unsure``: a person can then point at the object.

``semantic_ranking.npz`` holds the fitted numbers and ``scripts/calibrate-recognition.py`` fits them.

``select`` finds one named object, ``locate`` several in one view. A person can also show an object once or more
(``example``); it is then found by how it looked, which works for plain shapes that no name describes.
"""
from functools import lru_cache
from hashlib import sha256
import io
import re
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
# Everything below is in the fitted log odds that a proposal is the requested object. Chosen on development scenes.
BAR = 0.                                # both pictures together must reach this before the arm may move
FIRST_LOOK = 2.                         # extra that the first picture needs to be enough by itself
UNSURE = -1.5                           # a refused request scoring above this could still be in view
UNNAMED = 3.0                           # and an object scoring below this for its own best name is not recognised at all
RESEMBLES = 3.                          # similarity any match needs, however little other names fit
ISOLATED_SHARE = .25                    # the object on grey contributes a second vote, without nearby objects
RIVAL_LEAD = .30                        # a larger lead for another name needs an explicit picture to overrule it
SELECTOR_VERSION = "context-and-isolated-v1"
# Another proposal that could also be the requested object.
COPY_PIXELS = 60
COPY_LIKENESS = .50                     # it looks like the chosen object
COPY_GAP = 1.                           # or it nearly passes for the request itself
FIRST_COPY = (.40,3.5)                  # the same two limits for the first picture, which only sends it to the second
JOINT = 1.                              # one name of several may be this much weaker, if every other name is settled
# A saved skill's own picture may stand in for a weaker name match, but never for a missing one.
REMEMBERED = (.90,.025)                 # similarity, and lead over every other proposal
REMEMBERED_GAP = 2.
CLOSER_STEP = .015                      # m a closer pixel may differ in depth from the first picture
NAMEABLE = 1.3                          # below this a proposal is too unlike the request to be worth naming
POINT_PIXELS = 12        # how far outside an object a person may point
MAX_CANDIDATES = 32
BATCH = 16


VECTORS = ("centre","centre_alone","damping","damping_alone","head_in","head_out","head_in_alone","head_out_alone","rivals")


@lru_cache(maxsize=1)
def calibration():
    data = CALIBRATION.read_bytes()
    with np.load(io.BytesIO(data),allow_pickle=False) as saved:
        values = {k:saved[k] for k in saved.files}
    if tuple(values["names"])!=rivals() or tuple(values["templates"])!=TEMPLATES:
        raise ValueError("The recognition calibration is for other rival names. Run scripts/calibrate-recognition.py.")
    return dict({k:values[k].astype(float) for k in VECTORS},**{k:values[k] for k in ("first","both","shown")},
                digest=sha256(data).hexdigest())


def digest():
    """Identifies the fitted selector. Skills saved with another one are not reused."""
    return sha256((SELECTOR_VERSION+calibration()["digest"]).encode("ascii")).hexdigest()[:16]


@lru_cache(maxsize=1)
def _groups():
    lines = RIVALS.read_text(encoding="ascii").splitlines()
    return tuple(tuple(line.split("/")) for line in lines if line and not line.startswith("#"))


@lru_cache(maxsize=1)
def rivals():
    return tuple(dict.fromkeys(name for group in _groups() for name in group))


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


def _crops(ys, xs, rgb, depth, camera):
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


def views(candidate, rgb, depth, camera):
    """The shaded object in its surroundings, and the same object alone on grey."""
    return _crops(*_pixels(candidate,camera),rgb,depth,camera)


def closer_views(candidate, depth, camera, closer):
    """The same two crops from a finer picture taken from the same place, and both mirrored."""
    fine_rgb,fine_depth,fine_camera = closer
    k = fine_depth.shape[0]//depth.shape[0]
    if k<1 or fine_depth.shape!=(k*depth.shape[0],k*depth.shape[1]):
        raise ValueError("The closer picture must be a whole multiple of the first one.")
    first = np.zeros(depth.shape,dtype=bool)
    first[_pixels(candidate,camera)] = True
    block = np.ones((k,k))
    area = np.kron(first,block).astype(bool)
    same = area&(np.abs(fine_depth-np.kron(depth,block))<CLOSER_STEP)
    crops = _crops(*np.nonzero(same if same.sum()>.5*area.sum() else area),fine_rgb,fine_depth,fine_camera)
    return (*crops,*(np.ascontiguousarray(crop[:,::-1]) for crop in crops))


def _key(name):
    """The same letters, bar spaces and a plural."""
    return re.sub(r"(es|s)$","",name.replace(" ","").replace("doughnut","donut"))


@lru_cache(maxsize=1)
def _synonyms():
    """Names listed for the same thing, by key."""
    found = {}
    for group in _groups():
        for name in group:
            found.setdefault(_key(name),set()).update(group)
    return found


def _bars(query, names):
    """Names that may not compete with this one."""
    text = query.replace("-"," ")
    words = set(text.split())
    last = text.split()[-1]
    same = {name for pair in SAME if words.intersection(pair) for name in pair}
    out = set()
    for name in names:
        parts_ = name.split()
        if (set(parts_)<=words or words<=set(parts_) or name in same
                or len(last)>2 and len(parts_)==1 and name!=last and name.endswith(last)):     # a handsaw is a saw
            out.add(name)
    return out


def rival_mask(query, names):
    """Which names may compete: not the request, a wider or narrower form of it, or another word for it."""
    same = _synonyms().get(_key(query),set())
    keys = {_key(name) for name in same}|{_key(query)}
    barred = set().union(*(_bars(name,names) for name in {query,*same}))
    return np.array([name not in barred and name not in same and _key(name) not in keys for name in names])


@lru_cache(maxsize=4096)
def _allowed(query):
    return rival_mask(query,rivals())


def features(similarity, rival_similarity):
    """How well each proposal matches the request, and its margin over the best rival name."""
    return np.stack((similarity,similarity-rival_similarity.max(axis=1)),axis=1)


def damp(vectors, centre, damping):
    """Centre crop embeddings and shrink the directions in which crops of the same object differ."""
    vectors = vectors-centre
    return vectors-(vectors@damping.T)@damping


def adjust(vectors, fitted, view=""):
    """Damp crop embeddings, then add the trained step towards names."""
    vectors = damp(vectors,fitted["centre"+view],fitted["damping"+view])
    return vectors+(vectors@fitted["head_in"+view].T)@fitted["head_out"+view]


def unit(vectors):
    return vectors/np.maximum(np.linalg.norm(vectors,axis=-1,keepdims=True),1e-9)


def copies(best, margins, likeness, pixels, limits=(COPY_LIKENESS,COPY_GAP)):
    """Other proposals that could also be the requested object."""
    found = (pixels>=COPY_PIXELS)&((likeness>=limits[0])|(margins>=-limits[1]))
    found[best] = False
    return np.flatnonzero(found)


def remembered(similarity, limit=REMEMBERED[0]):
    """The proposal a saved picture clearly matches, or None."""
    best = int(np.argmax(similarity))
    rest = np.delete(similarity,best)
    lead = similarity[best]-rest.max() if len(rest) else np.inf
    return best if similarity[best]>=limit and lead>=REMEMBERED[1] else None


INVALID = dict(invalid=True,confidence=0.,runner_up=0.)      # the model returned something that is not a number


def decide(query, request, context, alone, pixels, fitted, *, closer=False, modifier=None, memory=None, shown=None, slack=0.):
    """Choose from adjusted image embeddings. Returns the index or None, a status, and the evidence for it.

    ``closer`` says that the vectors include the closer picture. Without it only a very sure match is taken, and
    ``look_again`` in the evidence says that a closer picture could settle the request.
    ``modifier`` is the text vector of the request without its head noun. It competes like a rival name, so a fish does
    not pass for a "fish-shaped spoon". ``memory`` is the proposal a saved picture matches. ``shown`` holds adjusted
    pictures of the object that a person has shown. ``slack`` lowers the bar, in log odds.
    """
    if not all(np.isfinite(v).all() for v in (request,context,alone,*(v for v in (modifier,shown) if v is not None))):
        return None,"absent",dict(INVALID)
    weights = fitted["both" if closer else "first"]
    # Both embeddings are already computed for copy detection. Score the
    # isolated object against its own strongest rival, which may differ from
    # the rival in the full crop. Keep the original context similarity floor.
    images = np.concatenate((context,alone),axis=0)
    matches = 100.*images@request
    all_names = 100.*images@fitted["rivals"].T
    others = np.where(_allowed(query),all_names,-np.inf)
    if modifier is not None:
        others = np.column_stack((others,100.*images@modifier))
    rows,isolated = np.split(features(matches,others),2)
    similarity,everything = matches[:len(context)],all_names[:len(context)]
    contextual_score = rows@weights[:-1]+weights[-1]
    isolated_score = isolated@weights[:-1]+weights[-1]
    scores = (1.-ISOLATED_SHARE)*contextual_score + ISOLATED_SHARE*isolated_score
    scores = by_name = np.where(similarity>=RESEMBLES,scores,np.minimum(scores,min(UNSURE,BAR-REMEMBERED_GAP)-.01))
    if shown is not None and len(shown):
        slope,offset = fitted["shown"]
        scores = np.maximum(scores,BAR+slope*(unit(context)@unit(shown).T).max(axis=1)+offset)
    # A tiny fragment cannot count as a second copy. Do not let one
    # outrank a visible surface that independently passes in both crops.
    # Use the closer picture for this decision and retain all visible rivals.
    if closer and np.any(pixels<COPY_PIXELS):
        confirmed = (contextual_score>=BAR) & (isolated_score>=BAR)
        if np.any((pixels>=COPY_PIXELS)&(by_name>=BAR)&confirmed):
            scores = np.where(pixels<COPY_PIXELS,-np.inf,scores)
    order = np.argsort(-scores,kind="stable")
    best = int(order[0])
    rival,top = int(others[best].argmax()),int(everything[best].argmax())
    fit = everything[best,top]
    named = float(np.dot((fit,fit-np.where(_allowed(rivals()[top]),everything[best],-np.inf).max()),weights[:-1])+weights[-1])
    chance = 1./(1.+np.exp(-np.clip(scores,-50.,50.)))
    evidence = dict(confidence=float(chance[best]),runner_up=float(chance[order[1]]) if len(order)>1 else 0.,
                    threshold=float(1./(1.+np.exp(-BAR))),closest=best,similarity=float(similarity[best]),
                    margin=float(rows[best,1]),isolated_margin=float(isolated[best,1]),looks="closer" if closer else "first",
                    nearest_name=rivals()[rival] if rows[best,1]<0. and similarity[best]>=NAMEABLE and named>=UNNAMED
                                 and rival<len(rivals()) else None)
    if not closer:
        evidence["look_again"] = True       # unless the first picture settles it below
    if not scores[best]>=BAR+(0. if closer else FIRST_LOOK):
        if closer and scores[best]>=BAR-slack:
            evidence["branch"] = "joint"
        elif closer and memory==best and scores[best]>=BAR-REMEMBERED_GAP:
            evidence["branch"] = "saved-picture"
        else:
            return None,"unsure" if closer and scores[best]>UNSURE and named<UNNAMED else "absent",evidence
    if scores[best]>by_name[best]:
        evidence["branch"] = "shown"
    elif modifier is not None and others[best,-1]>=similarity[best]:
        return None,"absent",evidence       # an avocado is not an "avocado sticker"
    elif evidence.get("branch")!="saved-picture" and (
            rows[best,1] < -RIVAL_LEAD or isolated_score[best]<BAR-REMEMBERED_GAP):
        # Surroundings cannot rescue a surface too weak even for a remembered match.
        return None,"absent",evidence
    look = unit(alone)
    rest = copies(best,scores-BAR,look@look[best],pixels,*(() if closer else (FIRST_COPY,)))
    evidence["copies"] = len(rest)
    if len(rest):
        return None,"ambiguous",evidence
    evidence.pop("look_again",None)
    return best,"selected",evidence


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
    if status=="unsure":
        return f'I cannot tell which object is "{query}". Point at it in the picture, or move it into clear view.'
    if evidence.get("invalid"):
        return f'The camera picture could not be read, so "{query}" was not looked for. Try again.'
    if "margin" not in evidence:
        return f'"{query}" is absent: no separate object is visible. Move it into clear view.'
    seen = f' The closest object looks more like "{evidence["nearest_name"]}".' if evidence["nearest_name"] else ""
    return (f'"{query}" is absent or not recognisable in the camera view.{seen} '
            "Try its everyday name, or move it into clear view.")


def _embed(model, crops):
    return np.concatenate([model.embed(crops[i:i+BATCH]) for i in range(0,len(crops),BATCH)])


def _look(candidates, rgb, depth, camera, model, fitted, closer=None):
    """Adjusted embeddings of every proposal, in context and alone, averaged over the pictures there are."""
    shots = [views(c,rgb,depth,camera) for c in candidates]
    vectors = _embed(model,[crop for shot in shots for crop in shot]).reshape(len(shots),1,2,-1)
    if closer is not None:
        shots = [closer_views(c,depth,camera,closer) for c in candidates]
        vectors = np.concatenate((vectors,_embed(model,[crop for shot in shots for crop in shot]).reshape(len(shots),2,2,-1)),axis=1)
    return tuple(adjust(vectors[:,:,i],fitted,view).mean(axis=1) for i,view in enumerate(("","_alone")))


def example(candidate, rgb, depth, camera, model, *, closer=None):
    """What to keep when a person points at a proposal and names it. Pass a list of these as ``examples``."""
    return _look([candidate],rgb,depth,camera,model,calibration(),closer)[0][0].tolist()


def pointed(candidates, point, camera):
    """The proposal a person points at, given as (x, y) in the first picture, or None."""
    x,y = point
    def distance(candidate):
        ys,xs = _pixels(candidate,camera)
        return float(np.hypot(xs-x,ys-y).min())
    found = sorted(((distance(c),i) for i,c in enumerate(_visible(candidates))),key=lambda d:d[0])
    return _visible(candidates)[found[0][1]] if found and found[0][0]<=POINT_PIXELS else None


def outlines(candidates, camera):
    """Where every proposal is in the first picture, so a person can point at one."""
    rows = []
    for candidate in _visible(candidates):
        ys,xs = _pixels(candidate,camera)
        i = int(np.hypot(xs-xs.mean(),ys-ys.mean()).argmin())
        rows.append(dict(box=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1],point=[int(xs[i]),int(ys[i])]))
    return rows


def check_examples(examples):
    values = np.asarray(examples,dtype=float)
    if (values.ndim!=2 or values.shape[1]!=len(calibration()["centre"]) or not np.isfinite(values).all()
            or not np.linalg.norm(values,axis=1).all()):
        raise ValueError("A shown object needs finite picture vectors from semantic_ranking.example.")
    return values


def _shown(examples):
    return check_examples(examples) if examples else None


def _visible(candidates):
    return [c for c in candidates if c.grasp_cloud is not None and len(c.grasp_cloud[0])]


def _base(query, candidates):
    return dict(query=query,method="calibrated",branch="calibrated",candidates=len(candidates),calibration=digest())


def describing_word(query):
    """What qualifies the requested object, unless the whole phrase is an everyday name such as "water bottle"."""
    return "" if _key(query) in _synonyms() else parts(query)[1]


def _ask(query, look, pixels, model, fitted, **options):
    modifier = describing_word(query)
    return decide(query,model.describe(query,TEMPLATES),*look,pixels,fitted,
                  modifier=model.describe(modifier,TEMPLATES) if modifier else None,**options)


def _with_album(ask, album, visible, model, closer):
    """``ask(memory)`` decides. When the name alone finds nothing in both pictures, the pictures of a room's own model may help."""
    index,status,evidence = ask(None)
    if album is not None and closer is not None and status in ("absent","unsure"):
        looks = album.alike([c.crop if c.foreground is None else c.foreground for c in visible],model)
        found = remembered(looks,room_pictures.ALIKE)
        if found is not None:
            index,status,evidence = ask(found)
        evidence["picture"] = dict(similarity=float(looks.max()),limit=room_pictures.ALIKE)
    if index is not None:
        evidence["matched_by"] = "picture" if evidence.get("branch")=="saved-picture" else "name"
    return index,status,evidence


def select(candidates, query, rgb, depth, camera, model, *, closer=None, reference=None, examples=None, album=None):
    """The chosen proposal and its evidence, or None and the reason. Reads only the camera frames and the request.

    ``closer`` is a finer picture (rgb, depth, camera) from the same place. Take it when the evidence says ``look_again``.

    ``album`` (``room_pictures.Album``) holds pictures of the model that a person chose for this name. They count only when the
    name alone finds nothing in the closer picture either, and the evidence then says ``matched_by="picture"``.
    """
    fitted = calibration()
    base,visible = _base(query,candidates),_visible(candidates)
    if not visible:
        return None,dict(base,status="absent")
    if len(visible)>MAX_CANDIDATES:
        return None,dict(base,status="ambiguous",confidence=0.,runner_up=0.)
    look = _look(visible,rgb,depth,camera,model,fitted,closer)
    pixels = np.array([len(c.grasp_cloud[0]) for c in visible])
    alike = None if reference is None else _embed(model,[c.crop for c in visible])@np.asarray(reference,dtype=float)
    if alike is not None and not np.isfinite(alike).all():
        return None,dict(base,**INVALID,status="absent")
    index,status,evidence = _with_album(
        lambda found:_ask(query,look,pixels,model,fitted,closer=closer is not None,shown=_shown(examples),
                          memory=found if found is not None or alike is None else remembered(alike)),album,visible,model,closer)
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
    if len(names)>1 and len(open_names)==1 and found[open_names[0]][1] in ("absent","unsure"):
        found[open_names[0]] = ask(open_names[0],JOINT)
    chosen = [index for index,_,_ in found.values() if index is not None]
    return {name:(None,"ambiguous",dict(evidence,shared=True)) if index is not None and chosen.count(index)>1
            else (index,status,evidence) for name,(index,status,evidence) in found.items()}


def locate(candidates, names, rgb, depth, camera, model, *, closer=None, examples=None, albums=None):
    """Find several named objects in one view: ``{name: (proposal or None, evidence)}``. Act only if none is None.

    Without ``closer`` only very sure matches are found. Pass the finer picture when any evidence says ``look_again``.
    ``examples`` maps a name to a list of ``example`` results, and ``albums`` to pictures of its model (``select``).
    """
    names,fitted = list(dict.fromkeys(names)),calibration()
    visible = _visible(candidates)
    if not visible or len(visible)>MAX_CANDIDATES:
        return {name:select(candidates,name,rgb,depth,camera,model) for name in names}
    look = _look(visible,rgb,depth,camera,model,fitted,closer)
    pixels = np.array([len(c.grasp_cloud[0]) for c in visible])
    shown = {name:_shown((examples or {}).get(name)) for name in names}
    def ask(name, slack):
        return _with_album(lambda found:_ask(name,look,pixels,model,fitted,closer=closer is not None,shown=shown[name],slack=slack,memory=found),
                           (albums or {}).get(name),visible,model,closer)

    found = settle(ask,names)
    return {name:(None if index is None else visible[index],{**_base(name,candidates),**_place(evidence,visible),"status":status})
            for name,(index,status,evidence) in found.items()}
