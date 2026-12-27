"""Procedural kitchen props. Only the scene builder and verifier read these records."""
import math

import numpy as np

from . import local_props


LAYOUTS = ("tabletop","pantry")
MAX_PROPS = 24
MESH_TRIANGLE_BUDGET = 160_000
ASSETS = {"avocado":("Avocado",.093,"ellipsoid"),"water bottle":("WaterBottle",.11,"cylinder"),
          "toy car":("ToyCar",.106,"box"),"lantern":("Lantern",.108,"cylinder"),
          "fish":("BarramundiFish",.14,"ellipsoid"),"truck":("CesiumMilkTruck",.14,"box"),
          "stereo":("BoomBox",.14,"box"),"helmet":("DamagedHelmet",.14,"ellipsoid"),
          "chair":("SheenChair",.14,"box")}


def _piece(shape,size,xyz,shade=1.,yaw=0.):
    return dict(shape=shape,size=size,xyz=xyz,shade=shade,yaw=yaw)


def _ring(radius,thickness,z,n=12,center=(0.,0.)):
    return [_piece("box",(radius*math.tan(math.pi/n),thickness[0],thickness[1]),
                   (center[0]+radius*math.cos(a),center[1]+radius*math.sin(a),z),
                   1.,a+math.pi/2) for a in np.arange(n)*math.tau/n]


def _props():
    return {
        "cup": (_piece("cylinder",(.030,.006),(0,0,.006)),
                *_ring(.027,(.004,.021),.029),
                _piece("box",(.012,.006,.004),(.037,0,.037)),
                _piece("box",(.012,.006,.004),(.037,0,.016)),
                _piece("box",(.004,.006,.012),(.048,0,.026))),
        "lemon": (_piece("ellipsoid",(.041,.027,.027),(0,0,.027)),
                  _piece("ellipsoid",(.010,.010,.010),(.034,0,.027),.85)),
        "sponge": (_piece("box",(.044,.027,.013),(0,0,.013)),
                   _piece("box",(.044,.027,.003),(0,0,.027),.68)),
        "bottle": (_piece("cylinder",(.025,.032),(0,0,.032)),
                   _piece("ellipsoid",(.025,.025,.021),(0,0,.062)),
                   _piece("cylinder",(.013,.008),(0,0,.083),.70)),
        "apple": (_piece("ellipsoid",(.034,.033,.030),(0,0,.030)),
                  _piece("cylinder",(.003,.009),(0,0,.065),.40)),
        "tape roll": tuple(_ring(.030,(.010,.015),.015)),
    }


def _volume(part):
    size = part["size"]                       # half sizes; a cylinder has a radius and a half height
    if part["shape"]=="cylinder":
        return 2*math.pi*size[0]**2*size[1]
    return math.prod(size)*(4*math.pi/3 if part["shape"]=="ellipsoid" else 8)


def _flat_rest(parts):
    """Share the mass by volume, and give a round object a small flat foot to rest on."""
    main = parts[0]
    total = sum(map(_volume,parts))
    if main["shape"]!="ellipsoid":
        return [dict(part,mass_share=_volume(part)/total) for part in parts]
    # Give the proxy a small planar contact patch that removes the numerical
    # instability of resting an ellipsoid on a single tangent point.
    half_height = .045*main["size"][2]
    foot = _piece("cylinder",(.29*min(main["size"][:2]),half_height),(0,0,half_height))
    return [*(dict(part,mass_share=.99*_volume(part)/total) for part in parts),
            dict(foot,mass_share=.01,invisible=True)]


def catalogue():
    return sorted(_props().keys() | ASSETS.keys() | local_props.listing().keys())


def validate_categories(categories):
    if not isinstance(categories,(list,tuple)) or not 1<=len(categories)<=MAX_PROPS:
        raise ValueError(f"Choose 1–{MAX_PROPS} props within the kitchen model budget.")
    available = set(catalogue())
    if any(not isinstance(c,str) or c not in available for c in categories) or len(set(categories))!=len(categories):
        raise ValueError("Choose distinct asset IDs from the kitchen catalogue.")
    return tuple(categories)


class PropRevisionError(ValueError):
    pass


def validate_revision(categories, revision):
    if revision is None:
        return
    local = [name for name in categories or () if name.startswith("local-")]
    if not local or not (revision in ("original","improved") or local_props.is_revision(revision)):
        raise PropRevisionError("Choose original, improved, or a SHA-256 revision for listed local props.")
    if local_props.is_revision(revision) and len(local)!=1:
        raise PropRevisionError("An exact revision requires exactly one listed local prop.")


def _footprints(items):
    rectangles = []
    for item in items:
        if "local_mesh" in item:
            points = item["local_mesh"].triangles.reshape(-1,3)[:,:2]*item["asset_scale"]
        elif "asset" in item:
            from .semantic_assets import visual
            _,_,_,extent = visual(item["asset"])
            points = np.array(((-1,-1),(-1,1),(1,-1),(1,1)))*extent[:2]*item["asset_scale"]*.5
        else:
            points = []
            for part in item["parts"]:
                sx,sy = part["size"][:2] if part["shape"]!="cylinder" else (part["size"][0],)*2
                c,s = np.cos(part["yaw"]),np.sin(part["yaw"])
                corners = np.array(((-sx,-sy),(-sx,sy),(sx,-sy),(sx,sy)))@np.array(((c,s),(-s,c)))
                points.extend(corners+part["xyz"][:2])
            points = np.asarray(points)
        c,s = np.cos(item["yaw"]),np.sin(item["yaw"])
        rotated = points @ np.array(((c,s),(-s,c))) * item["scale"]
        rectangles.append((rotated.min(axis=0)-.008,rotated.max(axis=0)+.008))
    return rectangles


def _fits(items, rectangles):
    placed = []
    for item,(low,high) in zip(items,rectangles):
        a,b = item["xy"]+low,item["xy"]+high
        if (np.any(a<(.89,.535)) or np.any(b>(1.40,1.125))
                or any(not ((b<=c)|(a>=d)).any() for c,d in placed)):
            return False
        placed.append((a,b))
    return True


def _place(items, rectangles, rng):
    positions = np.stack(np.meshgrid(np.arange(.91,1.38,.01),np.arange(.55,1.13,.01)),axis=-1).reshape(-1,2)
    jitter = rng.random(len(positions))
    placed = []
    for index in sorted(range(len(items)),key=lambda i:-np.prod(rectangles[i][1]-rectangles[i][0])):
        low,high = rectangles[index]
        lower,upper = positions+low,positions+high
        valid = ((lower >= (.89,.535)) & (upper <= (1.40,1.125))).all(axis=1)
        for a,b in placed:
            valid &= ((upper<=a)|(lower>=b)).any(axis=1)
        feasible = np.flatnonzero(valid)
        if not len(feasible):
            raise ValueError("These props do not fit the reachable counter with grasp clearance. Remove some props.")
        choice = feasible[np.argmax(jitter[feasible])]
        items[index]["xy"] = tuple(map(float,positions[choice]))
        placed.append((lower[choice],upper[choice]))


def scene(seed, *, categories=None, layout="tabletop", prop_revision=None, revision_diagnostics=None):
    if layout not in LAYOUTS:
        raise ValueError("Unknown tabletop layout.")
    rng=np.random.default_rng(seed)
    props=_props()
    if categories is None:
        categories = (("toy car","lemon","tape roll") if layout=="pantry"
                      else ("avocado","water bottle",str(rng.choice(("sponge","apple","cup")))))
    categories = validate_categories(categories)
    local = {name for name in categories if name.startswith("local-")}
    if isinstance(prop_revision,dict):
        if not all(name in local and local_props.is_revision(digest) for name,digest in prop_revision.items()):
            raise PropRevisionError("Expected exact revisions for listed local props.")
    else:
        validate_revision(categories,prop_revision)
    palette=((.60,.66,.38),(.81,.53,.28),(.40,.49,.65))
    color=palette[int(rng.integers(len(palette)))]
    slots=rng.permutation((.61,.85,1.09) if layout=="pantry" else (.67,.86,1.05))
    result=[]
    triangles = 0
    bounded = len(categories)>3 or any(c.startswith("local-") for c in categories)
    for i,kind in enumerate(categories):
        y = slots[i%len(slots)]
        item = dict(category=str(kind),xy=(float(rng.uniform(1.13,1.19)),float(y+rng.uniform(-.017,.017))),
                    yaw=float(rng.uniform(-.55,.55)),scale=float(rng.uniform(.91,1.10)),
                    mass=float(rng.uniform(.07,.14)),friction=float(rng.uniform(.95,1.35)),rgba=(*color,1.))
        if kind in ASSETS:
            from .semantic_assets import visual
            name,size,shape = ASSETS[kind]
            mesh,_,origin,extent = visual(name)
            triangles += len(mesh)
            factor = size/max(extent)
            xyz = extent*factor*.5
            collider = (min(xyz[:2]),xyz[2]) if shape=="cylinder" else xyz
            parts = [_piece(shape,tuple(collider),(0,0,float(xyz[2])))]
            item.update(asset=name,asset_scale=float(factor),asset_origin=origin.tolist(),
                        parts=_flat_rest(parts))
        elif kind in props:
            item["parts"] = _flat_rest(list(props[kind]))
        else:
            prop = load_revision(kind,prop_revision,revision_diagnostics)
            triangles += len(prop.triangles)
            item.update(category=prop.label,asset=kind,asset_revision=prop.revision,
                        asset_origin=[0.,0.,0.],asset_scale=prop.factor,local_mesh=prop)
        if bounded and triangles>MESH_TRIANGLE_BUDGET:
            raise ValueError("These props exceed the kitchen RGB-D triangle budget. Remove a detailed mesh.")
        result.append(item)
    if len({item["category"] for item in result})!=len(result):
        raise ValueError("Choose props with distinct object labels.")
    if bounded:
        rectangles = _footprints(result)
        if len(result)>3 or not _fits(result,rectangles):
            _place(result,rectangles,rng)
    return result


def revisions(objects):
    return {item["asset"]:item["asset_revision"] for item in objects if "asset_revision" in item}


def load_revision(name, selection, diagnostics=None):
    revision = selection.get(name) if isinstance(selection,dict) else selection
    try:
        return local_props.load(name,None if revision=="original" else revision,diagnostics=diagnostics)
    except ValueError as exc:
        if local_props.is_revision(revision):
            raise PropRevisionError(str(exc)) from exc
        raise
