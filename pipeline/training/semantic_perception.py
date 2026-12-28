"""Discover and track objects from calibrated depth and RGB crops."""
from base64 import b64encode
from dataclasses import dataclass, replace
from hashlib import sha256
import re

import numpy as np

from . import semantic_competition, semantic_owl, semantic_ranking, semantic_relief
from .semantic_request import descriptive_base, parts
from .vision_perception import Estimate, MAX_COAST

LABEL = "unfamiliar"
MIN_PIXELS = 9
SUPPORT_BIN = .004
SUPPORT_CLEARANCE = .009
SURFACE_COVERAGE = .60
SURFACE_CELL_COVERAGE = .25
LOCK_RADIUS = .047
MAX_CROPS = 6
MAX_CANDIDATES = 32
MIN_SCORE = 1./(1.+np.exp(12.))
MIN_RATIO = np.exp(3.5)
JOINT_WEAK_PRIMARY = MIN_SCORE*MIN_RATIO/(1.-MIN_SCORE+MIN_SCORE*MIN_RATIO)
MIN_COMPETITOR = 1./(1.+np.exp(10.25))
MIN_SUPPORT_SCORE = 1./(1.+np.exp(13.))
MIN_SUPPORT_RATIO = np.exp(2.5)
STRONG_SCORE = 1./(1.+np.exp(10.))
STRONG_RATIO = np.exp(5.)
OVERWHELMING_RATIO = np.exp(7.)
MAX_CONTEXT_ODDS_GAIN = 8.
OWL_DISAGREEMENT_RATIO = 2.
MEMORY_SIMILARITY = .80
MEMORY_MARGIN = .025
MEMORY_LANGUAGE_RATIO = np.exp(5.)
SURE = .99               # calibrated confidence that also lets a thin or shallow surface be tracked
SELECTOR = "calibrated"     # "cascade" is the earlier two-model selector, kept for paired comparisons


class SelectionError(RuntimeError):
    def __init__(self, message, *, status=None, **evidence):
        super().__init__(message)
        self.evidence = dict(status=status,**evidence) if status is not None else None


@dataclass(frozen=True)
class Candidate:
    estimate: Estimate
    crop: np.ndarray
    context: tuple = ()
    foreground: np.ndarray | None = None
    grasp_cloud: tuple | None = None
    shallow: bool = False
    thin_surface: bool = False
    large: bool = False         # a place to put something, or a second copy, but not something to lift
    relief: np.ndarray | None = None
    surface_rgb: np.ndarray | None = None


# Pixels, width and height of one object in the 160x120 frame. Beyond the first, a thing may be found but not lifted.
SEEN_AT_MOST = (450,50,55)
LARGE_AT_MOST = (900,75,75)
RESTS = .045                # metres above the counter that the lowest part of a large thing may start; the hand is higher


def _within(ys, xs, scale, limit):
    return len(ys)<=limit[0]*scale**2 and np.ptp(xs)<=limit[1]*scale and np.ptp(ys)<=limit[2]*scale


def point_image(depth, camera):
    y,x = np.indices(depth.shape)
    t = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    local = np.stack(((x-camera["cx"])*depth/camera["fx"],
                      (y-camera["cy"])*depth/camera["fy"],depth),axis=-1)
    return local @ t[:3,:3].T + t[:3,3]


def components(mask, points):
    height,width = mask.shape
    mask = mask.copy()
    horizontal = np.linalg.norm(np.diff(points,axis=1),axis=2)<.028
    vertical = np.linalg.norm(np.diff(points,axis=0),axis=2)<.028
    for start_y,start_x in zip(*np.nonzero(mask)):
        if not mask[start_y,start_x]:
            continue
        mask[start_y,start_x] = False
        stack, pixels = [(start_y,start_x)], []
        while stack:
            y,x = stack.pop()
            pixels.append((y,x))
            for iy,ix,connected in (
                (y-1,x,y>0 and vertical[y-1,x]),
                (y+1,x,y+1<height and vertical[y,x]),
                (y,x-1,x>0 and horizontal[y,x-1]),
                (y,x+1,x+1<width and horizontal[y,x]),
            ):
                if connected and mask[iy,ix]:
                    mask[iy,ix] = False
                    stack.append((iy,ix))
        if len(pixels)>=MIN_PIXELS:
            yield np.asarray(pixels).T


def proposal_components(parts, points, scale, eye, *, calibrated=False):
    parts = tuple(parts)
    sizes = [len(y) for y,_ in parts]
    boxes = [(int(x.min()),int(y.min()),int(x.max()),int(y.max())) for y,x in parts]
    eligible = [i for i,(l,t,r,d) in enumerate(boxes)
                if sizes[i]<=450*scale**2 and r-l<=50*scale and d-t<=55*scale]
    roots = list(range(len(parts)))
    # The nearer side of a curved object can lie between two samples. It is
    # not a third surface hiding a gap between them.
    if calibrated:
        labels = np.full(points.shape[:2],-1,dtype=np.int32)
        for i,(ys,xs) in enumerate(parts):
            labels[ys,xs] = i

    def root(i):
        while roots[i]!=i:
            i = roots[i]
        return i

    def samples(y,x):
        boundary = (np.abs(np.roll(y,1)-y)+np.abs(np.roll(x,1)-x))>1
        indices = np.flatnonzero(boundary)
        if len(indices)<8:
            indices = np.arange(len(x))
        picks = indices[np.linspace(0,len(indices)-1,min(len(indices),96),dtype=int)]
        return np.stack((y[picks],x[picks]),axis=1)

    pixel_gap = 2.5*scale
    for j,i in enumerate(eligible):
        for k in eligible[j+1:]:
            a,b = root(i),root(k)
            if a==b:
                continue
            l,t,r,d = boxes[a]
            ll,tt,rr,dd = boxes[b]
            if max(ll-r,l-rr,tt-d,t-dd)>pixel_gap:
                continue
            union = (min(l,ll),min(t,tt),max(r,rr),max(d,dd))
            if (union[2]-union[0]>50*scale or union[3]-union[1]>55*scale
                    or sizes[a]+sizes[b]>450*scale**2):
                continue
            p,q = samples(*parts[i]),samples(*parts[k])
            close = np.argwhere(np.sum((p[:,None,:]-q[None,:,:])**2,axis=2)<=pixel_gap**2)
            if not len(close):
                continue
            p,q = p[close[:,0]],q[close[:,1]]
            first,last = points[p[:,0],p[:,1]],points[q[:,0],q[:,1]]
            mid = np.round((p+q)*.5).astype(int)
            center = points[mid[:,0],mid[:,1]]
            # Require an observed foreground occluder, not an empty gap.
            delta = np.linalg.norm(center-eye,axis=1)
            expected = np.minimum(np.linalg.norm(first-eye,axis=1),np.linalg.norm(last-eye,axis=1))
            interrupted = (delta>.10) & (delta+.018<expected)
            if calibrated:
                blocker = np.array([root(i) for i in roots]+[-1])[labels[mid[:,0],mid[:,1]]]
                interrupted &= (blocker!=a) & (blocker!=b)
            if np.any((np.linalg.norm(first-last,axis=1)<.046) & interrupted):
                boxes[a],sizes[a],roots[b] = union,sizes[a]+sizes[b],a
    buckets = {}
    for i,part in enumerate(parts):
        buckets.setdefault(root(i),[]).append(part)
    for bucket in buckets.values():
        yield np.concatenate(bucket,axis=1) if len(bucket)>1 else bucket[0]


def pinch_center(points, support, center, extent):
    # The opposed jaws close along base Y. Prefer a central band with two
    # visible sides and enough material above and below the pads.
    if extent[2]<1.8*max(extent[:2]):
        return center
    top = np.quantile(points[:,2],.96)
    height = top-support
    bands = []
    for fraction in (.40,.50,.60):
        z = support+fraction*height
        section = points[np.abs(points[:,2]-z)<.13*height]
        if len(section)<5:
            continue
        lower,upper = np.quantile(section,(.08,.92),axis=0)
        width = upper[1]-lower[1]
        if width>=.6*extent[1]:
            bands.append((width+.15*height*abs(fraction-.50),lower,upper,z))
    if not bands:
        return center
    _,lower,upper,z = min(bands,key=lambda band:band[0])
    # The near surface is visible but the back is not. Offset the tool
    # toward the body so the pads straddle rather than graze the silhouette.
    return np.array((upper[0]+.20*(upper[1]-lower[1]),(lower[1]+upper[1])/2,z))


def depth_estimate(xyz, support, eye):
    lower,upper = np.quantile(xyz,(.04,.96),axis=0)
    extent = upper-lower
    center = (upper+lower)*.5
    center[2] = support+(upper[2]-support)*.55 if lower[2]-support<.045 else center[2]
    ray = center[:2]-eye[:2]
    center[:2] += ray/max(.001,np.linalg.norm(ray))*min(.021,extent[1]*.20)
    if lower[2]-support<.045:
        center = pinch_center(xyz,support,center,extent)
    return Estimate(LABEL,tuple(center),tuple(extent),len(xyz),1.,"tracked")


def _depth_proposals(valid, points, support, above, scale, eye, plane, *, calibrated):
    regular = np.zeros_like(valid)
    for ys,xs in proposal_components(components(above,points),points,scale,eye,calibrated=calibrated):
        if not _within(ys,xs,scale,SEEN_AT_MOST):
            if (scale==1 or not _within(ys,xs,scale,LARGE_AT_MOST)
                    or np.quantile(points[ys,xs,2],.04)-support>RESTS):
                continue
        regular[ys,xs] = True
        yield ys,xs,support,False
    if scale!=1:
        return
    z = points[...,2]
    shallow = valid & (z>plane+SUPPORT_BIN) & (z<=support+SUPPORT_CLEARANCE+SUPPORT_BIN)
    for ys,xs in components(shallow,points):
        if (len(ys)>450 or np.ptp(xs)>50 or np.ptp(ys)>55 or np.any(regular[ys,xs])
                or np.all(above[ys,xs])):
            continue
        yield ys,xs,plane,True


def _depth_support(depth, points, camera):
    lo,hi = camera["work_volume"]
    valid = ((depth>0) & np.isfinite(depth)
             & np.all((points>=lo) & (points<=hi),axis=-1))
    z = points[...,2]
    heights = z[valid]
    if len(heights)<80:
        return None
    bins = np.arange(lo[2],hi[2]+SUPPORT_BIN,SUPPORT_BIN)
    hist, edges = np.histogram(heights,bins)
    peak = np.argmax(hist)
    support = edges[peak]
    floor = valid & (np.abs(z-support)<SUPPORT_CLEARANCE)
    if floor.sum()<max(50,len(heights)*.12):
        return None
    plane = (float(np.median(heights[(heights>=support)&(heights<edges[peak+1])]))
             if camera.get("pixel_scale",1.)==1 else support)
    return valid,support,plane


def _thin_surface_components(valid, points, support, plane, claimed):
    z = points[...,2]
    floor = z[valid & (z>=support) & (z<support+SUPPORT_BIN)]
    if not floor.size:
        return
    sigma = 1.4826*np.median(np.abs(floor-plane))
    clearance = max(SUPPORT_BIN/2,3*sigma)
    raised = valid & (z>plane+clearance)
    for ys,xs in components(raised,points):
        # Require a footprint in both image axes, not a line of depth speckles.
        if (0<np.ptp(xs)<=50 and 0<np.ptp(ys)<=55 and len(ys)<=450
                and np.any(z[ys,xs]<=plane+SUPPORT_CLEARANCE) and not np.all(claimed[ys,xs])):
            yield ys,xs


def calibrated_candidates(rgb, depth, camera):
    """Opt in for calibrated recognition. Legacy cascade and standalone geometry keep the original fragments."""
    return discover_candidates(rgb,depth,dict(camera,calibrated_proposals=True))


def discover_candidates(rgb, depth, camera):
    points = point_image(depth,camera)
    support_data = _depth_support(depth,points,camera)
    if support_data is None:
        return ()
    valid,support,plane = support_data
    above = valid & (points[...,2]>support+SUPPORT_CLEARANCE)
    scale = camera.get("pixel_scale",1.)
    eye = np.asarray(camera["T_mount_camera"])[[3,7,11]]
    candidates = []
    thin_enabled = scale==1 and camera.get("thin_surface_association",False)
    claimed = np.zeros_like(valid) if thin_enabled else None
    proposals = _depth_proposals(valid,points,support,above,scale,eye,plane,
                                 calibrated=camera.get("calibrated_proposals",False))
    for ys,xs,proposal_support,shallow in proposals:
        if claimed is not None:
            claimed[ys,xs] = True
        xyz = points[ys,xs]
        estimate = depth_estimate(xyz,proposal_support,eye)
        side = round(1.35*max(np.ptp(xs),np.ptp(ys))+2)
        x,y = ((xs.min()+xs.max())/2,(ys.min()+ys.max())/2)
        def bounds(cx,cy,size):
            size = min(round(size),*depth.shape)
            y0 = int(np.clip(np.floor(cy-size/2),0,depth.shape[0]-size))
            x0 = int(np.clip(np.floor(cx-size/2),0,depth.shape[1]-size))
            return y0,x0,size
        def crop(cx,cy,size):
            y0,x0,size = bounds(cx,cy,size)
            return np.ascontiguousarray(rgb[y0:y0+size,x0:x0+size])
        y0,x0,size = bounds(x,y,side)
        square = np.ascontiguousarray(rgb[y0:y0+size,x0:x0+size])
        context = ()
        foreground = None
        if scale>1:
            foreground = np.full_like(square,128)
            inside = (ys>=y0)&(ys<y0+size)&(xs>=x0)&(xs<x0+size)
            foreground[ys[inside]-y0,xs[inside]-x0] = rgb[ys[inside],xs[inside]]
            transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
            px,py,pz = transform[:3,:3].T@(estimate.pos_base-transform[:3,3])
            cx = round(camera["cx"]+camera["fx"]*px/pz)
            cy = round(camera["cy"]+camera["fy"]*py/pz)
            context = (crop(cx,cy,2*round(.70*side)),crop(cx,cy,2*round(.90*side)))
        candidate = Candidate(estimate,square,context,foreground,(xyz,proposal_support),shallow,
                              large=not _within(ys,xs,scale,SEEN_AT_MOST))
        if scale>1:
            relief,count,fraction = semantic_relief.shade(candidate,depth,camera)
            if count>=MIN_PIXELS and fraction>=semantic_relief.MIN_VALID_FRACTION:
                candidate = replace(candidate,relief=relief,surface_rgb=rgb[ys,xs])
        candidates.append(candidate)
    if claimed is not None:
        for ys,xs in _thin_surface_components(valid,points,support,plane,claimed):
            xyz = points[ys,xs]
            candidates.append(Candidate(depth_estimate(xyz,plane,eye),rgb[:0,:0],
                                        grasp_cloud=(xyz,plane),thin_surface=True))
    return tuple(sorted(candidates,key=lambda c:-c.estimate.visible_px))


def match_depth_fragments(fragments, reference, eye):
    if reference is None or any(c.grasp_cloud is None for c in fragments):
        return None
    observed,support = reference
    resolution = .010

    def support_mask(points):
        delta = np.subtract(points[:,None,:],observed[None,:,:])
        return np.any(np.sum(delta*delta,axis=-1)<=resolution**2,axis=1)

    parts = []
    for candidate in fragments:
        points,live_support = candidate.grasp_cloud
        if abs(live_support-support)>.009:
            return None
        mask = support_mask(points)
        if mask.sum()<MIN_PIXELS or np.mean(mask)<.90:
            return None
        parts.append(points[mask])
    return depth_estimate(np.concatenate(parts),live_support,eye)


def _project_surface(reference, camera, scale, *, fringe=None):
    xyz,support = reference
    transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    x,y,z = ((xyz-transform[:3,3])@transform[:3,:3]).T
    good = np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&(z>0.)
    x,y,z = x[good],y[good],z[good]
    cols = np.rint(camera["cx"]+camera["fx"]*x/z).astype(int)
    rows = np.rint(camera["cy"]+camera["fy"]*y/z).astype(int)
    width,height = camera["width"],camera["height"]
    inside = (cols>=0)&(cols<width)&(rows>=0)&(rows<height)
    cells = rows[inside]*width+cols[inside]
    ranges = z[inside]
    order = np.argsort(cells)
    unique,starts,counts = np.unique(cells[order],return_index=True,return_counts=True)
    core = [(cell,np.median(ranges[order[i:i+n]])) for cell,i,n in zip(unique,starts,counts)
            if n>=scale**2*SURFACE_CELL_COVERAGE]
    if len(core)<MIN_PIXELS:
        return None
    if fringe is not None:
        for cell,i,n in zip(unique,starts,counts):
            if 1<n<scale**2*SURFACE_CELL_COVERAGE:
                fringe[cell] = ranges[order[i:i+n]]
    indices,expected = map(np.asarray,zip(*core))
    return indices,expected,support


def _match_projected_surface(surface, depth, camera, prior, candidates, *, fringe=None):
    indices,expected,support = surface
    if not candidates or depth.shape!=(camera["height"],camera["width"]):
        return None
    live = depth.ravel()[indices]
    valid = np.isfinite(live)&(live>0.)
    # A nearer inconsistent return in the projected core is occlusion, not a match.
    if np.any(valid & (live<expected-SUPPORT_BIN)):
        return None
    matches = valid & (np.abs(live-expected)<=SUPPORT_BIN)
    if matches.sum()<MIN_PIXELS or matches.mean()<SURFACE_COVERAGE:
        return None
    points = point_image(depth,camera)
    observed = _depth_support(depth,points,camera)
    if observed is None:
        return None
    usable,_,plane = observed
    if abs(plane-support)>SUPPORT_CLEARANCE:
        return None
    matches &= usable.ravel()[indices] & (points[...,2].ravel()[indices]>plane+SUPPORT_BIN/2)
    if matches.sum()<MIN_PIXELS or matches.mean()<SURFACE_COVERAGE:
        return None
    eye = np.asarray(camera["T_mount_camera"])[[3,7,11]]
    estimate = depth_estimate(points.reshape(-1,3)[indices[matches]],support,eye)
    if np.linalg.norm(np.subtract(estimate.pos_base,prior.pos_base))>=LOCK_RADIUS:
        return None
    supported = indices[matches]
    transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    detected = set()
    thin_matches = 0
    for candidate in candidates:
        nearby = np.linalg.norm(np.subtract(candidate.estimate.pos_base,estimate.pos_base))<LOCK_RADIUS
        if candidate.grasp_cloud is not None:
            xyz,fragment_support = candidate.grasp_cloud
            x,y,z = ((xyz-eye)@transform[:3,:3]).T
            cols = np.rint(camera["cx"]+camera["fx"]*x/z).astype(int)
            rows = np.rint(camera["cy"]+camera["fy"]*y/z).astype(int)
            if np.any((cols<0)|(cols>=depth.shape[1])|(rows<0)|(rows>=depth.shape[0])):
                if nearby:
                    return None
                continue
            cells = rows*camera["width"]+cols
            overlap = np.isin(cells,supported)
            if overlap.any():
                # Every fragment pixel must already be explained by the fresh
                # surface, not just the overlapping portion of a second object.
                explained = overlap.copy()
                if candidate.thin_surface and fringe:
                    for i in np.flatnonzero(~overlap):
                        samples = fringe.get(cells[i])
                        if samples is not None:
                            explained[i] = abs(z[i]-samples).min()<=SUPPORT_BIN
                if (not explained.all() or abs(fragment_support-plane)>SUPPORT_CLEARANCE
                        or not np.array_equal(xyz,points[rows,cols])):
                    return None
                detected.update(cells[overlap])
                thin_matches += candidate.thin_surface
                if thin_matches>1:
                    return None
                continue
        if nearby:
            return None
    return estimate if len(detected)>=MIN_PIXELS else None


def _batches(model, views, size, *args):
    if len(views)<=size:
        return np.asarray(model(views,*args))
    return np.concatenate([np.asarray(model(views[i:i+size],*args)) for i in range(0,len(views),size)])


class _UnresolvedRGB(SelectionError):
    """The RGB pass was inconclusive and may be checked using observed depth."""


def choose(candidates, query, score, cache, *, confirm=None, embed=None, reference=None,
           primary_evidence=None, verified_depth=None):
    try:
        return _choose_rgb(candidates,query,score,cache,confirm=confirm,embed=embed,
                           reference=reference,primary_evidence=primary_evidence,verified_depth=verified_depth)
    except _UnresolvedRGB as refusal:
        evidence = refusal.evidence or {}
        if (reference is not None or confirm is None or len(candidates)<2
                or "confidence" not in evidence or evidence.get("margin",0.)<=0.
                or evidence.get("ambiguity")=="model_conflict"
                or (evidence.get("ambiguity")=="duplicate_targets"
                    and (evidence.get("confirmer") or {}).get("view")!="wide")
                or not all(c.relief is not None and c.foreground is not None
                           and len(c.context)>=2 for c in candidates)):
            raise
        recovered = _recheck_views(candidates,query,score,confirm,evidence.get("ambiguity"))
        if recovered is None:
            raise
        return recovered


def _oblique_views(candidate):
    # Two orthographic reprojections of the same visible points. The horizontal
    # axes bracket the forward direction of the mount by 45 degrees. The small
    # cross-shaped point splats fill sampling gaps without inventing unseen backs.
    xyz = candidate.grasp_cloud[0]
    for sign in (-1.,1.):
        horizontal = np.array([sign,-1.,0.])/np.sqrt(2.)
        vertical = np.array([0.,0.,-1.])
        xy = xyz @ np.stack((horizontal,vertical)).T
        span = np.ptp(xy,axis=0).max()
        if not np.isfinite(span) or span<=0.:
            raise SelectionError("Invalid observed surface.",status="absent")
        centre = (xy.max(axis=0)+xy.min(axis=0))*.5
        x,y = np.rint((xy-centre)*53/span+35).astype(int).T
        order = np.argsort(-(xyz @ np.cross(horizontal,vertical)))
        image = np.full((72,72,3),128,dtype=np.uint8)
        for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(0,0)):
            image[y[order]+dy,x[order]+dx] = candidate.surface_rgb[order]
        yield image


def _recheck_views(candidates,query,score,confirm,ambiguity):
    # A single wide crop may include a neighbour while a mask can erase texture.
    # Recheck the whole description on aligned crops and normal-shaded depth.
    def read(model,images):
        values = _batches(model,images,MAX_CROPS,query)
        if (values.shape!=(len(images),) or not np.isfinite(values).all()
                or np.any((values<0.)|(values>1.))):
            raise SelectionError("Invalid evidence in the independent view check.",status="absent")
        return values

    groups = [(c.crop,*c.context[-2:],c.foreground) for c in candidates]
    rgb = read(score,[image for row in groups for image in row]).reshape(-1,4)
    base = descriptive_base(query)
    if np.max(rgb)<MIN_SUPPORT_SCORE and base is None:
        return None
    owl = np.stack([read(confirm,list(images)) for images in zip(*groups)],axis=1)

    def unique(values,threshold,gap):
        i,j = np.argsort(-values)[:2]
        if values[i]>=threshold and values[i]-values[j]>=gap:
            return int(i)

    def selected(i,primary,detector,branch):
        highest = float(primary[i])
        runner = float(np.max(np.delete(primary,i)))
        top = float(detector[i])
        second = float(np.max(np.delete(detector,i)))
        return candidates[i].estimate,dict(status="selected",branch=branch,proposal=i,
            query=query,candidates=len(candidates),confidence=highest,runner_up=runner,
            margin=highest-runner,wide_owl_confidence=float(owl[i,2]),
            confirmer=dict(model=semantic_owl.MODEL,view=branch,status="selected",
                           confidence=top,runner_up=second,margin=top-second))

    def primary_lead(values,threshold,ratio):
        i,j = np.argsort(-values)[:2]
        if values[i]>values[j] and values[i]>=threshold and values[i]*(1-values[j])>=ratio*values[j]*(1-values[i]):
            return int(i)

    # Local appearance and the first contextual crop can disambiguate nearby
    # detections if each independently favours the same proposal.
    local = primary_lead(rgb[:,0],STRONG_SCORE,STRONG_RATIO)
    if (local is not None and all(unique(owl[:,v],semantic_owl.STRONG_SCORE,
            semantic_owl.STRONG_MARGIN)==local for v in (0,1,2))
            and primary_lead(rgb[:,1],STRONG_SCORE,MIN_SUPPORT_RATIO)==local
            and rgb[local,3]>=STRONG_SCORE and owl[local,3]>=semantic_owl.MIN_SCORE
            and primary_lead(rgb[:,3],MIN_SCORE,MIN_RATIO) in (local,None)
            and owl[local,1]>OWL_DISAGREEMENT_RATIO*np.max(np.delete(owl[:,1],local))
            and np.count_nonzero(owl[:,0]>=semantic_owl.STRONG_SCORE)==1
            # No competing detection may be comparable at its best scale.
            and owl[local].max()>OWL_DISAGREEMENT_RATIO*np.delete(owl,local,axis=0).max()
            and not np.any((np.arange(len(owl))!=local) & (rgb[:,3]==rgb[local,3])
                           & (owl[:,3]>=semantic_owl.STRONG_SCORE))):
        return selected(local,rgb[:,0],owl[:,0],"tight-context-consensus")

    if ambiguity or np.any(np.sum(owl>=semantic_owl.STRONG_SCORE,axis=0)>1):
        return None
    consensus = [unique(v,semantic_owl.MIN_SCORE,semantic_owl.STRONG_MARGIN) for v in owl.T]
    i = consensus[0]
    if (i is not None and all(index==i for index in consensus)
            and all(primary_lead(v,MIN_SUPPORT_SCORE,MIN_RATIO)==i for v in rgb[:,1:3].T)):
        return selected(i,rgb[:,1],owl[:,3],"four-view-consensus")

    # The relief has no texture or neighbouring object pixels. Unlike another
    # intensity crop, it provides independent shape evidence.
    relief = [c.relief for c in candidates]
    shape = read(confirm,relief)
    shape_rgb = read(score,relief)
    i = unique(shape,semantic_owl.MIN_SCORE,semantic_owl.MIN_MARGIN)
    if i is not None and not np.any(np.delete(owl,i,axis=0)>=semantic_owl.STRONG_SCORE):
        wide = primary_lead(rgb[:,2],MIN_SCORE,MIN_RATIO)
        tight = primary_lead(rgb[:,0],MIN_SCORE,MIN_RATIO)
        if (wide==i and (tight==i and max(owl[i,0],owl[i,3])>=semantic_owl.MIN_SUPPORT_SCORE
                         or shape[i]>=semantic_owl.STRONG_SCORE)
                or tight==i and primary_lead(shape_rgb,MIN_SCORE,MIN_RATIO)==i):
            return selected(i,rgb[:,2] if wide==i else rgb[:,0],shape,"depth-consensus")
    if (consensus[0] is not None and len(set(consensus))==1
            and primary_lead(shape_rgb,MIN_SCORE,MIN_RATIO)==consensus[0]):
        return selected(consensus[0],shape_rgb,owl[:,3],"relief-consensus")

    # Long descriptions can be weak on isolated silhouettes. Use the noun as
    # a second prompt only when the full instruction is independently supported.
    model = getattr(score,"__self__",None)
    if (base is None or not callable(getattr(model,"evidence",None))
            or np.any(owl>=semantic_owl.STRONG_SCORE)
            or not all(c.surface_rgb is not None and c.grasp_cloud is not None for c in candidates)):
        return None
    context = [c.context[-1] for c in candidates]
    total = np.zeros(len(candidates))
    for text in (query,base):
        logits,margins = model.evidence(context+relief,text)
        if (logits.shape!=(2*len(candidates),) or margins.shape!=logits.shape
                or not np.isfinite([logits,margins]).all()):
            return None
        wide,depth = np.split(logits,2)
        leader = unique(depth,-np.inf,semantic_competition.agreement_gap()/2.)
        if (leader is None or wide[leader]<np.log(MIN_SCORE/(1-MIN_SCORE))
                or margins[leader]<-np.log(MIN_RATIO) or wide[leader]<np.max(wide)-semantic_competition.agreement_gap()):
            return None
        if text==query:
            target = leader
        elif leader!=target:
            return None
        total += wide
    if (total[target]<=np.max(np.delete(total,target))
            or any(primary_lead(v,MIN_SCORE,MIN_RATIO) not in (target,None)
                   for v in rgb[:,[0,3]].T)):
        return None
    sides = [view for c in candidates for view in _oblique_views(c)]
    paired = read(confirm,sides).reshape(-1,2)
    # A side can expose a detail hidden in the other projection. Require the
    # peak and the average to pick the same unique target across both sides.
    average = paired.mean(axis=1)
    if average[target]<semantic_owl.MIN_SUPPORT_SCORE or average[target]<=np.max(np.delete(average,target)):
        return None
    support = paired.max(axis=1)
    if unique(support,semantic_owl.MIN_SUPPORT_SCORE,semantic_owl.MIN_SUPPORT_MARGIN)==target:
        return selected(target,np.exp(-np.logaddexp(0.,-total/2)),support,"oblique-consensus")


def _choose_rgb(candidates, query, score, cache, *, confirm=None, embed=None, reference=None,
           primary_evidence=None, verified_depth=None):
    if not candidates:
        raise SelectionError("Requested object is absent: no visible depth proposals.",
                             status="absent",query=query,candidates=0)
    if len(candidates)>MAX_CANDIDATES:
        raise SelectionError("Requested object is ambiguous: too many visible candidates.",
                             status="ambiguous",query=query,candidates=len(candidates))
    groups = [(c.crop,*c.context,*(() if c.foreground is None else (c.foreground,))) for c in candidates]
    crops = [crop for group in groups for crop in group]
    key = (query,tuple((c.shape,sha256(c).digest()) for c in crops))
    scores = cache.get(key)
    if scores is None:
        raw = _batches(score,crops,MAX_CROPS*4,query)
        if raw.shape!=(len(crops),) or not np.isfinite(raw).all() or np.any((raw<0)|(raw>1)):
            raise SelectionError("Semantic model returned invalid scores.",status="ambiguous",query=query,candidates=len(candidates))
        def pool(row,candidate):
            if candidate.foreground is None:
                return float(np.median(row))
            context,foreground = np.clip([np.median(row[:-1]),row[-1]],1e-12,1-1e-12)
            odds = np.sqrt(context/(1-context)*foreground/(1-foreground))
            return float(odds/(1+odds))
        scores = tuple(pool(row,candidate) for row,candidate in zip(
            np.split(raw,np.cumsum([len(g) for g in groups[:-1]])),candidates))
        if len(cache)>=16:
            cache.pop(next(iter(cache)))
        cache[key] = scores
    if len(scores)!=len(candidates) or not np.isfinite(scores).all():
        raise SelectionError("Semantic model returned invalid scores.",status="ambiguous",query=query,candidates=len(candidates))
    ranked = sorted(range(len(scores)),key=lambda i:-scores[i])
    best = ranked[0]
    runner_up = scores[ranked[1]] if len(ranked)>1 else 0.
    margin = scores[best]-runner_up
    wins = scores[best]*(1-runner_up)
    runner = runner_up*(1-scores[best])
    separated = wins>=MIN_RATIO*runner
    primary_pass = separated and scores[best]>=MIN_SCORE
    evidence = dict(query=query,confidence=scores[best],runner_up=runner_up,margin=margin,candidates=len(scores))

    wide = None

    def selected(branch):
        if wide is not None:
            evidence["wide_owl_confidence"] = float(wide[best])
        return candidates[best].estimate,dict(status="selected",branch=branch,proposal=best,**evidence)

    enough_support = scores[best]>=MIN_SUPPORT_SCORE and wins>=MIN_SUPPORT_RATIO*runner
    # Only a physically verified reference may request another *live* depth
    # check when exactly one pooled language score clears the detection floor.
    depth_check = (reference is not None and verified_depth is not None
                   and scores[best]>=MIN_SCORE>runner_up and primary_evidence is not None
                   and all(c.foreground is not None and c.grasp_cloud is not None for c in candidates))
    if confirm is not None and (enough_support or scores[best]>=MIN_SCORE):
        def read_view(name, views):
            view_key = ("owlv2",name,key)
            if view_key not in cache:
                raw = _batches(confirm,views,MAX_CROPS,query)
                if (raw.shape!=(len(candidates),) or not np.isfinite(raw).all()
                        or np.any((raw<0)|(raw>1))):
                    raise SelectionError("OWLv2 returned invalid confirmation scores.",status="absent",**evidence)
                if len(cache)>=16:
                    cache.pop(next(iter(cache)))
                cache[view_key] = raw
            return cache[view_key]

        def confirm_view(independent, view, *, added_evidence=False, weak=False):
            ranked = np.argsort(-independent,kind="stable")
            top = float(independent[ranked[0]])
            second = float(independent[ranked[1]]) if len(ranked)>1 else 0.
            gap = top-second
            if weak:
                accepted = (scores[best]>=STRONG_SCORE and wins>=STRONG_RATIO*runner
                            and top>=semantic_owl.MIN_SUPPORT_SCORE and gap>=semantic_owl.MIN_SUPPORT_MARGIN)
            else:
                accepted = (top>=semantic_owl.MIN_SCORE and gap>=semantic_owl.MIN_MARGIN
                            and (primary_pass or added_evidence and top>=semantic_owl.STRONG_SCORE
                                 and gap>=semantic_owl.STRONG_MARGIN))
            evidence["confirmer"] = dict(model=semantic_owl.MODEL,confidence=top,runner_up=second,margin=gap,
                                         view=view,status="selected" if accepted else "absent")
            return accepted,ranked[0]==best

        wide_crops = [c.context[-1] if c.context else c.crop for c in candidates]

        def require_unique(values, view, *, defer=False):
            if len(values)<2:
                return
            first,second = np.argsort(-values,kind="stable")[:2]
            top,rival = map(float,values[[first,second]])
            strong = semantic_owl.STRONG_SCORE
            lead = top-rival
            primary_owl = float(values[best])
            conflict = (primary_pass and first!=best and primary_owl>=strong
                        and top-primary_owl>=semantic_owl.STRONG_MARGIN
                        and top>OWL_DISAGREEMENT_RATIO*primary_owl)
            duplicate = (rival>=strong
                         and (lead<semantic_owl.STRONG_MARGIN
                              or top-strong<=OWL_DISAGREEMENT_RATIO*(rival-strong)))
            if conflict or duplicate:
                if defer:
                    return "model_conflict" if conflict else "duplicate_targets"
                details = dict(model=semantic_owl.MODEL,status="ambiguous",view=view,
                               confidence=top,runner_up=rival,margin=lead)
                message = ("OWLv2 strongly disagrees with the visual reference." if reference is not None
                           else "The vision models selected different proposals.") if conflict else (
                               "Multiple depth proposals credibly match the request.")
                rejection = _UnresolvedRGB if duplicate and not conflict and view=="wide" else SelectionError
                raise rejection(message,status="ambiguous",**dict(
                    evidence,confirmer=details,ambiguity="model_conflict" if conflict else "duplicate_targets"))

        wide = read_view("wide",wide_crops)
        # A wide box can contain a neighbouring object. Defer its veto only if
        # every proposal can be tested against its own depth-isolated pixels.
        arbitrate_reference = (reference is not None and (enough_support or depth_check)
                               and primary_evidence is not None
                               and all(c.foreground is not None for c in candidates))
        wide_conflict = require_unique(wide,"wide",defer=arbitrate_reference)

        if embed is not None and sum(wide>=semantic_owl.MIN_SCORE)>1:
            peers = [i for i,c in enumerate(candidates)
                     if c.foreground is not None and wide[i]>=semantic_owl.MIN_SCORE]
            if best in peers and len(peers)>1:
                tight_crops = [c.crop for c in candidates]
                tight_scores = _batches(score,tight_crops,MAX_CROPS,query)
                tight_owl = read_view("tight",tight_crops)
                foreground = [c.crop if c.foreground is None else c.foreground for c in candidates]
                masked_owl = read_view("foreground",foreground)
                for i in peers:
                    if i==best or min(tight_scores[[best,i]])<MIN_SCORE:
                        continue
                    top,rival = sorted(tight_scores[[best,i]],reverse=True)
                    if (top*(1-rival)>=MIN_RATIO*rival*(1-top)
                            or min(tight_owl[[best,i]])<semantic_owl.MIN_SCORE
                            or min(masked_owl[[best,i]])<semantic_owl.MIN_SCORE):
                        continue
                    views = (tight_crops[best],tight_crops[i],foreground[best],foreground[i])
                    if any(np.array_equal(a,b) for a,b in zip(views[:2],views[2:])):
                        continue
                    vectors = np.asarray(embed(views))
                    norms = np.linalg.norm(vectors,axis=1)
                    if not np.isfinite(norms).all() or np.any(norms<=0.):
                        continue
                    vectors = vectors/norms[:,None]
                    similarity = np.sum(vectors[::2]*vectors[1::2],axis=1)
                    if np.all(similarity>=MEMORY_SIMILARITY):
                        raise SelectionError("Multiple depth proposals credibly match the request.",
                                             status="ambiguous",ambiguity="duplicate_targets",**evidence)

    if confirm is not None and (enough_support or depth_check):
        def require_grounded_wide(wide):
            context = float(wide[best])
            strong = semantic_owl.STRONG_SCORE
            if (context*(1-strong)<=MAX_CONTEXT_ODDS_GAIN*strong*(1-context)
                    or candidates[best].foreground is None):
                return
            foreground = read_view("foreground",
                [c.crop if c.foreground is None else c.foreground for c in candidates])
            local = float(foreground[best])
            if local>=semantic_owl.STRONG_SCORE or context*(1-local)<=MAX_CONTEXT_ODDS_GAIN*local*(1-context):
                return
            tight = read_view("tight",[c.crop for c in candidates])
            local = max(local,float(tight[best]))
            if local>=semantic_owl.STRONG_SCORE or context*(1-local)<=MAX_CONTEXT_ODDS_GAIN*local*(1-context):
                return
            if all(len(c.context)>1 for c in candidates):
                medium = read_view("medium",[c.context[-2] for c in candidates])
                second = float(np.max(np.delete(medium,best))) if len(medium)>1 else 0.
                if medium[best]>=context and medium[best]-second>=semantic_owl.MIN_MARGIN:
                    return
            if primary_evidence is not None:
                contrast_key = ("foreground-contrast",key)
                if contrast_key not in cache:
                    prop = candidates[best]
                    logits,margin = np.asarray(primary_evidence([prop.crop,prop.foreground],query))
                    minimum_logit = np.log(STRONG_SCORE/(1-STRONG_SCORE))
                    if len(cache)>=16:
                        cache.pop(next(iter(cache)))
                    cache[contrast_key] = (margin.shape==(2,) and np.isfinite([logits,margin]).all()
                                           and np.all(margin>0.) and np.all(logits>=minimum_logit))
                if cache[contrast_key]:
                    return
            evidence["confirmer"]["status"] = "absent"
            raise SelectionError("The wide camera match is not corroborated on the depth proposal.",
                                 status="absent",**evidence)

        if reference is not None:
            vectors = _batches(embed,[c.crop for c in candidates],MAX_CROPS).astype(float,copy=False)
            anchor = np.asarray(reference,dtype=float)
            norms = np.linalg.norm(vectors,axis=1)
            if (anchor.shape!=vectors.shape[1:] or not np.isfinite(anchor).all()
                    or not np.isfinite(norms).all() or np.any(norms<=0)
                    or not np.isclose(np.linalg.norm(anchor),1.,atol=1e-5)):
                raise SelectionError("Invalid visual reference.",status="absent",**evidence)
            similarities = (vectors@anchor)/norms
            ranked = np.argsort(-similarities,kind="stable")
            similarity = float(similarities[ranked[0]])
            next_similarity = float(similarities[ranked[1]]) if len(ranked)>1 else 0.
            evidence["memory"] = dict(similarity=similarity,runner_up=next_similarity,
                                      margin=similarity-next_similarity)
            if similarity<MEMORY_SIMILARITY:
                raise SelectionError("The visual reference is absent from the camera view.",status="absent",
                                     reference_mismatch=True,**evidence)
            if similarity-next_similarity<MEMORY_MARGIN or ranked[0]!=best:
                raise SelectionError("Visual memory and fresh language do not identify one proposal.",
                                     status="ambiguous",reference_mismatch=True,**evidence)
            strong_language = primary_pass and wins>=MEMORY_LANGUAGE_RATIO*runner
            if not strong_language and not depth_check:
                raise SelectionError("The visual reference lacks strong current language evidence.",status="absent",**evidence)
            confirmed,same = confirm_view(wide,"wide")
            if confirmed and same and not wide_conflict and strong_language:
                require_grounded_wide(wide)
                return selected("memory-wide")
            evidence.pop("confirmer")
            # A weak detector response is not a competing detection. For a
            # strong language match reserve arbitration for a genuine veto.
            if arbitrate_reference and (wide_conflict or not strong_language):
                foreground = read_view("foreground",[c.foreground for c in candidates])
                minimum_logit = np.log(STRONG_SCORE/(1-STRONG_SCORE))
                credible = []
                for i,candidate in enumerate(candidates):
                    # An OWL rival remains ambiguous unless both RGB views
                    # independently favour a different class over this request.
                    if i!=best and max(wide[i],foreground[i])<semantic_owl.STRONG_SCORE:
                        continue
                    local = np.asarray(primary_evidence([candidate.crop,candidate.foreground],query))
                    if local.shape!=(2,2) or not np.isfinite(local).all():
                        raise SelectionError("The visual reference has invalid current RGB evidence.",
                                             status="absent",**evidence)
                    logits,margins = local
                    if i!=best:
                        # Apply the same two-view strength test to a rival as
                        # to the winner. A marginal class lead cannot dismiss
                        # a second detection supported by both local crops.
                        near_tie = (np.all(logits>=minimum_logit)
                                    and np.any(margins>-semantic_competition.agreement_gap()))
                        if not np.all(margins<0.) or near_tie:
                            credible.append(i)
                    elif np.all(logits>=minimum_logit):
                        # A near-tie with a broader class is inconclusive. On a
                        # verified replay require an independent observation of
                        # the same isolated proposal, never memory by itself.
                        supported = (np.all(margins>0.) or
                                     depth_check and np.all(margins>-semantic_competition.agreement_gap()))
                        if not supported:
                            continue
                        if strong_language and foreground[i]>=semantic_owl.STRONG_SCORE:
                            credible.append(i)
                        elif depth_check:
                            shaded = [semantic_relief.shade(c,*verified_depth) for c in candidates]
                            if any(n<MIN_PIXELS or f<semantic_relief.MIN_VALID_FRACTION for _,n,f in shaded):
                                continue
                            crops = [rgb for rgb,_,_ in shaded]
                            hashes = tuple(sha256(rgb).digest() for rgb in crops)
                            relief = read_view(("depth",hashes),crops)
                            evidence["owl_depth"] = relief.tolist()
                            other = np.max(np.delete(relief,best),initial=0.)
                            if (relief[best]>=semantic_owl.MIN_SCORE
                                    and relief[best]-other>=semantic_owl.STRONG_MARGIN
                                    and other<semantic_owl.MIN_SCORE):
                                credible.append(i)
                evidence["consensus"] = dict(credible=credible,wide_conflict=wide_conflict,
                                             owl_foreground=foreground.tolist())
                if credible!=[best]:
                    raise SelectionError("Current views do not uniquely support the visual reference.",
                                         status="ambiguous" if credible else "absent",**evidence)
                return selected("memory-evidence-consensus")
            views = [wide]
            if any(c.context for c in candidates):
                views.append(read_view("tight",[c.crop for c in candidates]))
                require_unique(views[-1],"tight")
            if arbitrate_reference:
                views.append(read_view("foreground",[c.foreground for c in candidates]))
                require_unique(views[-1],"foreground")
            for values in views:
                top = float(np.max(values))
                if top>=.01 and top-values[best]>=.005 and top>4*values[best]:
                    raise SelectionError("OWLv2 strongly disagrees with the visual reference.",
                                         status="ambiguous",**evidence)
            return selected("memory-no-strong-owl-disagreement")

        confirmed,same = confirm_view(wide,"wide")
        if confirmed and same:
            require_grounded_wide(wide)
            return selected("wide")
        views = [("wide",wide)]
        if any(c.context for c in candidates):
            tight = read_view("tight",[c.crop for c in candidates])
            require_unique(tight,"tight")
            pooled = np.maximum(wide,tight)
            views = [("wide+tight",pooled),("wide",wide),("tight",tight)]
            confirmed,same = confirm_view(pooled,"wide+tight",
                                          added_evidence=tight[best]>1.25*wide[best])
            if confirmed and same:
                return selected("wide+tight")
        if primary_pass and len(candidates)>1 and wins>=OVERWHELMING_RATIO*runner:
            if any((top := float(np.max(values)))>=semantic_owl.MIN_SCORE
                   and top-values[best]>=semantic_owl.STRONG_MARGIN
                   and top>OWL_DISAGREEMENT_RATIO*values[best] for _,values in views):
                raise _UnresolvedRGB("The vision models selected different proposals.",
                                     status="ambiguous",**evidence)
            for name,values in views:
                top = float(values[best])
                second = float(np.max(np.delete(values,best)))
                if top>=semantic_owl.MIN_SUPPORT_SCORE and top>second:
                    evidence["confirmer"] = dict(model=semantic_owl.MODEL,confidence=top,runner_up=second,
                                                 margin=top-second,view=name+"-relative",status="selected")
                    return selected(name+"-relative")
        if not confirmed:
            confirmed,same = confirm_view(wide,"wide-support",weak=True)
            if confirmed and same:
                return selected("wide-support")
        if confirmed:
            raise _UnresolvedRGB("The vision models selected different proposals.",
                                 status="ambiguous",**evidence)
    if reference is not None:
        raise _UnresolvedRGB("The visual reference lacks fresh language evidence.",status="absent",**evidence)
    if confirm is not None and primary_pass:
        raise _UnresolvedRGB("Requested object is absent or not independently recognizable by OWLv2.",
                             status="absent",**evidence)
    if scores[best]<MIN_SCORE or runner_up<MIN_COMPETITOR and not separated:
        raise _UnresolvedRGB("Requested object is absent or not recognizable in the camera view.",
                             status="absent",**evidence)
    if not separated:
        raise _UnresolvedRGB("Requested object is ambiguous among the visible candidates.",
                             status="ambiguous",**evidence)
    return selected("primary-only")


def _verified_rival_check(prop, evidence, confirm):
    """Corroborate an uncertain name with live RGB-D on a verified replay."""
    result = evidence["competition"]
    conflict = result.get("rgb_conflict")
    relief = evidence.get("rgb_conflict_relief",{})
    # Never rebut a strong primary rival or a contradiction in either depth
    # model. All three RGB leads must be inside the ordinary ambiguity band.
    if (not conflict or max(conflict["siglip_margin"])>=semantic_competition.agreement_gap()
            or relief.get("reason")!="not_corroborated"
            or not relief["request_siglip"]>relief["siglip"]
            or not relief["request_owl"]>OWL_DISAGREEMENT_RATIO*relief["owl"]
            or relief["request_owl"]<semantic_owl.MIN_SUPPORT_SCORE):
        return False
    requested = np.array([result["target"]["owl"],evidence["wide_owl_confidence"]])
    if not np.all(requested>=semantic_owl.STRONG_SCORE):
        return False
    rival = np.asarray(confirm([prop.foreground,prop.context[-1]], conflict["prompt"]),dtype=float)
    if rival.shape!=(2,) or not np.all((0.<=rival)&(rival<=1.)):
        return False
    evidence["replay_rival_check"] = dict(requested=requested.tolist(),rival=rival.tolist())
    return bool(np.all(rival<semantic_owl.STRONG_SCORE)
                and np.all(requested>=rival+semantic_owl.STRONG_MARGIN)
                and np.all(requested>OWL_DISAGREEMENT_RATIO*rival))


def select_visible(candidates, query, score, cache, *, confirm, embed=None, reference=None,
                   supports_clause=None, primary_evidence=None, competition=None, depth_context=None,
                   verified_reference=False):
    target,modifier = parts(query)
    estimate,evidence = choose(candidates,query,score,cache,confirm=confirm,
                               embed=embed,reference=reference,primary_evidence=primary_evidence,
                               verified_depth=depth_context if verified_reference else None)
    weak = (evidence.get("confidence",1.)<JOINT_WEAK_PRIMARY
            and evidence.get("wide_owl_confidence",1.)<semantic_owl.STRONG_SCORE)
    grounded_agreement = False
    if competition is not None:
        prop = next(c for c in candidates if c.estimate is estimate)
        if (depth_context is not None and primary_evidence is not None
                and evidence.get("wide_owl_confidence",0.)>=semantic_owl.STRONG_SCORE):
            if prop.foreground is None:
                raise SelectionError("The wide detector match has no depth-isolated RGB evidence.",
                                     **dict(evidence,status="ambiguous"))
            logits,margins = np.asarray(primary_evidence([prop.crop,prop.foreground],query))
            if logits.shape!=(2,) or margins.shape!=(2,) or not np.isfinite([logits,margins]).all():
                raise SelectionError("The wide detector match has invalid RGB evidence.",
                                     **dict(evidence,status="ambiguous"))
            grounded_floor = np.log(JOINT_WEAK_PRIMARY/(1.-JOINT_WEAK_PRIMARY))
            grounded_agreement = bool(np.all(margins<0.)
                                      and np.all(logits+margins<grounded_floor))
        if prop.foreground is not None:
            shortlist = False
            if weak and primary_evidence is not None and len(prop.context)>1:
                logits,margin = np.asarray(primary_evidence([prop.context[-2]],query))
                if margin.shape==(1,) and np.isfinite([logits,margin]).all():
                    evidence["intermediate_margin"] = float(margin[0])
                    shortlist = margin[0]<0.
            wide = (prop.context[-1] if len(prop.context)>1
                    and evidence.get("wide_owl_confidence",0.)>=semantic_owl.STRONG_SCORE else None)
            key = ("competition",query,sha256(prop.crop).digest(),sha256(prop.foreground).digest(),shortlist,
                   None if wide is None else sha256(wide).digest(),grounded_agreement)
            if key not in cache:
                result = semantic_competition.compare(prop.crop,prop.foreground,query,target,
                                                      competition,confirm,shortlist=shortlist,cross_view=True,wide=wide,
                                                      grounded_agreement=grounded_agreement)
                if len(cache)>=16:
                    cache.pop(next(iter(cache)))
                cache[key] = result
            result = cache[key]
            evidence["competition"] = result
            if result["veto"] is not None:
                evidence["branch"] = "competitor-veto-after-"+evidence["branch"]
                raise SelectionError("A competing object class is better supported on the depth proposal.",
                                     status="ambiguous",**{k:v for k,v in evidence.items() if k!="status"})
            conflict = result.get("rgb_conflict") or result.get("grounded_rival")
            if conflict is not None:
                if depth_context is not None:
                    depth,camera = depth_context
                    rival = conflict["prompt"]
                    evidence["rgb_conflict_relief"] = semantic_relief.corroborate(
                        prop,depth,camera,query,(rival,),competition,confirm,MIN_PIXELS)
                relief = evidence.get("rgb_conflict_relief",{})
                masked_lead = conflict["siglip_margin"][1]
                replay_supported = (verified_reference and evidence.get("branch")=="memory-evidence-consensus"
                                    and _verified_rival_check(prop,evidence,confirm))
                if not replay_supported and not (relief.get("reason")=="not_corroborated"
                        and relief["request_siglip"]>=relief["siglip"]+masked_lead
                        and relief["request_owl"]>=semantic_owl.STRONG_SCORE
                        and relief["request_owl"]>=relief["owl"]+semantic_owl.STRONG_MARGIN):
                    prefix = "rgb-conflict" if result.get("rgb_conflict") else "weak-grounded-rgb"
                    evidence["branch"] = prefix+"-after-"+evidence["branch"]
                    raise SelectionError("The wide detector match conflicts with RGB evidence on the depth proposal.",
                                         **dict(evidence,status="ambiguous"))
            if shortlist:
                wide = prop.context[-1]
                wide_key = ("wide-rival",key,sha256(wide).digest())
                if wide_key not in cache:
                    match = semantic_competition.corroborate_wide(
                        wide,query,result["wide_rivals"],confirm,masked_request=result["target"]["owl"])
                    if len(cache)>=16:
                        cache.pop(next(iter(cache)))
                    cache[wide_key] = match
                if cache[wide_key] is not None:
                    evidence["wide_rival"] = cache[wide_key]
                    evidence["branch"] = "joint-weak-veto-after-"+evidence["branch"]
                    raise SelectionError("Requested object is absent or not recognizable: a rival corroborates contradictory context.",
                                         status="absent",**{k:v for k,v in evidence.items() if k!="status"})
            if prop.context and "wide_owl_confidence" in evidence and result["cross_view_rivals"]:
                wide = prop.context[-1]
                cross_key = ("cross-view-rival",key,sha256(wide).digest(),evidence["wide_owl_confidence"])
                if cross_key not in cache:
                    match = semantic_competition.corroborate_views(
                        wide,prop.foreground,result["cross_view_rivals"],confirm,
                        wide_request=evidence["wide_owl_confidence"],masked_request=result["target"]["owl"],
                        masked_scores={row["prompt"]:row["owl"] for row in result["alternatives"]})
                    if len(cache)>=16:
                        cache.pop(next(iter(cache)))
                    cache[cross_key] = match
                if cache[cross_key] is not None:
                    evidence["cross_view_rival"] = cache[cross_key]
                    raise SelectionError("A competing object class is strongly supported across camera views.",
                                         **dict(evidence,status="ambiguous"))
            rival = result.get("pooled_rival")
            if rival and len(prop.context)>1:
                # The tight and isolated crops overlap. Require a third scale to
                # confirm the rival before rejecting a wide-context detection.
                middle = prop.context[-2]
                if not any(np.array_equal(middle,view) for view in (prop.crop,prop.foreground,prop.context[-1])):
                    scores = np.asarray([score([middle],label) for label in (query,rival["prompt"])],dtype=float)
                    if scores.shape!=(2,1) or not np.all((0.<=scores)&(scores<=1.)):
                        raise SelectionError("Invalid intermediate RGB competition scores.",
                                             **dict(evidence,status="ambiguous"))
                    request_score,rival_score = scores[:,0].tolist()
                    if rival_score>request_score and rival_score>=STRONG_SCORE:
                        evidence["intermediate_scores"] = dict(request=request_score,rival=rival_score)
                        evidence["branch"] = "pooled-rival-after-"+evidence["branch"]
                        raise SelectionError("Requested object is absent or not recognizable: three RGB scales favour a detected rival.",
                                             **dict(evidence,status="absent"))
    if not modifier:
        return estimate,evidence
    details = {k:v for k,v in evidence.items() if k!="status"}

    def selected():
        bare = query.split(" with ",1)[0].split(" for ",1)[0]
        if supports_clause is not None and bare!=query:
            candidate = next(c for c in candidates if c.estimate is estimate)
            if not supports_clause((candidate.crop,*candidate.context),query,bare):
                raise SelectionError("The current camera views do not support the requested description.",
                                     status="unsupported_description",**details)
        return estimate,evidence

    def part(text):
        try:
            selected,report = choose(candidates,text,score,cache,confirm=confirm,
                                     primary_evidence=primary_evidence)
        except SelectionError as exc:
            if not exc.evidence or "confidence" not in exc.evidence:
                raise
            selected,report = None,exc.evidence
        return selected,report

    def strength(report):
        top,runner = report["confidence"],report["runner_up"]
        return top*(1-runner)/max(runner*(1-top),1e-12)

    def veto(modifier_estimate,modifier_report,head_report):
        return (modifier_estimate is estimate
                or strength(evidence)<=max(strength(head_report),strength(modifier_report)))

    head_estimate,head_report = part(target)
    if head_estimate is estimate:
        return selected()
    if head_estimate is not None:
        raise SelectionError("The object description and its head select different proposals.",
                             status="ambiguous",head=target,**details)
    modifier_estimate,modifier_report = part(modifier)
    if veto(modifier_estimate,modifier_report,head_report):
        raise SelectionError("The modifier cannot establish the requested kind of object.",
                             status="absent",head=target,**details)
    return selected()


def _supports_shallow_lock(selection):
    if not selection or selection.get("status")!="selected":
        return False
    if selection.get("method")=="calibrated":
        return SURE<=selection.get("confidence",float("nan"))<=1.
    top,runner = (selection.get(key,float("nan")) for key in ("confidence","runner_up"))
    confirmer = selection.get("confirmer") or {}
    owl,margin = (confirmer.get(key,float("nan")) for key in ("confidence","margin"))
    return (MIN_SCORE<=top<=1. and 0.<=runner<=1. and top*(1-runner)>=MIN_RATIO*runner*(1-top)
            and confirmer.get("status")=="selected" and semantic_owl.STRONG_SCORE<=owl<=1.
            and semantic_owl.STRONG_MARGIN<=margin<=owl)


def _contradictory_skill(crop, query, references, embed, model, *, trusted=None, direct=None,
                         corroborate_direct=None):
    if trusted is not None and direct is not None and not references:
        trusted.update(direct)
    if not references or model is None:
        return None
    labels = tuple(references)
    anchors = np.asarray(list(references.values()),dtype=float)
    vector = np.asarray(embed([crop]),dtype=float)
    if vector.shape!=(1,anchors.shape[1]):
        return None
    norm = np.linalg.norm(vector[0])
    if not np.isfinite(norm) or norm<=0.:
        return None
    cosines = np.clip(anchors@(vector[0]/norm)/np.linalg.norm(anchors,axis=1),-1.,1.)
    ranked = sorted(zip(labels,cosines),key=lambda row:-row[1])
    if (len(ranked)<2 and trusted is None) or (direct is None and ranked[0][1]<MEMORY_SIMILARITY):
        return None
    target = parts(query)[0]
    requested = tuple(dict.fromkeys((query,target)))
    heads = tuple(parts(label)[0] for label in labels)
    phrases = tuple(dict.fromkeys((*labels,*heads)))
    with model.torch.inference_mode():
        text = model.text((*requested,*phrases))
        forward = semantic_competition.text_similarity(text,len(requested)+len(phrases),len(requested))
        vectors = text.reshape(len(requested)+len(phrases),len(semantic_competition.semantic_model.TEMPLATES),-1)
        reverse = (vectors[len(requested):]*vectors[0]).sum(dim=-1).mean(dim=-1)
    affinities = dict(zip(phrases,forward.float().cpu().tolist()))
    reverse = dict(zip(phrases,reverse.float().cpu().tolist()))
    words = set(re.findall(r"\w+",query))

    def alias(label):
        return (parts(label)[0]==target or set(label.split())<=words
                or set(query.split())<=set(re.findall(r"\w+",label))
                or max(affinities[label],reverse[parts(label)[0]])>=semantic_competition.NEAR_PARAPHRASE_SIMILARITY)

    if not np.isfinite([*affinities.values(),*reverse.values()]).all():
        return None
    other = [row for row in ranked if not alias(row[0])]
    same = [row for row in ranked if alias(row[0])]
    if trusted is not None and direct is not None:
        if not other or direct["similarity"]-other[0][1]>=MEMORY_MARGIN:
            trusted.update(direct)
    elif trusted is not None and same:
        label,cosine = same[0]
        runner = max((score for name,score in ranked if name!=label),default=0.)
        if cosine>=MEMORY_SIMILARITY and cosine-runner>=MEMORY_MARGIN:
            trusted.update(label=label,similarity=float(cosine),margin=float(cosine-runner))
    if not other or other[0][1]<MEMORY_SIMILARITY or not same and len(other)<2:
        return None
    baseline = same[0] if same else other[1]
    label,cosine = other[0]
    if (cosine-baseline[1]>=MEMORY_MARGIN
            and corroborate_direct is not None and direct is not None
            and np.isfinite([direct["similarity"],direct["margin"]]).all()
            and direct["similarity"]>=max(MEMORY_SIMILARITY,cosine+MEMORY_MARGIN)
            and direct["margin"]>=MEMORY_MARGIN and corroborate_direct(label,cosine)):
        baseline = max((baseline,(query,direct["similarity"])),key=lambda row:row[1])
    margin = float(cosine-baseline[1])
    if margin>=MEMORY_MARGIN:
        return dict(label=label,similarity=float(cosine),comparison_label=baseline[0],
                    comparison_similarity=float(baseline[1]),comparison_is_alias=bool(same),margin=margin)
    return None


def _independent_memory_views(features, reference, tight_similarity):
    anchor = np.asarray(reference,dtype=float)
    vectors = np.asarray(features,dtype=float)
    if vectors.ndim!=2 or vectors.shape[0]!=2 or anchor.shape!=(vectors.shape[1],):
        return None
    norms = np.linalg.norm(vectors,axis=1)*np.linalg.norm(anchor)
    if not np.isfinite(norms).all() or np.any(norms<=0.):
        return None
    cosines = (vectors@anchor)/norms
    if not np.isfinite(cosines).all():
        return None
    cleared = np.all(cosines<MEMORY_SIMILARITY) and np.all(tight_similarity-cosines>=MEMORY_MARGIN)
    return dict(wide_similarity=float(cosines[0]),relief_similarity=float(cosines[1]),
                corroborated=bool(cleared))


def _refutes_skill(candidate, depth, camera, query, contradiction, model, confirm, *,
                   direct=False, rival_reference=None):
    per_view = []
    net = None
    relief_state = "unavailable"
    independent = None

    def verdict(reason):
        result = dict(contradiction,reason=reason,per_view=per_view,owl_net_log_ratio=net,
                      refuted=reason in ("multiview_dominance","independent_memory_views"))
        if relief_state!="unavailable":
            result["relief_verdict"] = relief_state
        if independent is not None:
            result["independent_memory_views"] = independent
        return result

    similarity = contradiction["similarity"]
    if not np.isfinite(similarity) or similarity>=1.-MEMORY_MARGIN:
        return verdict("near_duplicate_memory")
    batch = getattr(getattr(confirm,"__self__",None),"scores_for_queries",None)
    if not np.any(np.isfinite(depth)&(depth>0.)):
        return verdict("no_depth")
    if model is None or batch is None:
        return verdict("model_scores_unavailable")
    if candidate.foreground is None or not candidate.context:
        return verdict("missing_views")
    views = (candidate.crop,candidate.foreground,*candidate.context)
    middle = ("mid",) if len(candidate.context)==2 else tuple(
        f"context_{i+1}" for i in range(len(candidate.context)-1))
    names = ("tight","masked",*middle,"wide")
    if any(view is None or not view.size or not np.isfinite(view).all() for view in views):
        return verdict("missing_views")
    if len({(view.shape,view.tobytes()) for view in views})!=len(views):
        return verdict("duplicate_views")
    rgb_count = len(views)
    if candidate.grasp_cloud is not None and len(candidate.grasp_cloud[0]):
        relief,pixels,fraction = semantic_relief.shade(candidate,depth,camera)
        if pixels>=MIN_PIXELS and fraction>=semantic_relief.MIN_VALID_FRACTION:
            views += (relief,)
            names += ("relief",)
            relief_state = "missing"
    if direct and (rgb_count!=4 or len(views)!=rgb_count+1):
        return verdict("missing_direct_views")
    phrases = (query,contradiction["label"])
    with model.torch.inference_mode():
        images = model.images(tuple(((view.shape[1],view.shape[0]),view.tobytes()) for view in views))
        logits = images @ model.text(phrases).T * model.model.logit_scale.exp() + model.model.logit_bias
        templates = len(semantic_competition.semantic_model.TEMPLATES)
        if logits.shape!=(len(views),len(phrases)*templates):
            return verdict("missing_siglip_scores")
        scores = np.asarray(logits.reshape(len(views),len(phrases),templates).mean(dim=-1).float().cpu())
    leads = scores[:,0].astype(float)-scores[:,1]
    gap = np.log(MIN_RATIO)
    if len(leads)>rgb_count and np.isfinite(leads[-1]):
        relief_state = ("strong" if leads[-1]>=gap else "weak_positive" if leads[-1]>0.
                        else "nonpositive")
    for name,lead in zip(names,leads):
        per_view.append(dict(view=name,siglip_lead=float(lead) if np.isfinite(lead) else None,
                             owl_target=None,owl_rival=None,owl_verdict=None))
    if not np.isfinite(leads).all():
        return verdict("missing_siglip_scores")
    if direct and np.any(leads[:rgb_count]<=0.):
        return verdict("contradictory_siglip_view")
    weak_rgb = not np.all(leads[:rgb_count]>=gap)
    if not direct and weak_rgb and (rival_reference is None or rgb_count!=4
                                   or len(views)!=5 or np.any(leads<=0.)
                                   or any(np.array_equal(views[-1],view) for view in views[:-1])):
        return verdict("insufficient_siglip_lead")
    if relief_state=="nonpositive":
        return verdict("nonpositive_relief")
    strong = semantic_owl.STRONG_SCORE
    margin = semantic_owl.STRONG_MARGIN
    log_ratios,support,contrary = [],[],[]
    rgb_wins = 0
    for index,(view,row) in enumerate(zip(views,per_view)):
        pair = np.asarray(batch(view,phrases),dtype=float)
        if pair.shape!=(2,):
            continue
        request,rival = (float(s) if np.isfinite(s) and 0.<s<=1. else None for s in pair)
        row.update(owl_target=request,owl_rival=rival)
        if request is None or rival is None:
            continue
        ratio = float(np.log(request)-np.log(rival))
        log_ratios.append(ratio)
        if index<rgb_count and request>=rival+margin:
            rgb_wins += 1
        if request>=strong and request>=rival+margin:
            if index<rgb_count:
                support.append(ratio)
            row["owl_verdict"] = "support"
        elif rival>=strong and rival>=request+margin:
            contrary.append(-ratio)
            row["owl_verdict"] = "contrary"
        else:
            row["owl_verdict"] = "neutral"
    if len(log_ratios)!=len(views):
        return verdict("missing_owl_scores")
    net = float(np.sum(log_ratios[:rgb_count]))
    if direct:
        if contrary and (not support or max(contrary)>=max(support) or net<=-gap):
            return verdict("decisive_owl_rival")
        return verdict("multiview_dominance")
    if weak_rgb:
        if (rgb_wins!=rgb_count or len(support)<2 or contrary or net<=0.
                or per_view[-1]["owl_verdict"]!="support"):
            return verdict("insufficient_siglip_lead")
        independent = _independent_memory_views(images[[rgb_count-1,rgb_count]].float().cpu(),
                                                rival_reference,similarity)
        if independent is not None and independent["corroborated"]:
            return verdict("independent_memory_views")
        return verdict("insufficient_siglip_lead")
    if relief_state=="weak_positive" and (rgb_count!=4 or rgb_wins<2):
        return verdict("insufficient_siglip_lead")
    if not support:
        return verdict("no_strong_owl_support")
    if contrary and max(contrary)>=max(support):
        return verdict("decisive_owl_rival")
    if net<=0.:
        return verdict("owl_net_not_positive")
    if relief_state=="weak_positive":
        relief_state = "corroborated_weak_positive"
    return verdict("multiview_dominance")


def _question(candidates, rgb, camera, closest):
    """What to show a person who is asked to point at the object: the picture, every object in it, and the best guess."""
    from .vision_verifier import _png
    found = semantic_ranking.outlines(candidates,camera)
    places = [c.estimate.pos_base for c in semantic_ranking._visible(candidates)]
    guess = int(np.argmin([np.linalg.norm(np.subtract(place,closest)) for place in places]))
    return dict(picture="data:image/png;base64,"+b64encode(_png(rgb)).decode("ascii"),width=camera["width"],
                height=camera["height"],objects=found,guess=guess)


class SemanticTracker:
    labels = (LABEL,)

    def __init__(self, camera, query, score, cache, confirm, embed, reference, supports_clause=None,
                 primary_evidence=None, skill_references=None, verified_reference=False, examples=None, point=None, album=None):
        self.camera,self.query,self.score,self.cache = camera,query,score,cache
        self.confirm = confirm
        self.embed,self.reference = embed,reference
        self.supports_clause = supports_clause
        self.primary_evidence = primary_evidence
        model = getattr(score,"__self__",None)
        self.competition = model if isinstance(model,semantic_competition.semantic_model.Siglip) else None
        self.skill_references = skill_references
        self.verified_reference = verified_reference
        self.examples,self.point = examples,point      # pictures of the object a person has shown; where they point now
        self.first_look = None
        self.album = album              # pictures of the model of a room's object (room_pictures)
        self.selected_views = ()
        self.grasp_cloud = None
        self.projected_surface = None
        self.projected_fringe = {}
        self.surface_locked = False
        self.estimates = {LABEL:Estimate(LABEL)}
        self.missing = {LABEL:0}
        self.first_seen = {}
        self.selection = None
        self.error = None

    @property
    def _calibrated(self):
        return self.competition is not None and SELECTOR=="calibrated"

    def _discover(self,rgb,depth,camera):
        discover = calibrated_candidates if self._calibrated else discover_candidates
        return discover(rgb,depth,camera)

    def recognize(self,rgb,depth,time,camera):
        if self.selection is not None or self.error is not None:
            return
        self._choose(self._discover(rgb,depth,camera),rgb,depth,camera)

    @property
    def looking_again(self):
        """True after a refusal that a closer picture could still change."""
        return self.first_look is not None

    def look_closer(self, rgb, depth, camera):
        """Decide again, with a finer picture from the same place added to the first one."""
        first,self.first_look,self.error = self.first_look,None,None
        self._choose(*first,closer=(rgb,depth,camera))

    def _choose(self, candidates, rgb, depth, camera, closer=None):
        try:
            calibrated = self._calibrated
            if calibrated:
                selected,selection = self._select_calibrated(candidates,rgb,depth,camera,closer)
                estimate = selected.estimate
            else:
                candidates = tuple(c for c in candidates if not c.large)
                estimate,selection = select_visible(candidates,self.query,self.score,self.cache,
                                                           confirm=self.confirm,embed=self.embed,reference=self.reference,
                                                           supports_clause=self.supports_clause,
                                                           primary_evidence=self.primary_evidence,
                                                           competition=self.competition,depth_context=(depth,camera),
                                                           verified_reference=self.verified_reference)
                selected = next(c for c in candidates if c.estimate is estimate)
            if any(c is not selected and np.linalg.norm(
                    np.subtract(c.estimate.pos_base[:2],estimate.pos_base[:2]))<.035 for c in candidates):
                raise SelectionError("Camera depth proposals are too close to isolate the requested object.",
                                     status="ambiguous",query=self.query,candidates=len(candidates))
            if self.supports_clause is not None:
                bare = descriptive_base(self.query)
                if bare is None and calibrated:
                    plain = self.query.split(" with ",1)[0].split(" for ",1)[0]
                    bare = None if plain==self.query else plain
                if bare is not None and not self.supports_clause((selected.crop,*selected.context),self.query,bare):
                    raise SelectionError("The current camera views do not support the requested description.",
                                         **dict(selection,status="unsupported_description"))
            trusted = {}
            direct = selection.get("memory") if self.reference is not None and not calibrated else None
            direct_check = None
            if self.verified_reference and selection.get("branch") in (
                    "memory-wide","memory-no-strong-owl-disagreement",
                    "memory-evidence-consensus"):
                def direct_check(label,cosine):
                    check = _refutes_skill(selected,depth,camera,self.query,dict(label=label,similarity=cosine),
                                           self.competition,self.confirm,direct=True)
                    selection["direct_memory_corroboration"] = check
                    if check["refuted"]:
                        trusted.clear()
                    return check["refuted"]
            contradiction = _contradictory_skill(selected.crop,self.query,self.skill_references,
                                                  self.embed,self.competition,trusted=trusted,direct=direct,
                                                  corroborate_direct=direct_check)
            if contradiction is not None:
                memory = _refutes_skill(selected,depth,camera,self.query,contradiction,
                                        self.competition,self.confirm,
                                        rival_reference=(self.skill_references or {}).get(contradiction["label"]))
                selection["cross_skill_memory"] = memory
                if not memory["refuted"]:
                    raise SelectionError("The camera could not rule out resemblance to a different saved skill.",
                                         **dict(selection,status="ambiguous"))
                trusted.clear()
                selection["cross_skill_refuted"] = contradiction
            if self.competition is not None and not calibrated:
                if trusted:
                    relief = dict(ran=False,reason="verified_memory",valid_fraction=None)
                else:
                    rivals = selection.get("competition",{}).get("relief_rivals",())
                    cloud_key = None if selected.grasp_cloud is None else sha256(
                        selected.grasp_cloud[0].tobytes()).digest()
                    key = ("relief",self.query,tuple(rivals),selected.crop.shape,cloud_key)
                    if key not in self.cache:
                        relief = semantic_relief.corroborate(selected,depth,camera,self.query,rivals,
                                                              self.competition,self.confirm,MIN_PIXELS)
                        if len(self.cache)>=16:
                            self.cache.pop(next(iter(self.cache)))
                        self.cache[key] = relief
                    relief = self.cache[key]
                selection["relief_rival"] = relief
                if relief["reason"]=="contradiction":
                    raise SelectionError("A competing object class is strongly supported by depth relief.",
                                         **dict(selection,status="ambiguous"))
            self.selection = selection
            self.selected_views = (selected.crop,*selected.context)
            self.grasp_cloud = selected.grasp_cloud
            scale = camera.get("pixel_scale",1.)
            if scale>1 and self.grasp_cloud is not None and _supports_shallow_lock(selection):
                self.projected_surface = _project_surface(
                    self.grasp_cloud,self.camera,scale,fringe=self.projected_fringe)
            self.selection["resolution"] = [camera["width"],camera["height"]]
            digest = sha256(rgb)
            digest.update(depth.astype("<f4",copy=False))
            self.selection["initial_rgbd_sha256"] = digest.hexdigest()
            self.estimates[LABEL] = estimate
        except SelectionError as exc:
            self.error = exc
            if exc.evidence.pop("look_again",False):
                self.first_look = candidates,rgb,depth,camera

    def _select_calibrated(self, candidates, rgb, depth, camera, closer=None):
        if self.point is not None:
            return self._select_pointed(candidates,rgb,depth,camera)
        selected,evidence = semantic_ranking.select(candidates,self.query,rgb,depth,camera,self.competition,closer=closer,
                                                    reference=self.reference,examples=self.examples,album=self.album)
        if evidence["status"]=="unsure":
            evidence["question"] = _question(candidates,rgb,camera,evidence["closest"])
        if selected is None:
            raise SelectionError(semantic_ranking.explain(self.query,evidence["status"],evidence),**evidence)
        if selected.large:
            raise SelectionError(f'The "{self.query}" is too large or too near for the robot to pick up.',
                                 **dict(evidence,status="too_large"))
        memory = evidence.get("memory")
        if memory and memory["similarity"]-memory["margin"]>=MEMORY_SIMILARITY and memory["margin"]<=-MEMORY_MARGIN:
            raise SelectionError("The saved skill's picture matches a different object in view.",
                                 **dict(evidence,status="ambiguous"))
        return selected,evidence

    def _select_pointed(self, candidates, rgb, depth, camera):
        """A person's answer to the question. It names the object, so the name is not judged again."""
        evidence = dict(query=self.query,method="pointed",candidates=len(candidates),point=[float(v) for v in self.point])
        selected = semantic_ranking.pointed(candidates,self.point,camera)
        if selected is None:
            raise SelectionError("There is no separate object at that point.",**dict(evidence,status="absent"))
        if selected.large:
            raise SelectionError("That object is too large or too near for the robot to pick up.",
                                 **dict(evidence,status="too_large"))
        example = semantic_ranking.example(selected,rgb,depth,camera,self.competition)
        return selected,dict(evidence,status="selected",example=example)

    def update(self, rgb, depth, time):
        prior = self.estimates[LABEL]
        surface_association = (self.projected_surface is not None and prior.pos_base is not None
                               and self.missing[LABEL]<=MAX_COAST and self.error is None
                               and (self.surface_locked or LABEL not in self.first_seen)
                               and _supports_shallow_lock(self.selection))
        if (self.missing[LABEL]>MAX_COAST or self.error is not None or not np.any(depth)):
            candidates = ()
        else:
            camera = dict(self.camera,thin_surface_association=True) if surface_association else self.camera
            candidates = self._discover(rgb,depth,camera)
        estimate = None
        if prior.pos_base is not None and not self.surface_locked:
            nearby = sorted((np.linalg.norm(np.subtract(c.estimate.pos_base,prior.pos_base)),i)
                            for i,c in enumerate(candidates) if not c.thin_surface)
            local = [candidates[i] for distance,i in nearby if distance<LOCK_RADIUS]
            separated = bool(nearby) and (len(nearby)<2 or nearby[1][0]-nearby[0][0]>.022)
            if any(c.shallow for c in local):
                if len(local)==1 and separated and _supports_shallow_lock(self.selection):
                    estimate = local[0].estimate
            elif local and separated:
                estimate = candidates[nearby[0][1]].estimate
            elif LABEL not in self.first_seen and nearby and nearby[0][0]<LOCK_RADIUS:
                fragments = [candidates[i] for distance,i in nearby if distance-nearby[0][0]<=.022]
                if len(fragments)==2 and nearby[1][0]<LOCK_RADIUS:
                    eye = np.asarray(self.camera["T_mount_camera"])[[3,7,11]]
                    estimate = match_depth_fragments(fragments,self.grasp_cloud,eye)
        if estimate is None and surface_association:
            estimate = _match_projected_surface(self.projected_surface,depth,self.camera,prior,candidates,
                                                fringe=self.projected_fringe)
            self.surface_locked |= estimate is not None
        misses = 0 if estimate is not None else self.missing[LABEL]+1
        if estimate is not None:
            self.first_seen.setdefault(LABEL,float(time))
        else:
            if prior.pos_base is not None and misses<=MAX_COAST:
                state = "coasting" if LABEL in self.first_seen else "unseen"
                estimate = replace(prior,visible_px=0,confidence=prior.confidence*.7,state=state)
            else:
                estimate = Estimate(LABEL,state="lost" if self.selection else "unseen")
        self.missing[LABEL] = misses
        self.estimates[LABEL] = estimate
        return (estimate,)
