"""Pixel-only detections and floor-plane localisation for the simulated eye camera."""
from copy import copy
from dataclasses import dataclass, replace
import io
import math
from time import monotonic
import numpy as np

from .kitchen import ROOT, layout
from .learning import Program, train
from .physics import World
from .preflight import preflight
from .trial import Trial
from .vision_floor import FloorWatch, scanned_aisle_floor, scanned_floor_color, surface_rows
from .vision_rear import RearWatch
from .vision_match import (Appearance, CropMatcher, Example, TaskRecognition, EXAMPLE_LABELS, AMBIGUOUS_EXAMPLE,
                           EXAMPLE_SHAPE_MIN, EXAMPLE_STRONG_SHAPE, OTHER_LABEL, appearance_matches, strong_match)
from .kitchen import Kitchen
from .plan import WAITS

SIZE = 512
DEPTH_SIZE = 192
ASSETS = ROOT / ".morpheus/assets"
MAX_AGE = 1.0
SIDE_OFFSETS = (-.15, .15)
FLOOR_VIEW_FOV = 100.
# Keep the first lateral look for ordinary recovery. The lower pair can
# see past a sensor hole that spans the same rows at every lateral position.
LOOKALIKE_PROBE_OFFSETS = ((.08,0.),(0.,-.16),(.08,-.16),(-.08,0.),(-.16,0.),(-.24,0.),(-.32,0.),
                           (.16,0.),(.24,0.),(.32,0.))


def deadline_expired(deadline):
    return deadline is not None and monotonic()>=deadline


def camera(room, data, *, rear=False):
    # Gravity-stabilized virtual mount. The splat and physics share horizontal axes.
    yaw = math.atan2(data.xmat[1, 3], data.xmat[1, 0])
    forward = np.array([-math.sin(yaw), math.cos(yaw), 0.])
    right = np.array([math.cos(yaw), math.sin(yaw), 0.])
    offset, height, pitch = (.11, .43, 43) if room.robot == "g1" else (.27, .09, 15)
    if rear:
        offset,pitch = .33,50
        height = .43 if room.robot=="g1" else .30
    x, y = room.xy(data.qpos) + offset * forward[:2]
    a, b, c = layout()["plane"]
    eye = [x, y, a*x + b*y + c + float(data.qpos[2]) + height]
    theta = math.radians(pitch)
    direction = -1 if rear else 1
    look = direction*forward * math.cos(theta) - [0, 0, math.sin(theta)]
    pose = dict(eye=eye, look=look.tolist(), right=(direction*right).tolist(), fov=92 if rear else 70)
    if rear:
        pose["rear"] = True
    return pose


def floor_view(pose, robot):
    """Keep the near floor and forward target in the same calibrated view."""
    pitch = math.radians(67 if robot=="g1" else 47)
    forward = np.cross([0.,0.,1.],pose["right"])
    direction = forward*math.cos(pitch) - [0.,0.,math.sin(pitch)]
    return dict(pose,look=direction.tolist(),fov=FLOOR_VIEW_FOV,floorView=True)


def decode_depth(payload):
    """Axial depth in mm. Zero denotes no return."""
    if len(payload) != 2 * DEPTH_SIZE**2:
        raise ValueError("Unexpected depth image dimensions.")
    return np.frombuffer(payload, dtype="<u2").reshape(DEPTH_SIZE, DEPTH_SIZE)


@dataclass
class Foreground:
    rows: np.ndarray
    cols: np.ndarray
    xy: np.ndarray

    def components(self):
        """Join nearby surfaces on the floor, even if their image boxes overlap."""
        if len(self.xy)<12:
            return []
        # Sparse 3 cm cells. At 3 m adjacent rays can be several cm apart.
        cells, inverse = np.unique(np.floor(self.xy/.03).astype(int), axis=0, return_inverse=True)
        remaining = {tuple(key): i for i,key in enumerate(cells.tolist())}
        group = np.empty(len(cells), dtype=int)
        count = 0
        while remaining:
            stack = [remaining.popitem()]
            while stack:
                (x,y),index = stack.pop()
                group[index] = count
                for a in range(x-2,x+3):
                    for b in range(y-2,y+3):
                        other = remaining.pop((a,b),None)
                        if other is not None:
                            stack.append(((a,b),other))
            count += 1
        indices = group[inverse.ravel()]
        parts = []
        for i in np.flatnonzero(np.bincount(indices)>=12):
            use = indices==i
            part=Foreground(self.rows[use],self.cols[use],self.xy[use])
            parts.extend(part.silhouettes())
        return sorted(parts,key=lambda part: -len(part.xy))

    def silhouettes(self):
        """Split nearby floor cells when air separates the image silhouettes."""
        # Link consecutive runs of pixels on adjacent rows, including corners.
        # A floor grid alone can merge separate objects a few cm apart.
        order=np.lexsort((self.cols,self.rows))
        rows,cols=self.rows[order],self.cols[order]
        starts=np.r_[0,np.flatnonzero((np.diff(rows)!=0)|(np.diff(cols)>1))+1]
        ends=np.r_[starts[1:],len(order)]
        parent=list(range(len(starts)))
        def root(k):
            while parent[k]!=k:
                parent[k]=parent[parent[k]]
                k=parent[k]
            return k
        previous={}
        for k,(i,j) in enumerate(zip(starts,ends)):
            y=int(rows[i])
            left,right=int(cols[i]),int(cols[j-1])
            for a,b,index in previous.get(y-1,()):
                if a<=right+1 and b>=left-1:
                    parent[root(k)]=root(index)
            previous.setdefault(y,[]).append((left,right,k))
        if len({root(k) for k in range(len(starts))})==1:
            return [self]
        groups=np.repeat([root(k) for k in range(len(starts))],ends-starts)
        parts=[]
        for k in np.flatnonzero(np.bincount(groups)>=12):
            indices=order[groups==k]
            parts.append(Foreground(self.rows[indices],self.cols[indices],self.xy[indices]))
        # A small disconnected detail inside the same projected object
        # (for example the lantern inside a lamp frame) is not a second item.
        if any(p.rows.min()==rows.min() and p.rows.max()==rows.max() and
               p.cols.min()==cols.min() and p.cols.max()==cols.max() for p in parts):
            return [self]
        return parts or [self]

    def bounds(self):
        if len(self.xy)<12:
            return None
        x0,y0 = int(self.cols.min()),int(self.rows.min())
        x1,y1 = int(self.cols.max())+1,int(self.rows.max())+1
        if min(x0,y0,DEPTH_SIZE-x1,DEPTH_SIZE-y1)<2:
            return None
        if min(x1-x0,y1-y0)<3 or len(self.xy)<.08*(x1-x0)*(y1-y0):
            return None
        # Separated regions cannot be treated as one target.
        if any(np.any(np.diff(np.unique(axis))>3) for axis in (self.cols,self.rows)):
            return None
        return [n/DEPTH_SIZE for n in (x0,y0,x1-x0,y1-y0)]

    def crop(self):
        """Keep every supported surface in view, including possible distractors."""
        if len(self.xy)<12:
            return None
        px = SIZE/DEPTH_SIZE
        spread = max(np.ptp(self.rows), np.ptp(self.cols))+1
        side = min(SIZE, max(160, math.ceil(3*px*spread)))
        def start(values):
            centre=(int(values.min())+int(values.max())+1)*px/2
            return int(np.clip(round(centre-side/2),0,SIZE-side))
        return start(self.cols), start(self.rows), side


def camera_rays(pose,i,j):
    n = DEPTH_SIZE
    u = 2*(j+.5)/n - 1
    v = 1 - 2*(i+.5)/n
    lateral, look, eye = (np.array(pose[k]) for k in ("right", "look", "eye"))
    pixels = u[:,None]*lateral + v[:,None]*np.cross(lateral, look)
    rays = look + math.tan(math.radians(pose["fov"]/2))*pixels
    return eye,rays


def foreground(pose, plane, depth):
    """Backproject the depth image once using the same pose as the RGB sensor."""
    i,j = np.nonzero((depth>=100) & (depth<=5000))
    eye,rays = camera_rays(pose,i,j)
    points = eye + rays * (depth[i,j,None]*.001)
    h = points[:,2] - points[:,:2] @ plane[:2] - plane[2]
    # Keep the far cabinets out of the low camera's object boxes.
    keep = ((abs(points[:,0]-2.02)<.51) & (points[:,1]>.02) &
            (points[:,1]<2.25) & (h>.045) & (h<.45))
    return Foreground(i[keep],j[keep],points[keep,:2])


def broad_or_joined(part):
    """Heuristics for the 36 cm floor-prop demo. No category or asset lookup."""
    if np.ptp(part.xy[:,0]) > .37:
        return True
    # A dense silhouette with two substantial lobes separated by a narrow
    # neck may be two touching items. Ignore sparse structures such as frames.
    counts=np.bincount(part.cols-part.cols.min())
    if len(counts)<8 or len(part.xy)<.45*len(counts)*(np.ptp(part.rows)+1):
        return False
    height=np.convolve(counts,[.25,.5,.25],"same")
    left=np.maximum.accumulate(height)
    right=np.maximum.accumulate(height[::-1])[::-1]
    return bool(np.any(height[3:-3] < .75*np.minimum(left[1:-5],right[5:-1])))


@dataclass
class SideView:
    offset: float
    depth: np.ndarray
    parts: list[Foreground]
    color: np.ndarray | None = None


def inspect_views(pose,plane,depth,sides,*,acquiring):
    """Return an identity veto and independent geometry for the proposed route."""
    if (len(sides)!=len(SIDE_OFFSETS) or any(d.shape!=depth.shape or
            not np.any((d>=100)&(d<=5000)) for d in sides) or
            np.array_equal(sides[0],sides[1]) or any(np.array_equal(depth,d) for d in sides)):
        return "unverified",()
    views=[]
    for delta,image in zip(SIDE_OFFSETS,sides):
        shifted=dict(pose,eye=np.asarray(pose["eye"])+delta*np.asarray(pose["right"]))
        views.append(SideView(delta,image,foreground(shifted,plane,image).components()))
    center=foreground(pose,plane,depth).components()
    if len(center)==1:
        location=np.median(center[0].xy,axis=0)
        # A passing object can hide the target in one side eye. If neither
        # agrees, even apparently empty lanes may be misregistered.
        matches=[any(np.linalg.norm(np.median(p.xy,axis=0)-location)<=.12 for p in view.parts)
                 for view in views]
        # Misregistered maps can move unrelated surfaces into the aisle.
        # Do not tell the user to separate objects when neither view aligns.
        if not any(matches):
            return "unverified",()
        if acquiring and (broad_or_joined(center[0]) or any(len(view.parts)>1 for view in views)):
            return "occluded",()
        if acquiring and not all(matches):
            return "unverified",()
    return None,tuple(views)


def inspect_depth(pose,plane,depth,sides):
    return inspect_views(pose,plane,depth,sides,acquiring=True)[0]


def in_corridor(points,start,stop):
    x,y=points.T
    return bool(np.any((abs(x-2.02)<.26) & (y>=min(start,stop)-.33) &
                       (y<=max(start,stop)+.40)))


def locate_box(box, cloud):
    x, y, width, height = box
    n = DEPTH_SIZE
    left, top = max(0, int(x*n)), max(0, int(y*n))
    right, bottom = min(n, math.ceil((x+width)*n)), min(n, math.ceil((y+height)*n))
    i,j = cloud.rows, cloud.cols
    fg = cloud.xy[(i>=top)&(i<bottom)&(j>=left)&(j<right)]
    if len(fg) < max(12, .08*(right-left)*(bottom-top)):
        return None
    # Reject mixed foreground/background or disconnected patches. The far
    # visible surface is usually closer to the centre than the nearest edge.
    low, high = np.quantile(fg, [.05,.95], axis=0)
    if np.any(high-low>.40):
        return None
    return np.array([np.median(fg[:,0]), np.quantile(fg[:,1],.80)])


@dataclass
class Observation:
    xy: np.ndarray
    box: list
    score: float
    feature: np.ndarray
    label: str
    votes: int = 0
    margin: float | None = None
    surface: np.ndarray | None = None
    pixels: tuple | None = None
    appearance: Appearance | None = None
    similarity: tuple | None = None
    footprint: tuple[float,float] | None = None

    def in_path(self, start, stop):
        points = self.surface if self.surface is not None else self.xy[None,:]
        return in_corridor(points,start,stop)

    @property
    def eligible(self):
        if self.appearance is not None:
            return self.similarity is not None
        return strong_match(self.score,self.margin,self.votes) if self.margin is not None else self.score>=.068


def overlaps(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x+w,u+r)-max(x,u)) * max(0, min(y+h,v+s)-max(y,v))
    return area / min(w*h,r*s) > .38


def registered_side_parts(detections, views):
    """Return two separately measured parts for each uniquely registered object."""
    if (not 1 <= len(detections) <= 3 or
            tuple(view.offset for view in views) != SIDE_OFFSETS):
        return None
    paired = []
    for view in views:
        if len(view.parts) != len(detections) or any(map(broad_or_joined,view.parts)):
            return None
        centers = np.asarray([np.median(part.xy,axis=0) for part in view.parts])
        distances = np.linalg.norm(centers[:,None,:]-[o.xy for o in detections],axis=2)
        matches = distances <= .12
        if not (np.all(matches.sum(axis=0)==1) and np.all(matches.sum(axis=1)==1)):
            return None
        paired.append(tuple(view.parts[i] for i in matches.argmax(axis=0)))
    return tuple(zip(*paired,strict=True))


def footprint_area(surface):
    """Estimate the visible horizontal footprint in square metres."""
    if surface is None or len(surface)<32 or not np.isfinite(surface).all():
        return None
    centered = surface - surface.mean(axis=0)
    _, basis = np.linalg.eigh(centered.T @ centered)
    lower, upper = np.quantile(centered @ basis,[.05,.95],axis=0)
    area = float(np.prod(upper-lower))
    return area if area > 0 else None


def observed_footprint(obs, parts):
    """Keep the full spread of the three estimates, including the least favorable eye."""
    if len(parts)!=len(SIDE_OFFSETS) or any(part.bounds() is None for part in parts):
        return None
    areas = [footprint_area(surface) for surface in (obs.surface,*(part.xy for part in parts))]
    if any(area is None for area in areas):
        return None
    return min(areas),max(areas)


def has_complete_ranges(obs, parts, depths):
    """A hole touching a silhouette makes the corresponding context incomplete."""
    pixels = (obs.pixels,*((part.rows,part.cols) for part in parts))
    offsets = np.arange(-1,2)
    for sample,depth in zip(pixels,depths,strict=True):
        if sample is None or depth is None:
            return False
        rows,cols = sample
        if (not len(rows) or rows.min()<1 or cols.min()<1 or
                rows.max()>=depth.shape[0]-1 or cols.max()>=depth.shape[1]-1):
            return False
        neighborhood = depth[rows[:,None,None]+offsets[:,None],cols[:,None,None]+offsets]
        if np.any((neighborhood<100)|(neighborhood>5000)):
            return False
    return True


def supports_projection(points, pose, depth, owned):
    """Check whether a second eye can account for measured surface samples."""
    relative = points-np.asarray(pose["eye"])
    right,look = np.asarray(pose["right"]),np.asarray(pose["look"])
    expected = relative @ look
    front = expected>.1
    relative,expected = relative[front],expected[front]
    size = DEPTH_SIZE
    scale = size/(2*math.tan(math.radians(pose["fov"]/2))*expected)
    rows = np.floor(size/2-(relative @ np.cross(right,look))*scale).astype(int)
    cols = np.floor(size/2+(relative @ right)*scale).astype(int)
    within = (rows>=1)&(cols>=1)&(rows<size-1)&(cols<size-1)
    rows,cols,expected = rows[within],cols[within],expected[within]
    offsets = np.arange(-1,2)
    patch = (rows[:,None,None]+offsets[:,None], cols[:,None,None]+offsets)
    expected_mm = expected*1000.
    center = depth[rows,cols]
    agrees = (center>=100) & (center<=5000) & (np.abs(center-expected_mm)<=35.)
    nearby = depth[patch]
    # Only a same-object return at or in front of the projected point can
    # explain self-occlusion. A farther surface cannot hide a nearer point.
    occludes = (owned[patch] & (nearby>=100) & (nearby<=5000)
                & (nearby<=expected_mm[:,None,None]+35.)).any(axis=(1,2))
    misses = len(points)-len(rows)+np.count_nonzero(~(agrees | occludes))
    return misses<=max(2,.02*len(points))


def registered_silhouette_points(obs, parts, depths, pose):
    if not has_complete_ranges(obs,parts,depths):
        return ()
    pixels = (obs.pixels,*((part.rows,part.cols) for part in parts))
    eye,right = np.asarray(pose["eye"]),np.asarray(pose["right"])
    views = []
    for offset,(rows,cols),depth in zip((0.,*SIDE_OFFSETS),pixels,depths,strict=True):
        shifted = dict(pose,eye=eye+offset*right)
        origin,rays = camera_rays(shifted,rows,cols)
        points = origin+rays*depth[rows,cols,None]*.001
        owned = np.zeros(depth.shape,bool)
        owned[rows,cols] = True
        views.append((points,shifted,depth,owned))
    agrees = all(supports_projection(points,peer_pose,depth,owned)
                 for source,(points,_,_,_) in enumerate(views)
                 for receiver,(_,peer_pose,depth,owned) in enumerate(views)
                 if source!=receiver)
    return tuple(points for points,_,_,_ in views) if agrees else ()


def has_consistent_silhouettes(obs, parts, depths, pose):
    return bool(registered_silhouette_points(obs,parts,depths,pose))


def registered_target(obs, center_parts, views, depth, pose):
    """Verify the target silhouette independently of unrelated surfaces."""
    if tuple(view.offset for view in views)!=SIDE_OFFSETS or obs.pixels is None:
        return ()
    center = [part for part in center_parts
              if np.array_equal(part.rows,obs.pixels[0]) and np.array_equal(part.cols,obs.pixels[1])]
    if len(center)!=1 or broad_or_joined(center[0]):
        return ()
    matched = []
    for view in views:
        nearby = [part for part in view.parts if np.linalg.norm(np.median(part.xy,axis=0)-obs.xy)<=.12]
        if len(nearby)!=1 or broad_or_joined(nearby[0]):
            return ()
        matched.append(nearby[0])
    if not has_consistent_silhouettes(obs,matched,(depth,*(view.depth for view in views)),pose):
        return ()
    return (center[0],*matched)


def report_observation(obs):
    return dict(label=obs.label, box=obs.box, xy=obs.xy.tolist(),
                score=obs.score if obs.margin is None and obs.appearance is None else None, votes=obs.votes,
                similarity=obs.similarity, margin=obs.margin, logit=obs.score if obs.margin is not None else None)


class BlankFrame(ValueError):
    """A decoded camera frame with no usable variation in any channel."""


def decode_color(jpeg):
    from PIL import Image
    try:
        with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as image:
            if image.size != (SIZE, SIZE):
                raise ValueError("Unexpected camera dimensions.")
            color = image.convert("RGB")
    except OSError as exc:
        raise ValueError("Invalid camera image.") from exc
    if all(hi-lo<=2 for lo,hi in color.getextrema()):
        raise BlankFrame("Camera image is blank.")
    return color


class Detector:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, Owlv2ForObjectDetection
        path = ASSETS / "owlv2"
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.matcher = None
        if (ASSETS/"siglip2/model.safetensors").is_file():
            self.matcher = CropMatcher(ASSETS/"siglip2", self.device)
            return
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = Owlv2ForObjectDetection.from_pretrained(path, local_files_only=True).eval()
        if self.device == "mps":
            self.model.half()
        self.model.to(self.device)

    def prompts(self, query, competitors=()):
        if self.matcher:
            return self.matcher.prompts(query, competitors)
        # Decoys let a competing class veto a weak text match. No asset metadata.
        labels = list(dict.fromkeys([query, *competitors, "water bottle", "avocado", "lantern",
                                     "shoe", "ball", "cup", "cardboard box", "apple"]))
        text = self.tok(["a photo of a " + s for s in labels], return_tensors="pt",
                        padding="max_length", max_length=16)
        if text.input_ids.shape[1] != 16:
            raise ValueError("Use a shorter object name.")
        return labels, text.to(self.device)

    def infer(self, jpeg, depth, pose, prompts):
        return self.infer_color(decode_color(jpeg),depth,pose,prompts)

    def infer_color(self, color, depth, pose, prompts):
        import torch
        cloud = foreground(pose,layout()["plane"],depth)
        if self.matcher:
            parts = cloud.components()
            found = []
            mixed = isinstance(prompts,TaskRecognition)
            visual = prompts if mixed or isinstance(prompts,Example) else None
            named = prompts.named if mixed else prompts
            for index,part in enumerate(parts):
                box = part.bounds()
                xy = locate_box(box,part) if box else None
                match = None
                # Limit encoder work per frame. Retain all supported surfaces
                # for the motion gate, including clipped and unclassified ones.
                if xy is not None and index<4:
                    image = color
                    if len(parts)>1:
                        from PIL import Image, ImageFilter
                        mask = np.zeros((DEPTH_SIZE,DEPTH_SIZE),dtype=np.uint8)
                        mask[cloud.rows,cloud.cols] = 255
                        mask[part.rows,part.cols] = 0
                        other = Image.fromarray(mask).filter(ImageFilter.MaxFilter(3))
                        image = color.copy()
                        image.paste((132,132,132),(0,0,SIZE,SIZE),other.resize(color.size))
                    encoding = {"encoded":self.matcher.encode(image,box)} if mixed and named is not None else {}
                    if visual is not None:
                        sample=self.matcher.appearance(image,box,part.rows,part.cols,DEPTH_SIZE,**encoding)
                        if sample is not None:
                            label,scores=visual.identify(sample)
                            if label is not None:
                                found.append(Observation(xy,box,0.,sample.feature,label,surface=part.xy,
                                                         pixels=(part.rows,part.cols),appearance=sample,
                                                         similarity=scores))
                                continue
                    if visual is None or (mixed and named is not None):
                        match = self.matcher.classify(image,box,named,**encoding)
                if match is None:
                    found.append(Observation(np.median(part.xy,axis=0),box or [],0.,
                                             np.empty(0),"",surface=part.xy,pixels=(part.rows,part.cols)))
                else:
                    found.append(Observation(xy, box, match.logit, match.feature, match.label,
                                             match.votes, match.gap, part.xy,(part.rows,part.cols)))
            return found
        rgb = np.array(color,dtype=np.float32)/255.
        window = cloud.crop()
        if window is None:
            return []
        left,top,side = window
        rgb = rgb[top:top+side,left:left+side]
        labels, tokens = prompts
        x = (rgb - [.48145466, .4578275, .40821073]) / [.26862954, .26130258, .27577711]
        pixels = torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device, self.model.dtype)
        pixels = torch.nn.functional.interpolate(pixels, size=(768, 768), mode="bilinear",
                                                 align_corners=False)
        with torch.inference_mode():
            out = self.model(pixel_values=pixels, **tokens, interpolate_pos_encoding=True)
            scores = out.logits[0].sigmoid().float().cpu().numpy()
            boxes = out.pred_boxes[0].float().cpu().numpy() * (side/SIZE)
            boxes[:,:2] += np.array([left,top])/SIZE
            features = out.class_embeds[0].float().cpu().numpy()
        found = []
        for i in np.argsort(-scores.max(axis=1)):
            k = int(scores[i].argmax())
            if scores[i, k] < .055:
                break
            x, y, w, h = map(float, boxes[i])
            bottom = y+h/2
            if not (.02 < w < .6 and .03 < h < .75 and .015 < x-w/2 < x+w/2 < .985
                    and .01 < y-h/2 < bottom < .985):
                continue
            box = [x-w/2, y-h/2, w, h]
            xy = locate_box(box, cloud)
            if xy is None or abs(xy[0]-2.02) > .32 or not .02 < xy[1] < 2.25:
                continue
            if any(overlaps(box, obs.box) for obs in found):
                continue
            f = features[i]
            found.append(Observation(xy, box, float(scores[i,k]),
                                     f / max(np.linalg.norm(f), 1e-8), labels[k]))
        return found


class Tracker:
    def __init__(self, query):
        self.query = query
        self.anchor = self.estimate = self.pending = None
        self.selection = None
        self.locked = False
        self.weak_frames = 0

        self.nearby = 0
        self.last_neighbors = ()
        self.last_position = None
        self.merged = False
        self.identity_uncertain = False
        self.position_exchange = False
        self.isolation_required = False
        self.lookalike_positions = ()
        self.lookalike_frame = ()
        self.lookalike_gap_sites = ()
        self.lookalike_only = False
        self.smallest_target_area = None
        self.bystanders = ()
        self.visible_bystanders = ()
        self.review = None
        self.review_context = ()
        self.approved = None
        self.approved_context = ()
        self.recovery_review = False
        self.review_requires_geometry = False
        self.last_box = None
        self.last_appearance = None
        self.interrupted = False
        self.lost_sight = False

    def veto(self):
        """A path veto is not a new image of an empty scene."""
        if self.approved is not None:
            self.identity_uncertain = True
        self.review = self.approved = None
        self.recovery_review = False
        self.lookalike_frame = ()
        return self.pause("unverified")

    def interrupt(self):
        # A missing image can hide a complete substitution, even when a
        # visually identical object returns to the exact previous position.
        if self.anchor is not None:
            self.interrupted = self.identity_uncertain = True
            self.lookalike_only = False
            if self.lookalike_positions and not self.lookalike_gap_sites:
                self.lookalike_gap_sites = (self.last_position,*self.lookalike_positions)
        self.visible_bystanders = ()
        self.lookalike_frame = ()
        self.approved = self.review = None
        self.recovery_review = False
        self.pause("lost")

    def pause(self, state):
        self.pending = None
        self.locked = False
        self.weak_frames = 0
        return state

    def confirm_identity(self):
        """Bind the user's approval to the candidate and its visible context."""
        if self.review is None:
            raise ValueError("No current match to confirm.")
        self.approved = self.review
        self.approved_context = self.review_context
        self.review = None
        self.recovery_review = False
        self.nearby = 0
        self.last_neighbors = ()
        self.merged = self.identity_uncertain = False
        self.pause("confirming")

    def offer_recovery(self, candidate):
        """Freeze an isolated appearance for review near its last verified location."""
        if self.at_lookalike_position(candidate):
            self.lookalike_only = True
            return False
        if (self.lookalike_gap_sites or not self.lost_sight or self.last_position is None or self.last_box is None
                or self.anchor is None or self.anchor @ candidate.feature < .70
                or np.linalg.norm(candidate.xy-self.last_position) > .12
                or any(a>1.4*b for a,b in zip(candidate.box[2:],self.last_box[2:]))):
            return False
        self.review = replace(candidate,label=self.query)
        self.review_context = ()
        self.recovery_review = True
        self.review_requires_geometry = True
        self.pause("review")
        return True

    def exchanged_positions(self, obs, detections):
        """Two nearby surfaces traded positions between usable observations."""
        if self.last_position is None or not self.last_neighbors:
            return False
        displacement = np.linalg.norm(obs.xy-self.last_position)
        if displacement < .155:
            return False
        for prior in self.last_neighbors:
            onto_neighbor = np.linalg.norm(obs.xy-prior)
            if onto_neighbor>.22 or onto_neighbor+.05>=displacement:
                continue
            for other in detections:
                if other is obs:
                    continue
                onto_target = np.linalg.norm(other.xy-self.last_position)
                if onto_target<=.22 and onto_target+.05<np.linalg.norm(other.xy-prior):
                    return True
        return False

    def remember_lookalikes(self, candidates):
        if self.query not in EXAMPLE_LABELS or self.last_position is None or len(candidates)<2:
            return
        anchored = [o for o in candidates if o.eligible and np.linalg.norm(o.xy-self.last_position)<=.12]
        if len(anchored)!=1:
            return
        # A later ambiguity can reveal a different twin while a known site
        # stays occupied. Only registered floor evidence can clear that site.
        for candidate in candidates:
            if (candidate.eligible and np.linalg.norm(candidate.xy-anchored[0].xy)>=.24
                    and not self.at_lookalike_position(candidate)):
                self.lookalike_positions += (candidate.xy.copy(),)

    def at_lookalike_position(self, obs):
        return any(np.linalg.norm(obs.xy-position)<=.12 for position in self.lookalike_positions)

    def follow_lookalikes(self, detections, *, corroborated):
        """Carry a veto only along a unique, freshly measured association."""
        previous, self.lookalike_frame = self.lookalike_frame, ()
        if not corroborated or not self.lookalike_positions or not detections:
            return
        positions = self.lookalike_positions
        frame = []
        for candidate in detections:
            if candidate.label!=self.query or not candidate.eligible:
                frame.append((candidate,False))
                continue
            neighbors = [(p,known) for p,known in previous if np.linalg.norm(p.xy-candidate.xy)<=.12]
            if len(neighbors)==1 and neighbors[0][1]:
                prior,_ = neighbors[0]
                nearby = sum(np.linalg.norm(prior.xy-other.xy)<=.12 for other in detections)
                if nearby==1 and prior.feature @ candidate.feature>=.80:
                    frame.append((candidate,True))
                    if all(np.linalg.norm(candidate.xy-point)>=.05 for point in positions):
                        positions += (candidate.xy.copy(),)
                    continue
            frame.append((candidate,self.at_lookalike_position(candidate)))
        self.lookalike_positions = positions
        self.lookalike_frame = tuple(frame)

    def distinct_example(self, other, obs, anchor):
        if other.label!=OTHER_LABEL or other.appearance is None or not other.appearance.usable:
            return False
        shape = other.similarity[0]
        pooled = other.feature @ anchor
        if obs is not None:
            if obs.appearance is None:
                return False
            shape = max(shape,obs.appearance.compare(other.appearance)[0])
            pooled = max(pooled,other.feature @ obs.feature)
        # Keep the hard veto for strongly matching shapes, even if colors
        # differ or the visible surface becomes smaller through occlusion.
        if shape>=EXAMPLE_STRONG_SHAPE:
            return False
        if shape<EXAMPLE_SHAPE_MIN and pooled<.80:
            return True
        floor = self.smallest_target_area
        if obs is not None:
            if obs.footprint is None:
                return False
            floor = obs.footprint[0] if floor is None else min(floor,obs.footprint[0])
        # A marginal match can support review only if every registered eye
        # sees substantially less horizontal spread than the tracked target.
        return (floor is not None and other.footprint is not None and
                other.footprint[1] <= min(.75*floor,floor-.003))

    def distinct_bystanders(self, obs, detections, corroborated):
        if not corroborated or (obs is not None and not obs.eligible):
            return ()
        if obs is None:
            anchor, position = self.anchor, self.last_position
        else:
            anchor, position = (self.anchor if self.anchor is not None else obs.feature), obs.xy
        if anchor is None or position is None:
            return ()
        others = tuple(o for o in detections if o is not obs)
        if any(not o.eligible or not o.label or o.label==self.query or
               o.feature.size!=anchor.size or np.linalg.norm(o.xy-position)<=.36 or
               (obs is not None and overlaps(o.box,obs.box))
               for o in others):
            return ()
        if (obs is not None and obs.appearance is not None) or any(o.appearance is not None for o in others):
            if (any(not self.distinct_example(o,obs,anchor) for o in others) or
                    not self.same_bystanders(others,others,check_position=False)):
                return ()
        elif (len({o.label for o in others}) != len(others) or
              any(o.feature @ anchor>=.80 or (obs is not None and o.feature @ obs.feature>=.80)
                  for o in others)):
            return ()
        return others

    @staticmethod
    def same_bystanders(previous, current, *, check_position=True):
        if len(previous)!=len(current):
            return False
        if not current:
            return True

        def matches(prior, obs):
            if (prior.label!=obs.label or prior.feature.size!=obs.feature.size or
                    (check_position and np.linalg.norm(obs.xy-prior.xy)>.12) or
                    prior.feature @ obs.feature<.80):
                return False
            if prior.appearance is None or obs.appearance is None:
                return prior.appearance is obs.appearance
            return appearance_matches(prior.appearance.compare(obs.appearance))

        # Generic "Other object" labels carry no identity. Require a unique
        # pairing in both directions using the existing appearance evidence.
        pairs = np.asarray([[matches(prior,o) for prior in previous] for o in current])
        return bool(np.all(pairs.sum(axis=0)==1) and np.all(pairs.sum(axis=1)==1))

    def record_match(self, obs, detections, context):
        self.last_position = obs.xy.copy()
        self.last_neighbors = tuple(other.xy.copy() for other in detections
                                    if other is not obs and np.linalg.norm(other.xy-obs.xy)<=.36)
        self.last_box = obs.box
        self.last_appearance = obs.appearance
        if obs.footprint is not None:
            area = obs.footprint[0]
            self.smallest_target_area = (area if self.smallest_target_area is None else
                                         min(self.smallest_target_area,area))
        self.bystanders = self.visible_bystanders = context

    def update(self, detections, *, corroborated=False, require_review_geometry=False):
        self.review = None
        self.recovery_review = False
        self.lookalike_only = False
        if self.query in EXAMPLE_LABELS and any(o.label==AMBIGUOUS_EXAMPLE for o in detections):
            if self.selection is not None:
                return self.pause("selection_changed")
            self.approved = None
            self.identity_uncertain = self.isolation_required = True
            return self.pause("ambiguous")
        candidates = [o for o in detections if o.label == self.query]
        obs = candidates[0] if len(candidates) == 1 else None
        if self.selection is not None:
            if len(candidates)>1:
                return self.pause("selection_changed")
            if obs is not None:
                if (np.linalg.norm(obs.xy-self.selection.xy)>.12
                        or any(a<.60*b or a>1.4*b for a,b in zip(obs.box[2:],self.selection.box[2:]))):
                    return self.pause("selection_changed")
                if not corroborated:
                    return self.pause("unverified")
        self.remember_lookalikes(candidates)
        if obs is not None and self.at_lookalike_position(obs):
            self.approved = None
            self.identity_uncertain = self.isolation_required = self.lookalike_only = True
            return self.pause("separate")
        if require_review_geometry and self.lookalike_gap_sites:
            return self.pause("separate")
        # Two 36 cm props can become a single depth component even before
        # their centers meet. Remember the approach across gaps in the stream.
        close = any(other is not item and np.linalg.norm(other.xy-item.xy) <= .36
                    for item in candidates for other in detections)
        # The camera can miss every intermediate frame in a fast swap.
        # A duplicate cannot be resolved by returning to the old coordinates.
        if obs is not None and self.approved is None and self.exchanged_positions(obs,detections):
            self.position_exchange = True
        if len(candidates)>1 or self.position_exchange:
            self.isolation_required = True
        if len(candidates)>1 or self.position_exchange and self.approved is None:
            self.identity_uncertain = True
        context = self.distinct_bystanders(obs,detections,corroborated)
        if self.approved is not None and (obs is None or not obs.eligible
                or (self.review_requires_geometry and not corroborated)
                or len(detections)!=1+len(context)
                or not self.same_bystanders(self.approved_context,context)
                or np.linalg.norm(obs.xy-self.approved.xy)>.12
                or not self.approved.feature @ obs.feature >= .80):
            self.approved = None
            self.identity_uncertain = True
            self.pending = None
        # A distant bystander may remain visible when two neighbors merge.
        # Require the full group to separate before trusting the match again.
        if len(detections)<self.nearby:
            self.merged = True
            self.isolation_required = True
        if close:
            self.nearby = max(self.nearby,len(detections))
        elif obs is not None and obs.eligible and len(detections)>=self.nearby:
            self.nearby = 0
            self.merged = False
        if self.anchor is not None and not candidates and not self.identity_uncertain:
            # A healthy camera can still miss a complete target substitution,
            # including a gap with a different object left in the image.
            self.lost_sight = self.identity_uncertain = True
        if self.lost_sight:
            # Advance bystanders only through an unbroken series of nearby,
            # corroborated observations anchored to the last tracked scene.
            self.visible_bystanders = (context if
                self.same_bystanders(self.visible_bystanders,context) and
                self.same_bystanders(self.bystanders,context,check_position=False) else ())
        if self.merged or self.identity_uncertain:
            # Use the last known stationary scene or the continuous bystander
            # track. Both still require the user to identify the target.
            known_context = (context and not self.isolation_required and
                             (self.same_bystanders(self.bystanders,context) or
                              self.same_bystanders(self.visible_bystanders,context)))
            if (obs is not None and (len(detections)==1 or known_context) and obs.eligible
                    and (self.anchor is None or self.anchor @ obs.feature >= .70)
                    and (self.last_box is None or all(a<=1.4*b for a,b in
                         zip(obs.box[2:],self.last_box[2:])))):
                if require_review_geometry and not corroborated:
                    return self.pause("unverified")
                self.review = obs
                self.review_context = context
                self.review_requires_geometry = require_review_geometry
                return self.pause("review")
            if self.lost_sight and (not candidates or (obs is not None and not obs.eligible)):
                return self.pause("lost")
            return self.pause("separate" if len(candidates)<2 else "ambiguous")
        if obs is not None and not obs.eligible:
            if (self.locked and self.weak_frames<3 and obs.margin is not None
                    and obs.votes>=2 and obs.margin>=.15 and obs.score>=-5.25
                    and self.anchor @ obs.feature >= .915
                    and np.linalg.norm(obs.xy-self.estimate)<.08):
                self.weak_frames+=1
                return "tracking"
            obs=None
        self.weak_frames=0
        if obs is None or (self.anchor is not None and self.anchor @ obs.feature < .70):
            if self.anchor is not None:
                self.lost_sight = self.identity_uncertain = True
            return self.pause("lost")
        if self.locked and np.linalg.norm(obs.xy - self.estimate) < .155:
            self.record_match(obs,detections,context)
            self.estimate = .7*self.estimate + .3*obs.xy
            return "tracking"
        self.locked = False
        if self.pending is None or np.linalg.norm(obs.xy-self.pending.xy) > .12 or (
                self.pending.feature @ obs.feature < .80):
            self.pending = obs
            return "confirming"
        self.estimate = (self.pending.xy+obs.xy)/2
        if self.anchor is None:
            self.anchor = obs.feature.copy()
        self.pending = None
        self.record_match(obs,detections,context)
        self.selection = None
        self.approved = None
        self.review_requires_geometry = False
        self.locked = True
        self.position_exchange = self.isolation_required = self.interrupted = self.lost_sight = False
        return "tracking"


def missing_path_depth(depth,pose,plane,start,stop):
    """Test invalid returns against the visible route at 5 cm above the floor."""
    rows,cols=np.nonzero((depth<100)|(depth>5000))
    if not len(rows):
        return False
    eye,rays=camera_rays(pose,rows,cols)
    slope=rays[:,2]-rays[:,:2]@plane[:2]
    down=slope < -1e-6
    distance=(plane[2]+.05+eye[:2]@plane[:2]-eye[2])/slope[down]
    xy=eye[:2]+distance[:,None]*rays[down,:2]
    return bool(np.any((distance>=.1)&(distance<=5)&(abs(xy[:,0]-2.02)<.26)&
                       (xy[:,1]>=max(.02,min(start,stop)-.33))&
                       (xy[:,1]<=min(2.25,max(start,stop)+.40))))


def zoom_pixels(pixels,size,zoom):
    """The clearance challenge changes focal length at a fixed optical center."""
    if zoom==1.:
        return pixels
    shifted=tuple(np.floor((axis+.5-size/2)*zoom+size/2).astype(int) for axis in pixels)
    if any(np.any((axis<0)|(axis>=size)) for axis in shifted):
        return None
    return shifted


class Clearance:
    """A paused simulation keeps the eye pose fixed, so rays remain registered."""
    def __init__(self):
        self.ranges=np.zeros((DEPTH_SIZE,DEPTH_SIZE),dtype=np.uint16)
        self.rows=np.full(self.ranges.shape,-1,dtype=np.int16)
        self.layers={}

    def reset(self):
        self.ranges.fill(0)
        self.rows.fill(-1)
        self.layers.clear()

    def register(self,idx,depth,y):
        # A farther return on the same ray must never erase a nearer veto.
        first=surface_rows(y)
        old=self.rows[idx]
        closer=(old<0)|(first<old)
        self.rows[idx]=np.where(closer,first,old)
        self.ranges[idx]=np.maximum(self.ranges[idx],depth[idx])
        # A ray can hit several successive locations of a moving prop. Keep
        # the strongest required depth at each row, bounded by the floor grid.
        for row in np.unique(first):
            if row not in self.layers:
                self.layers[row]=np.zeros_like(self.ranges)
            layer=self.layers[row]
            select=first==row
            pixels=idx[0][select],idx[1][select]
            layer[pixels]=np.maximum(layer[pixels],depth[pixels])
        return closer

    def remember(self,depth,obstacles):
        for obs in obstacles:
            if obs.pixels is None:
                continue
            i,j=obs.pixels
            # Store only surfaces within the walking corridor, so moving an
            # obstacle to the side can still leave the periphery occluded.
            near=abs(obs.surface[:,0]-2.02)<.26
            idx=i[near],j[near]
            self.register(idx,depth,obs.surface[near,1])

    def clear(self,depth,zoom=1.,defer_from=None):
        expected=self.ranges
        if defer_from is not None:
            # Unregistered returns have no evidence of being beyond the stop.
            expected=np.where(self.rows<0,self.ranges,0)
            for row,layer in self.layers.items():
                if row<defer_from:
                    np.maximum(expected,layer,out=expected)
        required=expected>0
        if not required.any():
            return True
        if depth is None:
            return False
        idx=zoom_pixels(np.nonzero(required),DEPTH_SIZE,zoom)
        if idx is None:
            return False
        actual=depth[idx]
        return bool(np.all((actual<=5000)&(actual>expected[required]+15)))


class SideClearance(Clearance):
    """Retain obstacle rays in their own view and check their center RGB projection."""

    def __init__(self):
        super().__init__()
        self.columns=np.full(self.ranges.shape,-1,dtype=np.int16)
        self.colors=np.zeros((*self.ranges.shape,3),dtype=np.uint8)

    def record(self,view,parts,color,fov):
        focal=.5*DEPTH_SIZE/math.tan(math.radians(fov/2))
        for part in parts:
            near=abs(part.xy[:,0]-2.02)<.26
            idx=part.rows[near],part.cols[near]
            closer=self.register(idx,view.depth,part.xy[near,1])
            if color is None:
                continue
            # Keep each ray's nearest RGB witness even if only the other
            # obstacle is seen on a later frame at this frozen pose.
            keep=closer|(self.columns[idx]<0)
            i,j=(axis[keep] for axis in idx)
            col=j+.5+view.offset*focal*1000/view.depth[i,j]
            inside=(col>=0)&(col<DEPTH_SIZE)
            i,j=i[inside],j[inside]
            self.columns[i,j]=(col[inside]*SIZE/DEPTH_SIZE).astype(int)
            self.colors[i,j]=color[((i+.5)*SIZE/DEPTH_SIZE).astype(int),self.columns[i,j]]

    def projected(self,defer_from=None):
        valid=self.columns>=0
        if valid.sum()<12:
            return None
        if defer_from is not None:
            valid &= self.rows<defer_from
        i,j=np.nonzero(valid)
        if not len(i):
            return None
        return (((i+.5)*SIZE/DEPTH_SIZE).astype(int),self.columns[i,j]),self.colors[i,j].astype(np.float32)

    def cleared(self,view,color,zoom=1.,defer_from=None):
        if view is None or not self.clear(view.depth,zoom,defer_from):
            return False
        patch=self.projected(defer_from)
        if patch is None:
            return True
        if color is None:
            return False
        pixels,old=patch
        pixels=zoom_pixels(pixels,SIZE,zoom)
        if pixels is None:
            return False
        now=color[pixels].astype(np.float32)
        # A camera gain change alone is not evidence that an obstacle left.
        a,b=np.linalg.norm(old),np.linalg.norm(now)
        return bool(min(a,b)>0 and np.linalg.norm(old/a-now/b)>.20)


def camera_standoff(robot):
    return .88 if robot == "g1" else 1.06


class CameraRun:
    def __init__(self, robot, query, project=lambda pose: pose, *, task=None):
        # Only a new view can choose its calibration. Retries and remembered
        # depth rays must keep the issued projection until their checks pass.
        self.project = project
        room = Kitchen(robot)
        self.standoff = camera_standoff(robot)
        self.task = task
        self.distances = dict(task.standoffs) if task else {"visual": self.standoff}
        self.return_slots = dict(task.returns) if task else {}
        self.return_names = dict(task.targets) if task else {}
        self.rear_destinations = task.rear_stops if task else set()
        room.targets.update(dict.fromkeys((*self.distances,*self.return_slots),0.))
        steps = task.actions if task else ["visual"]
        program = Program(1.55, .6, .05, 32, 6, .0003,
                          dict(progress=6, distance=-.2, effort=-.02, settled=.3))
        world = World(robot, "kitchen", room=room)
        self.preflight = preflight(world, program, steps)
        actor = train(robot, program, 7, lambda _: None, lambda: None, steps=["approach","home"])
        self.trial = Trial(world, actor, program, steps, 23)
        self.tracker = Tracker(query)
        self.step_targets = task.step_targets if task else ()
        self.target_ranges = dict(task.target_ranges) if task else {}
        self.inactive_tracks = {}
        self.clearance = Clearance()
        self.side_memory = {}
        self.floor = FloorWatch(layout()["plane"],scan_surface=scanned_aisle_floor())
        self.floor_color = scanned_floor_color(robot)
        self.clearance_pose = None
        self.lookalike_probe_pose = None
        self.lookalike_probe_step = 0
        self.lookalike_empty_views = 0
        self.target = self.goal_step = None
        self.operator_paused = False
        self.rear_watch = RearWatch(layout()["plane"]) if self.rear_destinations.intersection(steps) else None
        self.checkpoint_bound = False
        self.rear_frames = 0
        self.rear_coverage = None
        self.route_limit = None
        self.seq = 0
        self.side_blocked = False
        self.inspection_blocked = False
        self.inspection_can_supplement = None
        self.range_recheck = False
        self.shadow_verified = False
        self.check_route = False
        self.missing_eye = False
        self.state = "searching"
        self.pose = camera(room, self.trial.w.d)
        self.observed = None
        self.visible = []
        self.replans = 0
        self.credit = 0.

    @property
    def rear(self):
        return self.rear_watch is not None and self.trial.destination in self.rear_destinations

    @property
    def target_handoff(self):
        return (not self.rear and self.goal_step is not None and self.step_targets
                and self.tracker.query != self.step_targets[self.goal_step])

    def prepare_next_target(self):
        self.tracker.pause("confirming")
        if not self.step_targets:
            return
        next_target = self.step_targets[self.trial.index]
        if next_target is None:
            self.tracker.interrupt()
            reference = self.return_slots.get(self.trial.action)
            if reference is not None:
                # Use the precise authorized goal previously scored as reached.
                # The placeholder never gets a simulator tick.
                checkpoint = next((row for row in reversed(self.trial.completed) if row["action"]==reference),None)
                self.checkpoint_bound = checkpoint is not None
                if self.checkpoint_bound:
                    self.trial.room.targets[self.trial.action] = checkpoint["goal"][0]
                    self.trial.replan("return to verified checkpoint")
            self.rear_frames = 0
            self.observed = None
            self.visible = []
            return
        if next_target != self.tracker.query:
            self.inactive_tracks[self.tracker.query] = self.tracker
            previous = self.inactive_tracks.pop(next_target,None)
            self.tracker = previous if previous is not None else Tracker(next_target)
            if previous is not None:
                # A previously bound object could have changed out of view.
                self.tracker.interrupt()
            self.observed = None

    def command(self, instruction):
        if self.task is None or self.trial.status != "running":
            raise ValueError("Start a camera-guided task first.")
        text = " ".join(instruction.lower().split()).rstrip(".!?")
        if text in ("pause", "pause the run", "resume", "resume the run"):
            self.operator_paused = text.startswith("pause")
            self.rear_frames = 0
            self.tracker.pause("confirming")
            self.trial.hold.clear()
            self.credit = 0.
            self.trial.edits.append("pause" if self.operator_paused else "resume")
            self.state = "paused" if self.operator_paused else "confirming"
        elif text in ("slow down", "walk slower", "normal speed", "resume normal speed"):
            self.trial.change("slower" if "speed" not in text else "normal")
        else:
            raise ValueError("Try “pause”, “resume”, “slow down” or “normal speed”.")

    def discard_expired(self, previous=None):
        if previous is not None:
            self.tracker = previous
        self.tracker.interrupt()
        self.reset_lookalike_probe()
        if self.clearance_pose is not None:
            # Retry from the registered pose with a new optical challenge.
            self.pose,self.clearance_pose = self.clearance_pose,None
        self.state = "stale"
        self.visible = []
        self.observed = None
        self.route_limit = None
        self.side_blocked = self.shadow_verified = self.missing_eye = False
        self.inspection_blocked = False
        self.inspection_can_supplement = None
        self.rear_frames = 0
        self.rear_coverage = None
        self.credit = 0.
        self.trial.hold.clear()

    def clear_vacated_lookalike_positions(self, observations, depth, side_views):
        if not self.tracker.lookalike_positions or depth is None or tuple(v.offset for v in side_views)!=SIDE_OFFSETS:
            return
        right = np.asarray(self.pose["right"])
        eyes = [(self.pose,depth)]
        eyes.extend((dict(self.pose,eye=np.asarray(self.pose["eye"])+v.offset*right),v.depth) for v in side_views)
        self.tracker.lookalike_positions = tuple(
            point for point in self.tracker.lookalike_positions
            if any(np.linalg.norm(o.xy-point)<=.16 for o in observations) or not self.floor.sees_clear_patch(point,eyes))

    def reset_lookalike_probe(self):
        if self.lookalike_probe_pose is not None:
            self.pose,self.lookalike_probe_pose = self.lookalike_probe_pose,None
        self.lookalike_probe_step = 0
        self.lookalike_empty_views = 0

    def check_lookalike_gap(self, observations, depth, side_views):
        """Find two consecutive registered groups that see every witnessed site empty."""
        sites = self.tracker.lookalike_gap_sites
        if not sites:
            return
        if (observations or depth is None or tuple(v.offset for v in side_views)!=SIDE_OFFSETS
                or any(v.parts for v in side_views)):
            self.reset_lookalike_probe()
            return
        right = np.asarray(self.pose["right"])
        eye = np.asarray(self.pose["eye"])
        eyes = ((self.pose,depth),*((dict(self.pose,eye=eye+v.offset*right),v.depth) for v in side_views))
        evidence = [self.floor.witness_patch_evidence(site,eyes) for site in sites]
        if any(conflict for _,conflict in evidence):
            self.reset_lookalike_probe()
            return
        clear = all(covered for covered,_ in evidence) and not self.tracker.lookalike_positions
        self.lookalike_empty_views = self.lookalike_empty_views+1 if clear else 0
        if self.lookalike_empty_views==2:
            self.tracker.lookalike_gap_sites = ()
            self.reset_lookalike_probe()
            return
        if self.lookalike_probe_step==len(LOOKALIKE_PROBE_OFFSETS):
            self.reset_lookalike_probe()
            return
        if self.lookalike_probe_pose is None:
            self.lookalike_probe_pose = self.pose
        parked = self.lookalike_probe_pose
        lateral,height = LOOKALIKE_PROBE_OFFSETS[self.lookalike_probe_step]
        self.lookalike_probe_step += 1
        shifted = np.asarray(parked["eye"])+lateral*np.asarray(parked["right"])+[0.,0.,height]
        self.pose = self.project(dict(parked,eye=shifted.tolist()))

    def proposed_route(self, xy):
        trial = self.trial
        start = trial.room.xy(trial.point())[1]
        distance = self.distances.get(trial.action)
        goal = float(xy[1]-distance)-trial.room.origin[1] if distance is not None else float(trial.goal[0])
        if self.goal_step==trial.index and abs(goal-self.target)<=.145:
            goal = self.target
        return start,goal+trial.room.origin[1],goal

    def inspection_route_clear(self, start, stop, depth, side_views, supplemental=None):
        self.inspection_can_supplement = False
        points = self.floor.inspected_route_points(start,stop)
        if not points.size:
            return True
        if depth is None or tuple(view.offset for view in side_views)!=SIDE_OFFSETS:
            return False
        eye,right = (np.asarray(self.pose[k]) for k in ("eye","right"))
        views = [(self.pose,depth)]
        views.extend((dict(self.pose,eye=eye+view.offset*right),view.depth) for view in side_views)
        extra = None
        if supplemental is not None:
            extra = (dict(self.pose,eye=eye+supplemental.offset*right),supplemental.depth)
        clear,self.inspection_can_supplement = self.floor.inspected_floor_evidence(points,views,extra)
        return clear

    def advance_return(self, age, depth, color, side_views, blank, deadline):
        trial = self.trial
        start_x,start = trial.room.xy(trial.point())
        stop = trial.room.xy(trial.goal)[1]
        self.observed = None
        self.visible = []
        self.rear_coverage = None
        if blank:
            state = "unverified"
        elif trial.destination in self.return_slots and not self.checkpoint_bound:
            state,self.route_limit = "outside","The earlier checkpoint has not been verified."
        elif stop > start+.145:
            state,self.route_limit = "outside","The return checkpoint is ahead of the robot."
        else:
            state,self.route_limit,self.rear_coverage = self.rear_watch.check(
                self.pose,start,stop,depth,color,side_views,camera_rays,start_x=start_x)
            if state=="clear" and not self.inspection_route_clear(start,stop,depth,side_views):
                self.inspection_blocked = True
                state = "unverified"
        if deadline_expired(deadline):
            self.discard_expired()
            return
        if state=="range_drift":
            self.range_recheck = True
            state = "unverified"
        if state!="clear" or self.operator_paused:
            self.state = "paused" if state=="clear" else state
            self.rear_frames = 0
            self.credit = 0.
            trial.hold.clear()
            return
        if not self.rear_frames:
            # The second packet must match the new calibrated projection.
            fov = 92.35 if self.pose["fov"]<=92 else 91.65
            if self.range_recheck:
                fov = 94. if self.pose["fov"]<=92 else 90.
            self.pose = self.project(dict(self.pose,fov=fov))
            self.rear_frames = 1
            self.state = "confirming"
            return
        self.rear_frames = 2
        previous = self.target,self.goal_step,trial.phase
        self.target = float(trial.goal[0])
        self.goal_step = trial.index
        trial.phase = "return"
        elapsed = trial.elapsed
        if not self.step_simulation(age,deadline):
            self.target,self.goal_step,trial.phase = previous
        elif trial.elapsed>elapsed:
            self.floor.forget_inspected_route(start,stop)

    def step_simulation(self, age, deadline=None):
        trial = self.trial
        if deadline_expired(deadline):
            self.discard_expired()
            return False
        self.credit += min(age,.16)
        step = trial.index
        started = trial.elapsed
        expired = False
        def allow_step():
            return not deadline_expired(deadline)
        while self.credit >= .02 and trial.status=="running" and trial.index==step:
            if deadline is None:
                trial.tick()
            elif not allow_step() or trial.tick(allow_step=allow_step) is False:
                expired = True
                break
            self.credit -= .02
        if trial.index!=step:
            self.prepare_next_target()
            self.credit = 0.
        if self.tracker.weak_frames:
            trial.hold.clear()
        if trial.elapsed!=started:
            self.range_recheck = False
        if not expired or trial.elapsed!=started:
            self.pose = self.project(camera(trial.room,trial.w.d,rear=self.rear))
        if expired:
            self.discard_expired()
            return trial.elapsed!=started
        self.state = trial.status if trial.status!="running" else "tracking"
        return True

    def advance(self, observations, age, depth=None, *, blank=False, side_views=(), color=None, deadline=None,
                supplemental=None):
        trial = self.trial
        if trial.status != "running":
            raise ValueError("This run has ended.")
        self.seq += 1
        self.route_limit = None
        self.side_blocked = False
        self.inspection_blocked = False
        self.inspection_can_supplement = None
        self.shadow_verified = False
        requested_eye = self.check_route or self.floor.reference is None or self.floor.pending or self.target_handoff
        self.check_route = False
        self.missing_eye = False
        if not 0 <= age <= MAX_AGE or deadline_expired(deadline):
            self.discard_expired()
            return
        if self.rear:
            self.advance_return(age,depth,color,side_views,blank,deadline)
            return
        if supplemental is not None and not blank:
            for part in supplemental.parts:
                self.floor.remember_inspected_surface(part.xy)
        pose_before,probe_before = self.pose,self.clearance_pose
        inspect_floor = False
        floor = self.floor.fork() if deadline is not None else self.floor
        # Association can finish on the same frame that fails path checks.
        # Keep approval provisional until both checks pass. Tracker replaces
        # its arrays on update, so this snapshot shares only immutable inputs.
        probe = self.clearance_pose is not None
        remembered = (self.clearance.ranges.any() or bool(self.side_memory) or
                      self.floor.pending or self.floor.start_required is not None)
        views = {view.offset:view for view in side_views}
        zoom = (math.tan(math.radians(self.clearance_pose["fov"]/2)) /
                math.tan(math.radians(self.pose["fov"]/2))) if probe else 1.
        sides_clear = all(memory.cleared(views.get(offset),color,zoom)
                          for offset,memory in self.side_memory.items())
        previous = copy(self.tracker)
        if blank or (depth is not None and not np.any((depth>=100)&(depth<=5000))):
            observations = []
            self.tracker.interrupt()
            self.state = "lost"
        else:
            parts = registered_side_parts(observations,side_views)
            corroborated = parts is not None
            by_example = any(o.appearance is not None for o in observations)
            if corroborated and (by_example or all(o.pixels is not None for o in observations)):
                depths = (depth,*(view.depth for view in side_views))
                # A truncated silhouette can look less like the target a
                # moment later. Do not let that frame change approval to an
                # appearance-only check or advance the visible context.
                corroborated = all(has_consistent_silhouettes(o,sides,depths,self.pose)
                                   for o,sides in zip(observations,parts,strict=True))
                if corroborated and by_example:
                    observations = [replace(o,footprint=observed_footprint(o,sides))
                                    for o,sides in zip(observations,parts,strict=True)]
            self.tracker.follow_lookalikes(observations,corroborated=corroborated)
            self.clear_vacated_lookalike_positions(observations,depth,side_views)
            # Bind live approval to three agreeing depth views, even when
            # the center image contains only one plausible target.
            self.state = self.tracker.update(observations,corroborated=corroborated,
                                             require_review_geometry=color is not None or bool(self.tracker.lookalike_gap_sites))
            if self.state == "review" and (probe or not sides_clear or not self.clearance.clear(depth)):
                self.tracker.review = None
                self.state = "unverified"
        self.visible = [o for o in observations if o.eligible]
        selected = next((o for o in observations if o.label==self.tracker.query),None)
        if self.tracker.weak_frames:
            self.visible.append(selected)
        self.observed = (selected if selected is not None and (selected.eligible or self.tracker.weak_frames)
                         else next(iter(self.visible),None))
        blockers = []
        side_obstacles = []
        if self.state in ("confirming","tracking"):
            xy = self.tracker.estimate if self.tracker.locked else selected.xy
            start,stop,goal = self.proposed_route(xy)
            distance = self.distances.get(trial.action)
            step_changed = self.goal_step != trial.index
            wide = self.pose.get("floorView",False)
            moving_stop = distance is not None and self.target is not None and abs(goal-self.target)>.145
            # The legacy box detector omits pixel masks but receives the
            # same timed depth packets. Pose-only simulations have neither.
            camera_measurement = selected.pixels is not None or (depth is not None and deadline is not None)
            initial_range = (self.target_ranges.get(self.tracker.query)
                             if self.target is None or self.target_handoff else None)
            for obstacle in observations:
                if obstacle is selected:
                    continue
                if obstacle.in_path(start,stop):
                    blockers.append(obstacle)
                elif not probe:
                    floor.protect_future_floor(obstacle.surface,start,stop)
            side_blockers = False
            for view in side_views:
                parts=[part for part in view.parts if in_corridor(part.xy,start,stop)]
                if parts:
                    side_blockers = True
                    if not probe:
                        side_obstacles.append((view,parts))
                        for part in parts:
                            floor.remember_surface(part.xy)
            # Only defer rays beyond the entire new stopping margin. Review
            # still requires the original, unfiltered clearance checks.
            defer_from = None
            if (remembered and self.target is not None and color is not None
                    and all(offset in views for offset in SIDE_OFFSETS)):
                defer_from = floor.first_deferred_row(start,stop)
            defer = defer_from is not None
            if defer and not sides_clear:
                sides_clear = all(memory.cleared(views[offset],color,zoom,defer_from)
                                  for offset,memory in self.side_memory.items())
            if blockers:
                if depth is not None and not probe:
                    for obstacle in blockers:
                        floor.remember_surface(obstacle.surface)
                self.state = "blocked"
            # The side eyes may veto a step, never nominate a target. Check
            # the new stop on the very frame that proposes a longer route.
            elif side_blockers:
                self.side_blocked = True
                self.state = "unverified"
            elif not sides_clear:
                self.state = "unverified"
            elif depth is not None and self.route_range_below_floor(depth,side_views,supplemental):
                self.hold_range_alignment()
            elif (depth is not None and color is not None and tuple(v.offset for v in side_views)==SIDE_OFFSETS
                  and floor.raised_route_patch(self.registered_ranges(depth,side_views),start,stop)):
                self.state = "unverified"
                self.route_limit = "A raised surface is in the aisle. Waiting for the path to clear."
            elif not self.inspection_route_clear(start,stop,depth,side_views,supplemental):
                self.inspection_blocked = True
                self.state = "unverified"
            elif ((probe and depth is None) or not self.clearance.clear(depth,zoom,defer_from) or
                  (depth is not None and missing_path_depth(depth,self.pose,layout()["plane"],start,stop))):
                self.state = "unverified"
            elif not -.10 <= goal <= 2.35 or abs(xy[0]-2.02) > .22:
                self.state = "outside"
            elif initial_range and not initial_range[0] <= xy[1] <= initial_range[1]:
                self.route_limit = (f"Place the visible target from {initial_range[0]:.2f} to "
                                    f"{initial_range[1]:.2f} m along the aisle for this task.")
                self.state = "outside"
            elif self.task is not None and stop < start-.145:
                self.route_limit = "This stop is behind the robot. Choose a task that moves up the aisle."
                self.state = "outside"
            elif self.task is not None and distance is None and stop > xy[1]-self.standoff+.02:
                self.route_limit = "The target is too close to this stop. Move it farther up the aisle."
                self.state = "outside"
            elif not corroborated and (wide or (moving_stop and camera_measurement)):
                # A clear floor does not establish where a target moved. Every
                # live ticket, including the final optical probe, needs both
                # side views. An unrelated surface may be visible in just one.
                center = foreground(self.pose,floor.plane,depth).components() if depth is not None else ()
                if not registered_target(selected,center,side_views,depth,self.pose):
                    self.route_limit = "Waiting for all three depth cameras to agree on the target."
                    self.state = "unverified"
            if self.state in ("confirming","tracking"):
                floor_frame = floor.sample(self.pose,color,depth,observations)
                # Retain the last accepted floor across every veto and retry.
                # Never turn the obstruction into the background while waiting.
                extending = self.target is not None and goal > self.target+.145
                stereo = wide or (color is not None and (floor.reference is None or extending or defer
                                                        or self.target_handoff or floor.start_required is not None))
                changed = floor.changed(floor_frame,start,stop)
                if stereo or changed:
                    side = None
                    view = views.get(SIDE_OFFSETS[1])
                    if view is not None and view.color is not None:
                        shifted = dict(self.pose,eye=np.asarray(self.pose["eye"])+view.offset*np.asarray(self.pose["right"]))
                        side = floor.sample(shifted,view.color,view.depth)
                    if changed:
                        survey = None
                        if wide and side is not None and self.floor_color is not None:
                            survey = (self.floor_color,self.pose["eye"],
                                      floor.sample(self.pose,color,depth,observations,surveyed=True),
                                      floor.sample(shifted,view.color,view.depth,surveyed=True))
                        self.shadow_verified = floor.shadow(floor_frame,side,start,stop,survey=survey)
                        if not self.shadow_verified:
                            self.state = "unverified"
                            # World-space floor cells survive a tilt. Obstacle
                            # rays and optical challenges depend on the old lens.
                            inspect_floor = (not probe and not self.operator_paused
                                             and not self.pose.get("floorView")
                                             and not self.clearance.ranges.any() and not self.side_memory
                                             and floor.shadow_left_view(floor_frame,side,start,stop))
                            if inspect_floor:
                                floor.required |= floor.verified_region & floor.route_rows(start,stop)[:,None]
                    if stereo:
                        self.check_route = True
                        # A newly moved target normally needs a second look.
                        # Use that same ticket for the extra image. A smooth
                        # drift can cross the replan threshold while locked,
                        # so missing evidence must veto that step too.
                        awaiting = (not requested_eye and self.state=="confirming" and
                                    (extending or defer or self.target_handoff))
                        if side is None:
                            if not awaiting:
                                self.missing_eye = requested_eye
                                self.state = "unverified"
                        elif wide and not floor.reframed_coverage(floor_frame,side,start,stop):
                            self.state = "unverified"
                            self.route_limit = "Waiting for both cameras to see the disputed floor."
                        elif not floor.stereo_clear(floor_frame,side,start,stop):
                            self.state = "unverified"
                        elif (floor.reference is None and self.floor_color is not None
                              and tuple(v.offset for v in side_views)==SIDE_OFFSETS):
                            center_scan = floor.sample(self.pose,color,depth,observations,surveyed=True)
                            side_scan = floor.sample(shifted,view.color,view.depth,surveyed=True)
                            surveyed_color = self.floor_color.nearest(self.pose["eye"])
                            verdict = floor.surveyed_color(surveyed_color,center_scan,side_scan,start,stop)
                            if verdict == "unverified":
                                self.state = "unverified"
                                self.route_limit = "The camera sees a change on the scanned floor. Waiting for a clear view."
                            elif verdict == "shadow":
                                self.shadow_verified = True
                                # The verified darkening still is not a
                                # suitable background. Retain the surveyed
                                # floor until live cameras see clear floor.
                                floor_frame = None
            if self.state in ("blocked","unverified","outside"):
                self.tracker = previous
                self.tracker.veto()
        if deadline_expired(deadline):
            self.discard_expired(previous)
            return
        if self.tracker.lookalike_gap_sites and not probe:
            self.check_lookalike_gap(observations,depth,() if blank else side_views)
            if deadline_expired(deadline):
                self.discard_expired(previous)
                return
        if blockers and depth is not None and not probe:
            self.clearance.remember(depth,blockers)
        for view,parts in side_obstacles:
            if view.offset not in self.side_memory:
                self.side_memory[view.offset]=SideClearance()
            self.side_memory[view.offset].record(view,parts,color,self.pose["fov"])
        if probe:
            # Keep asking for the alternate projection while a frozen
            # sensor sends the original pixels. A failed probe cannot
            # change the stored obstacle rays or authorize any motion.
            if not blank:
                self.pose, self.clearance_pose = self.clearance_pose, None
            if self.state == "confirming":
                self.tracker.veto()
                self.state = "unverified"
        elif remembered and self.state == "tracking":
            # Both registered depth checks passed. Require the optical
            # check last so a replay on the final request cannot start motion.
            self.tracker = previous
            self.state = "confirming"
            self.clearance_pose = self.pose
        if not self.tracker.locked:
            self.floor = floor
            if inspect_floor:
                self.pose = self.project(floor_view(self.pose,trial.room.robot))
                self.route_limit = "Checking the floor from a wider view."
            elif self.state == "confirming" and (not remembered or self.clearance_pose is not None):
                # Move edges by about 0.6 pixel so a live view survives JPEG rounding.
                base = FLOOR_VIEW_FOV if self.pose.get("floorView") else 70.
                fov = base-.12 if self.pose["fov"]>=base else base+.12
                if self.range_recheck:
                    # The same unchanged scene can return clean ranges from
                    # one eye only. Use a wider projection change so the
                    # history can distinguish its next genuine image.
                    fov = base+2 if self.pose["fov"]<=base else base-2
                self.pose = self.project(dict(self.pose,fov=fov))
            trial.hold.clear()
            self.credit = 0.
            return
        if self.operator_paused:
            self.floor = floor
            self.state = "paused"
            self.credit = 0.
            return
        # Do not discard remembered rays after a single good frame. The lock
        # also requires a second fresh observation at the same frozen pose.
        floor.accept(floor_frame, defer_from=defer_from)
        if deadline_expired(deadline):
            self.pose,self.clearance_pose = pose_before,probe_before
            self.discard_expired(previous)
            return
        self.check_route = False
        destination_before = self.target,self.goal_step,trial.phase
        goal_before,error_before = trial.goal,trial.error
        action = trial.action
        room_target_before = trial.room.targets.get(action)
        replans_before,history_end = self.replans,len(trial.replans)
        goal_changed = step_changed or abs(goal-self.target) > .145
        if distance is not None and goal_changed:
            self.replans += int(not step_changed)
            trial.room.targets[trial.action] = goal
            trial.replan("confirmed camera destination" if step_changed else "camera target moved")
        self.target = goal
        self.goal_step = trial.index
        if goal_changed and trial.action not in WAITS:
            trial.phase = "return" if goal < trial.point()[0] else "outbound"
        if self.tracker.weak_frames:
            # A continuity observation cannot certify the final stable hold.
            trial.hold.clear()
        elapsed = trial.elapsed
        if self.step_simulation(age,deadline):
            if trial.elapsed>elapsed:
                floor.forget_inspected_route(start,stop)
            self.floor = floor
            self.clearance.reset()
            self.side_memory.clear()
        else:
            # Policy evaluation can exhaust the lease after preparing a new
            # destination. With no authorized tick, discard that preparation.
            self.target,self.goal_step,trial.phase = destination_before
            if distance is not None and goal_changed:
                trial.room.targets[action] = room_target_before
                trial.goal,trial.error = goal_before,error_before
                del trial.replans[history_end:]
                self.replans = replans_before
            self.discard_expired(previous)

    def hold_range_alignment(self):
        self.state = "unverified"
        self.range_recheck = True
        self.route_limit = "Depth readings fall below the kitchen floor. Waiting for fresh measurements."

    def route_range_below_floor(self, depth, side_views, supplemental=None):
        views = side_views if supplemental is None else (*side_views,supplemental)
        return any(self.floor.range_below_floor(eye,image) for eye,image in self.registered_ranges(depth,views))

    def registered_ranges(self, depth, side_views):
        eye,right = (np.asarray(self.pose[k]) for k in ("eye","right"))
        return ((self.pose,depth),*((dict(self.pose,eye=eye+view.offset*right),view.depth) for view in side_views))

    def result(self):
        obs = self.observed
        trial = self.trial
        task = {}
        if self.task:
            report_trial = trial.report()
            changes = [
                dict(change, fromY=trial.room.xy(change["before"])[1], toY=trial.room.xy(change["target"])[1])
                for change in report_trial["replans"]
            ]
            completed = [dict(row, cameraTarget=self.step_targets[row["step"]-1])
                         for row in report_trial["completed"]]
            reference = self.return_slots.get(trial.destination) if self.rear else None
            checkpoint = self.return_names.get(reference) if reference else None
            name = (f"recorded stop near the {checkpoint}" if checkpoint else reference) if reference else None
            task = dict(instructions=self.task.instructions, targetName=None if self.rear else self.tracker.query,
                        returnTarget=name, cameraDirection="rear" if self.rear else "forward", rearCoverage=self.rear_coverage if self.rear else None,
                        targetHandoff=bool(self.target_handoff), step=report_trial["step"],
                        completed=completed, interventions=report_trial["interventions"],
                        routeChanges=changes, operatorPaused=self.operator_paused)
        return dict(seq=self.seq, pose=self.pose, state=self.state, reason=trial.reason, routeLimit=self.route_limit, **task,
                    interrupted=self.tracker.interrupted, lostSight=self.tracker.lost_sight,
                    positionExchange=self.tracker.position_exchange, lookalikeOnly=self.tracker.lookalike_only,
                    lookalikeGap=bool(self.tracker.lookalike_gap_sites), lookalikeProbe=self.lookalike_probe_pose is not None,
                    lookalikeEmptyViews=self.lookalike_empty_views,
                    recoveryReview=self.tracker.recovery_review,
                    sideOffsets=list(SIDE_OFFSETS), sideBlocked=self.side_blocked,
                    inspectionObstacle=self.inspection_blocked,
                    colorOffset=SIDE_OFFSETS[1] if (self.rear or self.floor.reference is None or self.floor.pending
                                                    or self.shadow_verified or self.check_route or self.target_handoff) else None,
                    missingEye=self.missing_eye,
                    initialMismatch=self.state=="unverified" and self.floor.start_required is not None and not self.floor.pending,
                    shadowVerified=self.shadow_verified,
                    floorChanged=self.state=="unverified" and self.floor.pending and not self.side_blocked,
                    checkingObstacle=self.state=="unverified" and not self.floor.pending and bool(self.side_memory) and not self.side_blocked,
                    seconds=round(trial.elapsed, 3), robotXY=trial.room.xy(trial.point()),
                    estimate=self.tracker.estimate.tolist() if self.tracker.locked and not self.rear else None,
                    goalY=None if self.target is None else self.target+trial.room.origin[1],
                    replans=self.replans, standoff=self.standoff, continuityFrames=self.tracker.weak_frames,
                    detections=[report_observation(o) for o in self.visible],
                    detection=report_observation(obs) if obs else None)
