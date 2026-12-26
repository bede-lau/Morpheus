"""Compare RGB observations of the same floor cells across calibrated eye poses."""
from dataclasses import dataclass
from copy import copy
from functools import lru_cache
import hashlib
import json
import math
from zipfile import BadZipFile

import numpy as np


@dataclass
class FloorImage:
    rgb: np.ndarray
    visible: np.ndarray


@dataclass(frozen=True)
class FloorColorMap:
    eyes: np.ndarray
    rgb: np.ndarray
    visible: np.ndarray

    def nearest(self, eye, *, required=None):
        indices = np.argsort(np.linalg.norm(self.eyes-eye, axis=1))
        if required is not None:
            complete = self.visible[:,required].all(axis=1)
            indices = indices[complete[indices]]
        return tuple(FloorImage(self.rgb[i], self.visible[i]) for i in indices[:2])


# Each depth ray and each world footprint use the very same row boundaries.
ROW_CENTERS = np.arange(.03, 2.25, .02)
COLUMN_CENTERS = 2.02+(np.arange(52)-25.5)*.01
FLOOR_COLOR_ROBOTS = ("g1", "go2")


def floor_color_path():
    from .kitchen import ROOT

    return ROOT/".morpheus/assets/kitchen-floor-color.npz"


@lru_cache(maxsize=1)
def floor_color_key():
    from .kitchen import ROOT, layout

    room = layout()
    with (ROOT/"public/samples"/room["scan"]).open("rb") as scan:
        digest = hashlib.file_digest(scan, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(
        ["floor-color-v3", digest, room["revision"], room["matrix"], room["plane"], FLOOR_COLOR_ROBOTS,
         COLUMN_CENTERS.tolist(), ROW_CENTERS.tolist()]
    ).encode()).hexdigest()


@lru_cache(maxsize=len(FLOOR_COLOR_ROBOTS))
def scanned_floor_color(robot):
    if robot not in FLOOR_COLOR_ROBOTS:
        return None
    path = floor_color_path()
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            eyes, rgb, visible = data["eyes"], data["rgb"], data["visible"]
            shape = (*eyes.shape[:2], len(ROW_CENTERS), len(COLUMN_CENTERS))
            if (eyes.ndim != 3 or eyes.shape[0] != len(FLOOR_COLOR_ROBOTS) or eyes.shape[2] != 3
                    or not eyes.shape[1] or eyes.dtype.kind not in "if" or not np.isfinite(eyes).all()
                    or data["key"].shape != () or data["key"].item() != floor_color_key()
                    or rgb.shape != (*shape, 3) or rgb.dtype != np.float32
                    or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255
                    or visible.shape != shape or visible.dtype != bool):
                return None
    except (BadZipFile, EOFError, KeyError, OSError, ValueError):
        return None
    eyes.setflags(write=False)
    rgb.setflags(write=False)
    visible.setflags(write=False)
    index = FLOOR_COLOR_ROBOTS.index(robot)
    return FloorColorMap(eyes[index], rgb[index], visible[index])


@lru_cache(maxsize=1)
def scanned_aisle_floor():
    from ..room_mesh import GLB, floor_surface, load_raw_mesh
    from .kitchen import layout

    room = layout()
    matrix = np.asarray(room["matrix"]).reshape((4,4),order="F")
    surface = floor_surface(load_raw_mesh(GLB),matrix,room["plane"],COLUMN_CENTERS,ROW_CENTERS)
    surface.setflags(write=False)
    return surface


def surface_rows(y):
    return np.clip(np.searchsorted(ROW_CENTERS+.01,y),0,len(ROW_CENTERS)-1)


class FloorWatch:
    """A change may veto travel. It cannot locate, name or select an object."""

    def __init__(self, plane, *, rows=ROW_CENTERS, columns=None, scan_surface=None):
        # One sample per centimetre across the 52 cm aisle, every 2 cm along it.
        self.y = rows
        if columns is None:
            columns = COLUMN_CENTERS
        x,y = np.meshgrid(columns,self.y)
        a,b,c = plane
        self.plane = np.asarray(plane)
        self.points = np.stack((x,y,a*x+b*y+c),axis=-1)
        self.scan_points = None
        if scan_surface is not None:
            self.scan_known = np.isfinite(scan_surface)
            z = np.where(self.scan_known,scan_surface,self.points[:,:,2])
            self.scan_points = np.stack((x,y,z),axis=-1)
        self.reference = None
        self.disputed = np.zeros(x.shape,bool)
        self.obstacles = np.zeros(x.shape,bool)
        self.inspected = np.zeros(x.shape,bool)
        self.deferred = np.zeros(x.shape,bool)
        self.untrusted = np.zeros(x.shape,bool)
        self.front = np.zeros(x.shape,bool)
        self.checked = None
        self.start_required = None
        self.required = None
        self.protected = None
        self.verified_region = None
        self.candidate_region = None

    def fork(self):
        """Stage per-frame changes to writable masks while sharing captured views."""
        draft = copy(self)
        for name in ("disputed","obstacles","inspected","deferred","untrusted","front","start_required","required"):
            mask = getattr(self,name)
            if mask is not None:
                setattr(draft,name,mask.copy())
        return draft

    @property
    def pending(self):
        return self.required is not None

    def _surface_cells(self, points):
        if points is None:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        x,y = points.T
        keep = (abs(x-2.02)<.26) & (y>.02) & (y<2.25)
        # Map the return to the cell containing it. Use the near edge of
        # that cell below, including the first sample centered at 3 cm.
        i = surface_rows(y[keep])
        j = np.clip(np.floor((x[keep]-1.76)/.01).astype(int),0,self.points.shape[1]-1)
        return i, j

    def remember_surface(self, points):
        """Record the world footprint of a range veto while the robot is stopped."""
        i, j = self._surface_cells(points)
        self.obstacles[i,j] = True

    def remember_inspected_surface(self, points):
        """Keep occupied floor cells measured away from the walking camera pose."""
        rows,cols = self._surface_cells(points)
        self.inspected[rows,cols] = True

    def inspected_route_points(self,start,stop):
        required = self.inspected & self.route_rows(start,stop)[:,None]
        return self.points[required]

    def forget_inspected_route(self,start,stop):
        self.inspected[self.route_rows(start,stop)] = False

    def protect_future_floor(self, points, start, stop):
        """Keep the clear reference when a verified surface is beyond this stop."""
        if self.reference is None:
            return
        i, j = self._surface_cells(points)
        beyond = self.y[i]-.01 > max(start,stop)+.40+1e-6
        # An earlier sighting protects the optical reference. Require exact
        # binocular cells only after the live floor checks find disagreement.
        self.deferred[i[beyond],j[beyond]] = True

    def first_deferred_row(self, start, stop):
        first = int(np.searchsorted(self.y-.01,max(start,stop)+.40+1e-6,side="right"))
        return first if self.obstacles[first:].any() else None

    def beyond_stop(self, start, stop):
        """Every recorded surface must be beyond the complete stopping margin."""
        first = self.first_deferred_row(start,stop)
        return first is not None and not self.obstacles[:first].any()

    def route_rows(self, start, stop):
        # Both end cells count when the safety margin falls on a seam.
        # Include a micrometre of tolerance for floating-point grid spacing.
        return ((self.y+.01>=min(start,stop)-.33-1e-6) &
                (self.y-.01<=max(start,stop)+.40+1e-6))

    def floor_offsets(self, points, pose, depth):
        """Sample signed height above the floor along each projected ray."""
        eye,look,right = (np.asarray(pose[k]) for k in ("eye","look","right"))
        rel = points-eye
        axial = rel@look
        scale = .5/math.tan(math.radians(pose["fov"]/2))/np.maximum(.1,axial)
        u = .5+(rel@right)*scale
        v = .5-(rel@np.cross(right,look))*scale
        n = depth.shape[0]
        cols = np.clip((u*n).astype(int),0,n-1)
        rows = np.clip((v*n).astype(int),0,n-1)
        height = eye[2]-eye[:2]@self.plane[:2]-self.plane[2]
        ranges = depth[rows,cols]
        # Do not learn a target as part of the floor, including when it moves.
        measured = ((height>0)&(axial>.1)&(u>.01)&(u<.99)&(v>.01)&(v<.99)&(ranges>=100)&(ranges<=5000))
        offset = (axial-ranges*.001)*height/np.maximum(.1,axial)
        return u,v,offset,measured

    def floor_readings(self, points, pose, depth):
        u,v,offset,measured = self.floor_offsets(points,pose,depth)
        visible = measured & (np.abs(offset)<.035)
        return u,v,visible,measured

    def project_floor(self, points, pose, depth):
        return self.floor_readings(points,pose,depth)[:3]

    def range_below_floor(self, pose, depth):
        """Detect a common range error using dispersed samples of the calibrated aisle."""
        _,_,height,measured = self.floor_offsets(self.points[::4,::5],pose,depth)
        count = np.count_nonzero(measured)
        # Local holes and uneven patches still go through the route's
        # independent coverage checks. A widespread below-floor return
        # invalidates the measurement even when depth cameras agree.
        return count>=48 and np.count_nonzero(measured & (height<-.012))>count/2

    def raised_route_patch(self, views, start, stop):
        """Find a coherent low surface above the scanned floor in two eyes."""
        if self.scan_points is None or len(views)<2:
            return False
        votes = np.zeros(self.scan_known.shape,np.uint8)
        for pose,depth in views:
            _,_,height,measured = self.floor_offsets(self.scan_points,pose,depth)
            votes += measured & self.scan_known & (height>.012) & (height<.065)
        return bool((self.patches(votes>=2) & self.route_rows(start,stop)[:,None]).any())

    def inspected_floor_evidence(self, points, views, supplemental=None):
        """Return whether the patch is clear and whether a fourth view can help."""
        samples = [self.floor_readings(points,pose,depth)[2:] for pose,depth in views]
        center, left, right = (row[0] for row in samples)
        supported = center & (left | right)
        for visible,valid in samples:
            supported &= visible | ~valid
        if not supported.all():
            return False,False
        if supplemental is None:
            return bool((left & right).all()),True
        extra,measured = self.floor_readings(points,*supplemental)[2:]
        clear = ((left & right) | extra) & (extra | ~measured)
        return bool(clear.all()),True

    def sees_clear_patch(self, center, views):
        return self.witness_patch_evidence(center,views)[0]

    def witness_patch_evidence(self, center, views):
        """Return agreement and valid disagreement for a patch in three range views."""
        if len(views)!=3:
            return False,False
        # Identity evidence may lie beside the walking aisle. Measure around
        # that location directly, using the same resolution as the floor grid.
        u,v = np.meshgrid(np.arange(-8,9)*.01,np.arange(-4,5)*.02)
        samples = np.stack((u,v),axis=-1)
        xy = center + samples[np.linalg.norm(samples,axis=-1)<=.080001]
        patch = np.column_stack((xy,xy@self.plane[:2]+self.plane[2]))
        readings = [self.floor_offsets(patch,pose,depth)[2:] for pose,depth in views]
        if any((measured & (np.abs(height)>=.035)).any() for height,measured in readings):
            return False,True
        if not all(measured.all() for _,measured in readings):
            return False,False

        # Shared range or eye-height drift can make a raised surface match
        # the nominal plane. Compare it with nearby floor in the same image.
        # The two bands lie past either end of a 36 cm prop at the site.
        x,y = np.meshgrid(np.linspace(1.84,2.20,9),center[1]+np.array([-.44,-.36,-.28,.28,.36,.44]))
        xy = np.column_stack((x.ravel(),y.ravel()))
        reference = np.column_stack((xy,xy@self.plane[:2]+self.plane[2]))
        complete = True
        for (height,_),(pose,depth) in zip(readings,views,strict=True):
            _,_,offset,measured = self.floor_offsets(reference,pose,depth)
            floor = offset[measured & (np.abs(offset)<.08)]
            if len(floor)<12:
                complete = False
                continue
            baseline = np.median(floor)
            if np.quantile(height,.8)-baseline>=.02:
                return False,True

            # In a shallow view the top of a low object projects onto floor
            # farther from the camera than its footprint. Check for positive
            # evidence there without using it to supply missing site rays.
            direction = center-np.asarray(pose["eye"][:2])
            ahead = .10*direction/max(.10,np.linalg.norm(direction))
            shifted = patch+np.r_[ahead,ahead@self.plane[:2]]
            _,_,offset,measured = self.floor_offsets(shifted,pose,depth)
            surface = offset[measured & (np.abs(offset)<.08)]
            if len(surface)>=12 and np.quantile(surface,.8)-baseline>=.02:
                return False,True
        return complete,False

    def sample(self, pose, color, depth, observations=(), *, surveyed=False):
        if color is None or depth is None:
            return None
        u,v,visible = self.project_floor(self.scan_points if surveyed else self.points,pose,depth)
        if surveyed:
            visible &= self.scan_known
        # Low rims fall below the height cutoff. Mask the observed silhouette
        # and its edge before a moved target can expose previously hidden floor.
        margin = 5/depth.shape[0]
        for obs in observations:
            if obs.box:
                x,y,w,h = obs.box
                visible &= ~((u>=x-margin)&(u<=x+w+margin)&(v>=y-margin)&(v<=y+h+margin))
        size = color.shape[0]
        j = np.clip((u*size).astype(int),1,size-2)
        i = np.clip((v*size).astype(int),1,size-2)
        # A small spatial average reduces JPEG and subpixel pose differences.
        rgb = sum(color[i+di,j+dj].astype(np.float32)
                  for di,dj in ((-1,-1),(-1,1),(1,-1),(1,1)))*.25
        return FloorImage(rgb,visible)

    def surveyed_color(self, references, center, side, start, stop):
        """Use two eyes to verify a suspected change before learning live floor."""
        ahead = self.route_rows(start,stop)[:,None]
        disputed = None
        for reference in references:
            common = reference.visible & center.visible & side.visible
            if common.sum() < 48:
                if disputed is None:
                    return "clear"
                continue
            errors = []
            for frame in (center, side):
                gain = np.median((frame.rgb[common].sum(axis=1)+12)/(reference.rgb[common].sum(axis=1)+12))
                errors.append(np.abs(frame.rgb-reference.rgb*gain).mean(axis=2)/min(1.,gain))
            residual = np.minimum(*errors)
            strong = self.patches(common & ahead & (residual>25))
            if disputed is None and not strong.any():
                return "clear"
            # A nearby survey can corroborate the same shadow, but cannot
            # clear a disagreement just by having a different appearance.
            if disputed is not None:
                unmatched = disputed & ~(common & (residual>12))
                if unmatched.sum()>.05*disputed.sum() or self.patches(unmatched).any():
                    continue
            disputed = strong if disputed is None else (strong | disputed)
            # Weaker aligned differences near the boundary preserve more
            # texture for verification. Strong evidence still starts holds.
            near = np.lib.stride_tricks.sliding_window_view(np.pad(disputed,2),(5,5)).any(axis=(-2,-1))
            patch = disputed | (near & common & ahead & (residual>12))
            survey = copy(self)
            survey.reference, survey.required, survey.protected = reference, patch, None
            if survey.shadow(center,side,start,stop,surveyed=True):
                self.candidate_region = survey.candidate_region
                return "shadow"
        return "unverified"

    @staticmethod
    def patches(changed):
        """Return changed cells supported by at least 29 votes in an 8 x 12 cm patch."""
        sums = np.pad(changed,((1,0),(1,0))).cumsum(0).cumsum(1)
        counts = sums[6:,8:]-sums[:-6,8:]-sums[6:,:-8]+sums[:-6,:-8]
        good = counts>=29
        if not good.any():
            return np.zeros_like(changed)
        # A cell belongs to every window whose top left is up to 5 rows
        # above and 7 columns to its left. Sum those votes in one pass.
        sums = np.pad(good,((6,5),(8,7))).cumsum(0).cumsum(1)
        support = sums[6:,8:]-sums[:-6,8:]-sums[6:,:-8]+sums[:-6,:-8]
        return changed & (support>0)

    def stereo_clear(self, frame, side, start, stop):
        """Check the first route and every extension before committing a step."""
        self.checked = None
        if frame is None or side is None:
            return False
        ahead = self.route_rows(start,stop)[:,None]
        common = frame.visible & side.visible
        if common.sum()<200:
            return False
        gain = np.median((frame.rgb[common].sum(axis=1)+12)/(side.rgb[common].sum(axis=1)+12))
        residual = frame.rgb-side.rgb*gain
        mismatch = np.abs(residual).mean(axis=2)>18*min(gain,1.)
        # A discrepancy beyond today's stop can enter the next route.
        # Keep it out of the background even during a long monocular walk.
        self.disputed |= self.patches(common & mismatch)
        if self.reference is None:
            # The top of an object projects farther along the floor than
            # its base. With no earlier reference the base can look alike
            # to both eyes. Exclude the columns back to the edge of the
            # current route, without discarding trusted floor on the route.
            beyond = self.y[:,None]-.01 > max(start,stop)+.40+1e-6
            outside = self.disputed & beyond
            if outside.any():
                columns = np.logical_or.accumulate(outside[::-1],axis=0)[::-1]
                # The apparent footprint narrows toward the center eye.
                # Include the interval between the projected edge and
                # the aisle center, even if the target masks part of it.
                half = columns.shape[1]//2
                columns[:,:half] = np.logical_or.accumulate(columns[:,:half],axis=1)
                columns[:,half:] = np.logical_or.accumulate(columns[:,half:][:,::-1],axis=1)[:,::-1]
                self.untrusted |= columns & beyond
                # Save the nearest window of actual stereo evidence.
                # A shorter extension can reach the base before its top.
                first = np.flatnonzero(outside.any(axis=1))[0]
                self.front[first:first+6] |= outside[first:first+6]
        entering = self.reference is not None and (self.untrusted & ahead).any()
        check = ahead | self.front if entering else ahead
        changed = self.patches(common & check & mismatch)
        if changed.any():
            if self.start_required is None:
                self.start_required = changed
            else:
                self.start_required |= changed
            return False
        needed = self.disputed & check
        if self.reference is not None and self.start_required is not None and (needed & mismatch).any():
            # Once coherent disagreement has gone, a fine floor edge can
            # still straddle samples in the two eyes. Check a small complete
            # patch around those pixels before retiring an existing dispute.
            support = common & self.reference.visible
            windows = np.lib.stride_tricks.sliding_window_view
            complete = windows(np.pad(support,1),(3,3)).all(axis=(-1,-2))
            average = windows(np.pad(residual,((1,1),(1,1),(0,0))),(3,3),axis=(0,1)).mean(axis=(-1,-2))
            aligned = complete & (np.abs(average).mean(axis=2)<=8*min(gain,1.))
            mismatch &= ~(needed & aligned)
        unresolved = needed & (~common | mismatch)
        if unresolved.sum()>.10*needed.sum() or self.patches(unresolved).any():
            self.start_required = needed
            return False
        self.checked = (frame, common & ~mismatch & check)
        return True

    def changed(self, frame, start, stop):
        old = self.reference
        self.candidate_region = None
        self.protected = None
        if old is None or frame is None:
            return self.pending
        common = old.visible & frame.visible
        if np.count_nonzero(common)<48:
            return self.pending
        ahead = self.route_rows(start,stop)[:,None]
        # Estimate the overall exposure ratio from the shared floor. A local
        # disagreement should survive a global change in camera gain.
        gain = np.median((frame.rgb[common].sum(axis=1)+12)/(old.rgb[common].sum(axis=1)+12))
        residual = np.abs(frame.rgb-old.rgb*gain).mean(axis=2)
        change = common & (residual > 25*min(1.,gain))
        # Protect changes beyond the current stop too. A subsequent target
        # move can make those same cells part of the route.
        self.protected = self.patches(change)
        current = self.patches(change & ahead)
        if current.any():
            if self.required is None:
                self.required = current
            else:
                self.required |= current
            return True
        if self.pending:
            needed = self.required & ahead
            unresolved = needed & (~common | change)
            if unresolved.sum()>.25*needed.sum() or self.patches(unresolved).any():
                return True
        return False

    @staticmethod
    def lost_texture(inside, intensities):
        """Scan overlapping 6 x 8 cm windows for texture erased in either eye."""
        def total(grid):
            s = np.pad(grid,((1,0),(1,0))).cumsum(0).cumsum(1)
            return s[4:,6:]-s[:-4,6:]-s[4:,:-6]+s[:-4,:-6]
        count = total(inside)
        good = count>=20
        if not good.any():
            return False
        def variance(values):
            grid = np.zeros(inside.shape)
            grid[inside] = values
            n = count[good]
            return total(grid*grid)[good]/n-(total(grid)[good]/n)**2
        original = variance(intensities[0])
        for view in intensities[1:]:
            current = variance(view)
            # A nearly constant patch is suspicious even on a less
            # textured floor. Allow for JPEG noise in both measurements.
            if np.any(((original>=6**2) & (current<1.25**2)) |
                      ((original>=3**2) & (current<.55**2))):
                return True
        return False

    def shadow(self, frame, side, start, stop, *, surveyed=False, survey=None):
        """Require the old floor texture under the same darkening in two eyes."""
        return (self._shadow_matches(frame,side,start,stop,surveyed=surveyed,tinted=False)
                or self._shadow_matches(frame,side,start,stop,surveyed=surveyed,tinted=True,survey=survey))

    def shadow_left_view(self, frame, side, start, stop):
        """A previously textured floor patch needs a fresh view from this pose."""
        if self.verified_region is None or self.reference is None or not self.pending or frame is None or side is None:
            return False
        # A new change mask contains only cells still visible to the main
        # camera. Look back at the last accepted region to find the rest.
        earlier = self.reference.visible & self.verified_region & self.route_rows(start,stop)[:,None]
        missing = earlier & ~(frame.visible & side.visible)
        return np.count_nonzero(missing)>=29

    def reframed_coverage(self, frame, side, start, stop):
        """A wider lens must recover the disputed cells in both eyes."""
        if frame is None or side is None or not self.pending:
            return False
        needed = self.required & self.route_rows(start,stop)[:,None]
        return not np.any(needed & ~(frame.visible & side.visible))

    def surveyed_texture(self, atlas, eye, frame, side, start, stop):
        """Check the entire live dispute against the two closest complete scans."""
        if self.verified_region is None or not self.reframed_coverage(frame,side,start,stop):
            return False
        needed = self.required.copy()
        if self.protected is not None:
            needed |= self.protected
        needed &= self.route_rows(start,stop)[:,None]
        if not needed.any() or np.any(needed & ~(frame.visible & side.visible)):
            return False
        references = atlas.nearest(eye,required=needed)
        if len(references)!=2:
            return False
        check = copy(self)
        check.required,check.protected,check.verified_region = needed,None,None
        for reference in references:
            check.reference = reference
            if not check._shadow_matches(frame,side,start,stop,surveyed=True,tinted=True):
                return False
        return True

    def _shadow_matches(self, frame, side, start, stop, *, surveyed, tinted, survey=None):
        if not self.pending or self.reference is None or frame is None or side is None:
            return False
        old = self.reference
        ahead = self.route_rows(start,stop)[:,None]
        patch = self.required.copy()
        if self.protected is not None:
            patch |= self.protected
        patch &= ahead
        valid = old.visible & frame.visible & side.visible
        outside = ~patch & valid
        if outside.sum()<200:
            return False
        # A translating shadow exposes the old floor behind it. Only retire
        # cells seen back at their old brightness in BOTH registered eyes.
        # Keep the stored hold intact until a step can actually be taken.
        restored = valid.copy()
        for image in (frame,side):
            gain = np.median((image.rgb[outside].sum(axis=1)+12)/(old.rgb[outside].sum(axis=1)+12))
            restored &= np.abs(image.rgb-old.rgb*gain).mean(axis=2)<=12*min(gain,1.)
        patch &= ~restored
        inside = patch & valid
        # Only a previously verified region may shrink as it exits the
        # field of view. Never grow that region through successive overlaps.
        continuing = (self.verified_region is not None and
                      np.count_nonzero(inside & self.verified_region)>=.80*inside.sum())
        if inside.sum()<(29 if continuing else 80) or inside.sum()<.95*patch.sum():
            return False
        boundary_mix = surveyed or tinted
        if continuing and not boundary_mix:
            # Include dark threads of the earlier pattern even if they have
            # too little absolute contrast to trigger a new change on their
            # own. Only take cells currently observed by both eyes.
            inside |= self.verified_region & ahead & valid & ~restored
            outside &= ~inside
        if outside.sum()<200:
            return False
        original = old.rgb[inside]
        # Compare fine detail and coarser features. Both views must agree
        # with the old floor at the SAME scale. The raw color error below
        # remains mandatory even if spatial averaging improves correlation.
        i,j = np.nonzero(inside)
        intensities=[original.mean(axis=1)]
        ratios=[]
        edge_fractions=[]
        if boundary_mix:
            interior = np.lib.stride_tricks.sliding_window_view(np.pad(inside,1),(3,3)).all(axis=(-2,-1))[inside]
        for image in (frame,side):
            gain = np.median((image.rgb[outside].sum(axis=1)+12)/(old.rgb[outside].sum(axis=1)+12))
            corrected = image.rgb[inside]/gain
            if tinted:
                ratio = np.median((corrected+2)/(original+2),axis=0)
                if not (.23<ratio.min() and ratio.max()<.80 and .10<np.ptp(ratio)<.56):
                    return False
            else:
                relative = (corrected.sum(axis=1)+6)/(original.sum(axis=1)+6)
                ratio = np.median(relative)
                if not .25<ratio<.76:
                    return False
            ratios.append(ratio)
            expected = original*ratio
            residual = np.abs(corrected-expected).mean(axis=1)
            if boundary_mix:
                # At a sample straddling the boundary, the color must
                # still agree with a mix of lit and darkened map pixels.
                if tinted:
                    attenuation = original-expected
                    fraction = ((original-corrected)*attenuation).sum(1)/((attenuation**2).sum(1)+1)
                    mixture = original-attenuation*fraction[:,None]
                    on_boundary = (fraction>=-.05) & (fraction<=1.)
                else:
                    mixture = original*relative[:,None]
                    on_boundary = (relative>=ratio) & (relative<=1.05)
                mixture_error = np.abs(corrected-mixture).mean(axis=1)
                if tinted:
                    edge_fractions.append(np.where(mixture_error<=8,fraction,np.nan))
                blend = ~interior & on_boundary & (mixture_error<=8)
                residual[blend] = mixture_error[blend]
            if np.quantile(residual,.90)>12:
                return False
            if tinted:
                corrected = corrected/ratio * ratio.mean()
            intensities.append(corrected.mean(axis=1))
        if np.max(np.abs(ratios[0]-ratios[1]))>=.08:
            return False
        if self.lost_texture(inside,intensities):
            return False
        def matches(values, minimum_texture=9, minimum_correlation=.80):
            ref,left,right=values
            return (ref.std()>=minimum_texture and min(left.std(),right.std())>=3 and
                    np.min(np.corrcoef(values)[0,1:])>=minimum_correlation)
        # Near the edge of the field of view, a shrinking and previously
        # verified scan patch can retain less contrast without losing its
        # pattern. Demand stronger correlation before accepting that case.
        smaller_verified = boundary_mix and continuing and matches(intensities,6,.85)
        color_texture = tinted and matches(intensities,6,.90)
        if tinted:
            # Moving edges can stay in the accumulated dispute after the
            # shadow shifts. Count only fully shaded samples for correlation
            # where BOTH views support the fitted tint. Raw
            # residual and local texture checks above still cover the edge.
            left,right = edge_fractions
            # A coherent strip of parallax suggests height. Check this
            # before the correlation fallbacks can discard the edge.
            disagreement = np.zeros_like(inside)
            disagreement[inside] = np.abs(left-right)>.30
            for axis in (0,1):
                strips = np.lib.stride_tricks.sliding_window_view(disagreement,8,axis=axis)
                if np.any(strips.sum(axis=-1)>=6):
                    return False
            # Subpixel sampling can change the blend fraction between eyes.
            # Neither eye may be fully lit while its peer is fully shaded.
            blended = (~interior & (np.minimum(left,right)>=-.05) & (np.maximum(left,right)<=1.05)
                       & (np.minimum(left,right)<.90) & (np.abs(left-right)<=.50))
            solid = ~blended
            if not color_texture and solid.sum()>=max(80,.80*inside.sum()):
                color_texture = matches(np.asarray(intensities)[:,solid],6,.90)
        if not matches(intensities) and not smaller_verified and not color_texture:
            for size in (2,3):
                group=(i//size)*((inside.shape[1]+size-1)//size)+j//size
                counts=np.bincount(group)
                keep=counts>=(size*size)//2
                if keep.sum()>=12 and matches([np.bincount(group,v)[keep]/counts[keep] for v in intensities]):
                    break
            else:
                if not boundary_mix:
                    return False
                # At the boundary of a projected shadow, either eye can
                # mix lit pixels with shadow pixels. Check the contiguous
                # interior only after testing color and texture across the
                # entire patch for an opaque or differently lit insert.
                if (interior.sum()<max(80,.7*inside.sum())
                        or not matches(np.asarray(intensities)[:,interior],6,.90)):
                    if not tinted:
                        return False
                    # Dividing a mixed edge pixel by the smaller blue gain
                    # magnifies its brightness error. Use a deeper core
                    # for correlation, with a higher agreement threshold.
                    core = np.lib.stride_tricks.sliding_window_view(np.pad(inside,2),(5,5)).all(axis=(-2,-1))[inside]
                    if core.sum()<max(80,.60*inside.sum()) or not matches(np.asarray(intensities)[:,core],6,.95):
                        # Only texture correlation may use the calibrated map.
                        # Every live color, parallax and texture-loss veto above
                        # still applies before consulting either saved view.
                        if survey is None or not self.surveyed_texture(*survey,start,stop):
                            return False
        self.candidate_region = self.verified_region if continuing else inside
        return True

    def accept(self, frame, *, defer_from=None):
        self.start_required = None
        if self.checked is not None and self.checked[0] is frame:
            verified = self.checked[1]
            self.disputed &= ~verified
            self.deferred &= ~verified
            self.untrusted &= ~verified
            self.front &= ~verified
        self.checked = None
        if defer_from is not None:
            # Screen rays become invalid when the eye moves. Retain the
            # disputed world cells for any subsequent route extension.
            self.disputed[defer_from:] |= self.obstacles[defer_from:]
            self.deferred[defer_from:] |= self.obstacles[defer_from:]
        self.obstacles.fill(False)
        self.verified_region = self.candidate_region
        if self.reference is not None and self.deferred.any():
            # A raised surface projects beyond its physical footprint.
            # If depth fails on the shorter walk, keep the pre-obstruction
            # floor rather than learning that silhouette as clear ground.
            self.required = None
            return
        if frame is not None and (self.disputed.any() or self.untrusted.any()):
            # Edges and flat interiors of a raised surface may match at
            # isolated samples. Keep a margin around its stereo support.
            margin = np.lib.stride_tricks.sliding_window_view(
                np.pad(self.disputed | self.untrusted,((3,3),(5,5))),(7,11)).any(axis=(-2,-1))
            frame = FloorImage(frame.rgb, frame.visible & ~margin)
        if self.protected is not None and self.protected.any():
            # Keep the earlier image until the unexplained patch disappears.
            # A fixed reference also avoids accumulating gain-estimation drift.
            self.required = None
            return
        self.reference = frame
        self.required = None
