"""Local, single-flight vision worker. Each ticket belongs to one issued camera pose."""
import asyncio
import base64
from dataclasses import dataclass, replace
from collections import OrderedDict, deque
from hashlib import sha256
from math import dist
import secrets
import time
import re
from aiohttp import web
import torch
import numpy as np

from .server import local_only
from .vision import (ASSETS, BlankFrame, CameraRun, Detector, Tracker, MAX_AGE, SIZE, DEPTH_SIZE, FLOOR_VIEW_FOV,
                     decode_color, decode_depth, foreground, inspect_views, layout, camera_standoff,
                     SideView, SIDE_OFFSETS, overlaps, registered_side_parts, registered_silhouette_points,
                     has_consistent_silhouettes, Observation, registered_target, report_observation)
from .plan import MAX_REQUEST
from .vision_language import assist_camera_task
from .vision_task import compile_camera_task, camera_target_ranges
from .kitchen import Kitchen
from .vision_match import (AMBIGUOUS_EXAMPLE, Example, TaskRecognition, EXAMPLE_LABEL, EXAMPLE_LABELS, SECOND_EXAMPLE_LABEL,
                           OTHER_LABEL, appearance_matches)

PREFIX = "/api/training/vision"

INSPECTION_OFFSETS = ((.08,0.),(-.08,0.),(.16,0.),(-.16,0.),(.24,0.),(-.24,0.),
                      (0.,.24),(.16,.24),(-.16,.24))
SUPPLEMENTAL_OFFSETS = (-.24,-.36,.24,.36)


@dataclass
class CameraInspection:
    poses: list[dict]
    candidate: Observation | None = None


def unique_example(observations, label):
    if any(o.label==AMBIGUOUS_EXAMPLE for o in observations):
        return None
    matches = [o for o in observations if o.label==label]
    return matches[0] if len(matches)==1 and matches[0].eligible else None


def same_inspected_object(approved, observed):
    return (observed is not None and approved.label==observed.label and
            np.linalg.norm(approved.xy-observed.xy)<=.12 and approved.feature@observed.feature>=.80)


def second_distance_candidate(observations, origin, views, depth, pose):
    """Find one distinct view along the same aisle, with the first position empty."""
    if not observations or any(np.linalg.norm(o.xy-origin)<=.12 for o in observations):
        return None
    nearby = [i for i,o in enumerate(observations) if abs(o.xy[0]-origin[0])<=.12
              and .20 <= abs(o.xy[1]-origin[1]) <= 1.04]
    if len(nearby)!=1:
        return None
    parts = registered_side_parts(observations,views)
    if parts is None:
        return None
    i = nearby[0]
    candidate = observations[i]
    if not has_consistent_silhouettes(candidate,parts[i],(depth,*(view.depth for view in views)),pose):
        return None
    return candidate


def recovery_candidate(example, tracker, observations, views, depth, pose):
    if len(observations)!=1:
        return None
    candidate = observations[0]
    if (candidate.label!=OTHER_LABEL or candidate.appearance is None or
            not example.supports_recovery(tracker.last_appearance,candidate.appearance)):
        return None
    parts = registered_side_parts(observations,views)
    if not parts or not has_consistent_silhouettes(candidate,parts[0],(depth,*(view.depth for view in views)),pose):
        return None
    return candidate


def distinct_examples(first, second):
    return (np.linalg.norm(first.xy-second.xy) >= .24 and not overlaps(first.box,second.box)
            and not appearance_matches(first.appearance.compare(second.appearance)))


def registered_teaching_choices(observations, views, depth, pose, *, require_pair=True):
    parts = registered_side_parts(observations,views)
    if parts is None:
        return []
    depths = (depth,*(view.depth for view in views))
    visible = []
    for obs, sides in zip(observations,parts,strict=True):
        if obs.appearance is None or not obs.appearance.usable:
            continue
        points = registered_silhouette_points(obs,sides,depths,pose)
        if not points:
            continue
        if all(len(cloud)>=24 for cloud in points):
            samples = np.concatenate(points)
            plane = np.asarray(layout()["plane"])
            heights = samples[:,2]-samples[:,:2]@plane[:2]-plane[2]
            profile = tuple(np.quantile(heights,[.80,.90,.98]))
            obs = replace(obs,appearance=replace(obs.appearance,depth_heights=profile))
        visible.append(obs)
    if require_pair:
        visible = [o for o in visible if any(distinct_examples(o,p) for p in visible if p is not o)]
    return sorted(visible,key=lambda o:o.box[0])


def deferred_teaching_choices(visible, example, last, previous):
    """Follow evidence of the first object only to exclude it from a second lesson."""
    reserved, choices = [], []
    for obs in visible:
        same = example.may_be_same_object(obs.appearance,last)
        if not same and previous is not None:
            xy, appearance = previous
            same = np.linalg.norm(obs.xy-xy)<=.12 and appearance.compare(obs.appearance)[0]>=.80
        if same:
            reserved.append(obs)
        elif abs(obs.xy[0]-2.02)<=.22:
            choices.append(obs)
    if len(reserved)==1:
        previous = (reserved[0].xy, reserved[0].appearance)
    return choices, previous


def unambiguous_teaching_choices(candidates, registered, observed):
    """A selectable object needs a distinct appearance from its visible peers."""
    # Registration preserves the original box object. An unregistered RGB
    # proposal can veto a similar choice, without becoming a choice itself.
    peers = {id(o.box):o for o in observed if o.appearance is not None and o.appearance.usable}
    peers.update((id(o.box),o) for o in registered)
    distinct = []
    for candidate in candidates:
        example = Example(candidate.appearance)
        if not any(peer is not candidate and example.may_be_same_object(peer.appearance,None) for peer in peers.values()):
            distinct.append(candidate)
    return distinct


class FrameHistory:
    """Keep bounded hashes, luminance summaries and four recent sets of range tiles."""

    def __init__(self, capacity=256):
        self.capacity = capacity
        self.seen = OrderedDict()
        self.recent = deque(maxlen=min(capacity, 4))
        self.ranges = deque(maxlen=self.recent.maxlen)
        self.supplemental_hashes = OrderedDict()
        self.supplemental_ranges = deque(maxlen=self.recent.maxlen)
        self.stale_channel = None

    def clear(self):
        self.seen.clear()
        self.recent.clear()
        self.ranges.clear()
        self.supplemental_hashes.clear()
        self.supplemental_ranges.clear()
        self.stale_channel = None

    @staticmethod
    def signature(color):
        # JPEG mostly preserves the mean luminance of each 8 x 8 block.
        # Use signed differences so changes near black cannot wrap around.
        if getattr(color, "size", None) == (SIZE, SIZE):
            return np.asarray(color.convert("L").reduce(8), dtype=np.int16)
        return None

    @staticmethod
    def near_repeat(previous, current):
        diff = np.abs(current-previous)
        if np.count_nonzero(diff>2) <= 1:
            return True
        # One isolated outlier is not independent evidence of camera motion.
        # Require at least four high-change blocks or a coherent edge shift.
        if np.count_nonzero(diff>6)>=4:
            return False
        # Real subpixel motion changes edges more than flat regions. Compare
        # block residuals with the previous view's local contrast. Extreme
        # values are biased by clipping when sensor noise is added.
        midtones = (previous>14) & (previous<241)
        gradient = np.zeros_like(previous)
        gradient[:, :-1] = np.abs(np.diff(previous, axis=1))
        gradient[:-1] = np.maximum(gradient[:-1], np.abs(np.diff(previous, axis=0)))
        delta = np.minimum(diff[midtones],6).astype(np.float32)
        edge = gradient[midtones].astype(np.float32)
        if not delta.size:
            return True
        delta -= delta.mean()
        edge -= edge.mean()
        scale = np.linalg.norm(delta)*np.linalg.norm(edge)
        return bool(np.dot(delta,edge) <= .12*scale)

    @staticmethod
    def range_tiles(depth):
        """Keep invalid samples out of the signed range comparison."""
        if getattr(depth,"shape",None)!=(DEPTH_SIZE,DEPTH_SIZE):
            return None
        z = np.where((depth>=100)&(depth<=5000),depth,0).astype(np.int16)
        n = DEPTH_SIZE//16
        # Group 4 x 4 neighbouring rays inside each 16 x 16 tile.
        return z.reshape(n,4,4,n,4,4).transpose(0,3,1,4,2,5).reshape(n*n,16,16)

    @staticmethod
    def range_repeat(previous, current, *, tilted=False):
        """Test whether changes have spatial structure beyond independent jitter."""
        if previous is None or current is None:
            return False
        valid = (previous!=0)&(current!=0)
        rays = valid.sum(axis=2,dtype=np.int32)
        count = rays.sum(axis=1,dtype=np.int32)
        keep = count>=128
        if np.count_nonzero(keep)<48:
            # Sparse and missing measurements have separate depth vetoes.
            return False
        # Cap isolated spikes and remove offsets shared across the sensor.
        raw = current-previous
        if tilted:
            # A downward tilt can shorten almost every floor ray by more
            # than 40 mm. Clipping first erases all of the depth gradient.
            # Recenter only large, dispersed changes. A bias alone cannot
            # qualify, and the same spatial coherence test still applies.
            low,median,high = np.percentile(raw[valid],(25,50,75))
            if abs(median)>120:
                if high-low<=120:
                    return True
                raw = raw-round(median)
        delta = np.clip(raw,-40,40)
        delta *= valid
        fine = delta.sum(axis=2,dtype=np.int32)[keep]
        coarse = fine.sum(axis=1)
        n = count[keep]
        mean = coarse.sum()/n.sum()
        # Neighbouring rays can share a range error. Compare the variance
        # of 4 x 4 means with 16 x 16 means, weighted by the usable rays.
        # This ratio stays near one for independent errors per small block.
        k = rays[keep]
        fine_energy = ((fine-mean*k)**2/np.maximum(k,1)).sum()/np.count_nonzero(k)
        coarse_energy = np.mean((coarse-mean*n)**2/n)
        if coarse_energy > 1.4**2 * max(4.,fine_energy):
            return False
        # A small optical shift can move several depth boundaries even if
        # floor changes are buried in noise. Require spatially separate
        # edges, with a nearby surface accounting for each new distance.
        moved = valid & (np.abs(current-previous)>120)
        if np.count_nonzero(moved.any(axis=(1,2)))<6:
            return True
        def image(tiles):
            n = DEPTH_SIZE//16
            return tiles.reshape(n,n,4,4,4,4).transpose(0,2,4,1,3,5).reshape(DEPTH_SIZE,DEPTH_SIZE)
        y,x = np.nonzero(image(moved))
        new = image(current)[y,x]
        prior = np.pad(image(previous),1)
        matched = np.zeros(len(new),bool)
        for i,j in ((0,1),(2,1),(1,0),(1,2)):
            neighbour = prior[y+i,x+j]
            matched |= (neighbour>0)&(np.abs(new-neighbour)<60)
        tiles = (y//16)*(DEPTH_SIZE//16)+x//16
        return np.unique(tiles[matched]).size<6

    def next_projection(self, pose):
        """Keep a submillimetre gait step distinguishable from a compressed still."""
        # Four summaries, five calibrated zoom settings. Never accept a
        # suspect image to resolve a tie. Change the NEXT requested view.
        used = {view[-1] for _, view in self.recent
                if len(view[0]) == 3 and dist(pose["eye"],view[0]) < .002}
        if pose["fov"] not in used:
            return pose
        if pose.get("rear"):
            available = (92.,91.65,92.35,91.30,92.70)
        else:
            base = FLOOR_VIEW_FOV if pose.get("floorView") else 70.
            available = (base,base-.12,base+.12,base-.24,base+.24)
        fov = next(f for f in available if f not in used)
        return dict(pose, fov=fov)

    def repeated(self, pose, color, depth, sides):
        # An unmoving eye can legitimately render identical frames while
        # waiting for a selection or rechecking an obstruction.
        self.stale_channel = None
        view = tuple(tuple(pose.get(k, ())) for k in ("eye","look","right")) + (pose.get("fov"),)
        ranges = (depth,*sides)
        names = ("center","left","right")
        channels = (("rgb",color.tobytes()),*zip(names,ranges))
        fingerprints = [(key,sha256(image).digest()) for key,image in channels]
        stale = [key for key in fingerprints if key in self.seen and self.seen[key]!=view]
        if stale:
            # Never rebind an old frame to the stopped pose. Replaying a
            # loop must not age it out of the history or authorize a review.
            self.stale_channel = stale[0][0]
            for key in stale:
                self.seen.move_to_end(key)
            return True
        summary = self.signature(color)
        if summary is not None:
            for previous, other in self.recent:
                if other != view and self.near_repeat(previous, summary):
                    self.stale_channel = "rgb"
                    return True
        ranges = tuple(self.range_tiles(d) for d in ranges)
        for older, other in self.ranges:
            if other==view:
                continue
            tilted = (len(view[1])==len(other[1])==3 and abs(view[1][2]-other[1][2])>.20
                      and abs(view[-1]-other[-1])>25)
            for name, prior, current in zip(names,older,ranges):
                if self.range_repeat(prior,current,tilted=tilted):
                    self.stale_channel = name
                    return True
        # A rejected channel must never evict the evidence from another.
        if summary is not None:
            self.recent.append((summary, view))
        self.ranges.append((ranges,view))
        for key in fingerprints:
            self.seen[key] = view
            self.seen.move_to_end(key)
        while len(self.seen)>self.capacity:
            self.seen.popitem(last=False)
        return False

    def fresh_supplemental(self, pose, depth):
        """Supplemental depth cannot reuse a normal channel or an earlier angle."""
        if not np.any((depth>=100)&(depth<=5000)):
            return False
        digest = sha256(depth).digest()
        if digest in self.supplemental_hashes or any((channel,digest) in self.seen for channel in ("center","left","right")):
            return False
        view = tuple(tuple(pose[k]) for k in ("eye","look","right"))+(pose["fov"],)
        ranges = self.range_tiles(depth)
        if any(self.range_repeat(previous,ranges) for channels,_ in self.ranges for previous in channels):
            return False
        if any(other!=view and self.range_repeat(previous,ranges) for previous,other in self.supplemental_ranges):
            return False
        self.supplemental_hashes[digest] = None
        self.supplemental_ranges.append((ranges,view))
        if len(self.supplemental_hashes)>self.capacity:
            self.supplemental_hashes.popitem(last=False)
        return True


def app():
    service = web.Application(middlewares=[local_only], client_max_size=760_000)
    from .crossing_api import register
    register(service,PREFIX)
    lock = asyncio.Lock()
    language_lock = asyncio.Lock()
    detector = run = prompts = ticket = None
    issued = 0.
    candidates = []
    expiry = None
    phase = None
    lesson = None
    examples = {}
    deferred_second = False
    preceding_view = None
    choice_deadline = 0.
    pending_recovery = None
    alternate = None
    inspected_consent = None
    side_count = 0
    color_offset = None
    supplemental_offset = None
    supplemental_needed = False
    supplemental_eligible = False
    history = FrameHistory()
    auxiliary = FrameHistory()

    def expire(expected):
        nonlocal run,prompts,ticket,pending_recovery,preceding_view,alternate,inspected_consent
        if ticket==expected and not lock.locked():
            run=prompts=ticket=None
            examples.clear()
            pending_recovery=None
            preceding_view=None
            alternate=inspected_consent=None
            history.clear()
            auxiliary.clear()
            candidates.clear()

    def can_defer_second():
        return (phase=="scanning" and len(examples)>1 and not deferred_second
                and examples[SECOND_EXAMPLE_LABEL].reference is None and run.tracker.query!=SECOND_EXAMPLE_LABEL)

    def can_inspect():
        if phase or not examples or alternate is not None or inspected_consent is not None:
            return False
        tracker = run.tracker
        return (tracker.query in examples and examples[tracker.query].reference is not None
                and run.state in ("lost","separate","occluded","unverified","blocked")
                and tracker.anchor is not None and tracker.last_position is not None
                and not (run.rear or run.target_handoff or run.operator_paused or run.clearance_pose is not None
                         or tracker.selection is not None or tracker.position_exchange
                         or tracker.lookalike_positions or tracker.lookalike_gap_sites))

    def response(inspection=None, *, inspection_notice=None):
        nonlocal ticket, issued, expiry, side_count, color_offset
        nonlocal supplemental_offset, supplemental_needed, supplemental_eligible
        ticket = secrets.token_hex(16)
        issued = time.monotonic()
        if expiry is not None:
            expiry.cancel()
        expiry=asyncio.get_running_loop().call_later(60,expire,ticket)
        body=run.result()
        if can_inspect():
            body["canInspect"] = True
        if alternate is not None:
            body.update(pose=alternate.poses[0],state="inspecting",detection=None,detections=[],
                        sideOffsets=list(SIDE_OFFSETS),colorOffset=None)
            if alternate.candidate is not None:
                match = report_observation(alternate.candidate)
                body.update(state="review",alternateReview=True,detection=match,detections=[match])
        if inspected_consent is not None:
            body["inspectionPending"] = True
        if inspection_notice:
            body["inspectionNotice"] = inspection_notice
        supplemental_needed = (not phase and alternate is None and body.get("cameraDirection")!="rear"
                               and (body.get("inspectionObstacle") or supplemental_needed)
                               and body.get("state") not in ("tracking","passed") and run.floor.inspected.any())
        eligibility = getattr(run,"inspection_can_supplement",None)
        if eligibility is not None:
            supplemental_eligible = eligibility
        # An extra view is useful only while a current candidate's route is
        # being checked. Preserve unused views while finding or reviewing it.
        state = body.get("state")
        checking = supplemental_needed and (body.get("inspectionObstacle") or state=="confirming"
                   or state=="searching" and (inspected_consent is not None or run.tracker.approved is not None))
        if checking and supplemental_eligible:
            index = SUPPLEMENTAL_OFFSETS.index(supplemental_offset)+1 if supplemental_offset is not None else 0
            supplemental_offset = SUPPLEMENTAL_OFFSETS[index%len(SUPPLEMENTAL_OFFSETS)]
            body["sideOffsets"] = [*SIDE_OFFSETS,supplemental_offset]
        elif not supplemental_needed:
            supplemental_offset = None
            supplemental_eligible = False
        side_count=len(body.get("sideOffsets",[]))
        color_offset=body.get("colorOffset")
        if examples:
            body["views"] = sum(int(e.reference is not None)+int(e.alternate is not None) for e in examples.values())
            if phase:
                body.update(state="choosing" if candidates else "scanning" if phase=="deferred" else phase,
                            choices=[o.box for o in candidates])
            if len(examples)>1:
                body["teachingTarget"] = next((label for label,e in examples.items() if phase and e.reference is None),None)
                body["taughtObjects"] = len(examples)
                body["canDeferSecond"] = can_defer_second()
                body["secondDeferred"] = deferred_second
                body["deferredTeaching"] = phase in ("deferred","adjusting")
                if phase=="adjusting" and run.state=="selection_changed":
                    body["selectionChanged"] = True
        if inspection and phase in ("scanning","deferred") and not candidates:
            body["state"]=inspection
        if body.get("state")=="replayed":
            body["repeatedChannel"] = history.stale_channel
        return web.json_response(dict(ticket=ticket, **body))

    def taught_track(label):
        if run.tracker.query==label:
            return run.tracker
        return run.inactive_tracks[label]

    def task_request(data):
        if (not isinstance(data, dict) or set(data) != {"robot", "task"}
                or data["robot"] not in ("g1", "go2")):
            raise ValueError("Choose G1 or Go2 and enter one camera-guided task.")
        text = data["task"]
        if (not isinstance(text,str) or not text.strip() or len(text)>MAX_REQUEST
                or any(0xd800<=ord(c)<=0xdfff for c in text)):
            raise ValueError(f"Enter a task of up to {MAX_REQUEST} characters.")
        return data["robot"],text

    def bind_route(robot,task):
        ranges = camera_target_ranges(task,Kitchen(robot),camera_standoff(robot))
        return replace(task,target_ranges=tuple(ranges.items()))

    def compile_plan(robot,text):
        return bind_route(robot,compile_camera_task(text,camera_standoff(robot)))

    async def checked_task(data):
        robot,text = task_request(data)
        return await asyncio.to_thread(compile_plan,robot,text)

    def plan_response(task,reviewed_text=None):
        ranges = dict(task.target_ranges)
        result = dict(target=task.query, instructions=task.instructions, targetRange=ranges[task.query],
                      targets=ranges, stepTargets=task.step_targets)
        if reviewed_text is not None:
            result.update(runTask=reviewed_text, modelCalls=2)
        return web.json_response(result)

    async def plan(req):
        return plan_response(await checked_task(await req.json()))

    async def interpret(req):
        robot,text = task_request(await req.json())
        try:
            local = compile_camera_task(text,camera_standoff(robot))
        except ValueError:
            if language_lock.locked():
                raise ValueError("Another camera task is being interpreted. Wait for it to finish.")
            async with language_lock:
                task,reviewed_text = await asyncio.to_thread(assist_camera_task,robot,text,compile_plan)
            return plan_response(task,reviewed_text)
        return plan_response(await asyncio.to_thread(bind_route,robot,local))

    async def start(req):
        nonlocal detector, run, prompts, phase, lesson, examples, deferred_second, pending_recovery, preceding_view
        nonlocal alternate,inspected_consent,supplemental_offset,supplemental_needed,supplemental_eligible
        data = await req.json()
        if not isinstance(data, dict) or data.get("robot") not in ("g1", "go2"):
            raise ValueError("Choose G1 or Go2.")
        mode=data.get("mode")
        if "mode" in data and mode not in ("example","pair","distance"):
            raise ValueError("Choose a supported camera teaching mode.")
        task = None
        taught = ()
        if "task" in data:
            task = await checked_task({k:v for k,v in data.items() if k!="mode"})
            taught = tuple(label for label in EXAMPLE_LABELS if label in task.names)
            if taught:
                mode = mode or "example"
            elif mode is not None:
                raise ValueError('Use “selected object” in a task to teach an object by sight.')
        elif mode is not None and set(data)!={"robot","mode"}:
            raise ValueError("Choose an object from the robot camera without sending a label.")
        elif mode is not None:
            taught = (EXAMPLE_LABEL,)
        if len(taught)>1 and mode!="example":
            raise ValueError("Select both objects from one camera view before starting this task.")
        example = mode is not None
        query = task.query if task else EXAMPLE_LABEL if example else data.get("query")
        if not isinstance(query, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 -]{0,47}", query):
            raise ValueError("Enter a short object name.")
        if not example and query.strip().lower() in tuple(label.lower() for label in EXAMPLE_LABELS):
            raise ValueError('Use “Choose in camera” to select an object.')
        if lock.locked():
            raise ValueError("Camera busy. Try again in a moment.")
        async with lock:
            if not any((ASSETS/name/"model.safetensors").is_file() for name in ("owlv2","siglip2")):
                raise ValueError("Install the camera assets with python -m pipeline.training.prepare_vision.")
            if detector is None:
                detector = await asyncio.to_thread(Detector)
            if example and detector.matcher is None:
                raise ValueError("Install the SigLIP camera model to choose by sight.")
            names = task.names if task else () if example else (query.strip().lower(),)
            named = tuple(name for name in names if name not in EXAMPLE_LABELS)
            tokens = None
            if named:
                others = {"competitors":named[1:]} if len(named)>1 else {}
                tokens = await asyncio.to_thread(detector.prompts,named[0],**others)
            initial_query = task.query if task else EXAMPLE_LABEL if example else tokens[0][0]
            run = await asyncio.to_thread(CameraRun, data["robot"], initial_query,
                                          history.next_projection, **({"task": task} if task else {}))
            for label in taught:
                if initial_query!=label:
                    run.inactive_tracks[label] = Tracker(label)
            history.clear()
            auxiliary.clear()
            candidates.clear()
            lesson = mode if example else None
            pending_recovery = None
            alternate = inspected_consent = None
            supplemental_offset = None
            supplemental_needed = False
            supplemental_eligible = False
            phase = "scanning" if example else None
            prompts = tokens
            examples = {label:Example() for label in taught}
            deferred_second = False
            preceding_view = None
            return response()

    async def inspect(req):
        nonlocal alternate,pending_recovery
        data = await req.json()
        if (not isinstance(data,dict) or set(data)!={"ticket"} or lock.locked() or not ticket
                or data["ticket"]!=ticket or time.monotonic()-issued>60 or not can_inspect()):
            raise ValueError("Wait for a paused view of a taught target before checking another angle.")
        eye,right = (np.asarray(run.pose[k]) for k in ("eye","right"))
        alternate = CameraInspection([dict(run.pose,eye=(eye+x*right+[0.,0.,z]).tolist())
                                      for x,z in INSPECTION_OFFSETS])
        pending_recovery = None
        run.tracker.identity_uncertain = True
        run.tracker.veto()
        run.credit = 0.
        run.trial.hold.clear()
        return response()

    async def inspect_frame(data, deadline):
        nonlocal alternate
        if alternate.candidate is not None:
            raise ValueError("Finish reviewing this camera view first.")
        pose = alternate.poses[0]
        candidate = None
        surfaces = ()
        target_surfaces = ()
        if time.monotonic()<deadline:
            depth = decode_depth(base64.b64decode(data["depthMm"],validate=True))
            sides = [decode_depth(base64.b64decode(encoded,validate=True)) for encoded in data["sideDepthMm"]]
            try:
                color = await asyncio.to_thread(decode_color,base64.b64decode(data["jpeg"],validate=True))
            except BlankFrame:
                color = None
            if color is not None and not history.repeated(pose,color,depth,sides):
                plane = layout()["plane"]
                issue,views = await asyncio.to_thread(inspect_views,pose,plane,depth,sides,acquiring=False)
                if not issue:
                    center = foreground(pose,plane,depth).components()
                    surfaces = (*center,*(part for view in views for part in view.parts))
                    tracker = run.tracker
                    visual = examples[tracker.query] if len(examples)==1 else TaskRecognition(examples,tracker.query,None)
                    observations = await asyncio.to_thread(detector.infer_color,color,depth,pose,visual)
                    match = unique_example(observations,tracker.query)
                    if (match is not None and np.linalg.norm(match.xy-tracker.last_position)<=.45
                            and abs(match.xy[0]-2.02)<=.22 and tracker.anchor@match.feature>=.80):
                        target_surfaces = await asyncio.to_thread(registered_target,match,center,views,depth,pose)
                        if target_surfaces:
                            candidate = match
        if time.monotonic()>=deadline:
            alternate = None
            return response(inspection_notice="The inspection frame expired. Check another angle to try again.")
        for part in surfaces:
            if all(part is not target for target in target_surfaces):
                run.floor.remember_inspected_surface(part.xy)
        if candidate is not None:
            alternate.candidate = candidate
            return response()
        alternate.poses.pop(0)
        if alternate.poses:
            return response()
        alternate = None
        return response(inspection_notice="No clear angle found. Move anything in front of the target.")

    async def frame(req):
        nonlocal phase,choice_deadline,pending_recovery,preceding_view,inspected_consent
        data = await req.json()
        required={"ticket","jpeg","depthMm"}
        if color_offset is not None:
            required.add("sideJpeg")
        fields=required|{"sideDepthMm"} if side_count else required
        if (not isinstance(data, dict) or set(data)!=fields
                or not all(isinstance(data[k],str) for k in required)
                or (side_count and (not isinstance(data["sideDepthMm"],list)
                    or len(data["sideDepthMm"])!=side_count
                    or not all(isinstance(v,str) for v in data["sideDepthMm"])))):
            raise ValueError("Expected a ticket and synchronized color and depth images.")
        if lock.locked() or not ticket or data["ticket"] != ticket:
            raise ValueError("Camera frame expired. Restart tracking.")
        if phase in ("turning", "retry", "adjusting") or candidates:
            raise ValueError("Finish choosing the camera view first.")
        async with lock:
            before = time.monotonic()
            deadline = issued + MAX_AGE
            if before-issued > 60:
                raise ValueError("Camera disconnected. Restart tracking.")
            if alternate is not None:
                return await inspect_frame(data,deadline)
            obs = []
            depth = None
            inspection = None
            side_views = ()
            supplemental = None
            color = None
            blank = replayed = False
            ambiguous_teaching = False
            rear = getattr(run,"rear",False)
            if before < deadline:
                jpeg = base64.b64decode(data["jpeg"], validate=True)
                depth = decode_depth(base64.b64decode(data["depthMm"], validate=True))
                sides=[decode_depth(base64.b64decode(v,validate=True)) for v in data.get("sideDepthMm",())]
                extra_depth = sides.pop() if len(sides)>len(SIDE_OFFSETS) else None
                # Use exactly the pixels that the detector sees. JPEG metadata
                # such as changing camera timestamps must not mask a freeze.
                try:
                    color = await asyncio.to_thread(decode_color, jpeg)
                except BlankFrame:
                    blank = True
                else:
                    replayed = history.repeated(run.pose,color,depth,sides)
                if extra_depth is not None and not (blank or replayed):
                    eye,right = (np.asarray(run.pose[k]) for k in ("eye","right"))
                    extra_pose = dict(run.pose,eye=eye+supplemental_offset*right)
                    if history.fresh_supplemental(extra_pose,extra_depth):
                        parts = foreground(extra_pose,layout()["plane"],extra_depth).components()
                        supplemental = SideView(supplemental_offset,extra_depth,parts)
                if rear and side_count and not replayed:
                    side_views = tuple(SideView(offset,image,[]) for offset,image in zip(SIDE_OFFSETS,sides,strict=True))
                elif side_count and not replayed:
                    # A separate obstacle is a route question once we know
                    # the target. Keep strict identity checks for every new
                    # selection, suspected swap and human reapproval.
                    acquiring=(run.target is None or getattr(run,"target_handoff",False) or run.tracker.identity_uncertain or
                               run.tracker.merged or run.tracker.nearby or run.tracker.approved is not None)
                    inspection,side_views=await asyncio.to_thread(
                        inspect_views,run.pose,layout()["plane"],depth,sides,
                        acquiring=phase=="deferred" or acquiring and (run.clearance.clear(depth) or run.clearance_pose is not None))
                if not (blank or inspection or replayed):
                    if color_offset is not None:
                        view=next(v for v in side_views if v.offset==color_offset)
                        try:
                            image=await asyncio.to_thread(decode_color,base64.b64decode(data["sideJpeg"],validate=True))
                        except BlankFrame:
                            image=None
                        # An auxiliary image can support a floor check only.
                        # It must never replace the center image for identity.
                        if image is not None and image.tobytes()!=color.tobytes():
                            shifted=dict(run.pose,eye=np.asarray(run.pose["eye"])+view.offset*np.asarray(run.pose["right"]))
                            if not auxiliary.repeated(shifted,image,view.depth,[]):
                                view.color=np.asarray(image)
                    if not rear:
                        detector_prompts = prompts
                        if phase:
                            detector_prompts = examples[EXAMPLE_LABEL] if phase=="capturing" else Example()
                        elif examples:
                            active = run.tracker.query
                            measured = dict(examples)
                            if pending_recovery is not None and pending_recovery[0]==active:
                                measured[active] = pending_recovery[1]
                            detector_prompts = (measured[active] if active in measured and len(measured)==1 else
                                                TaskRecognition(measured,active,None if active in measured else prompts))
                        obs = await asyncio.to_thread(detector.infer_color,color,depth,run.pose,detector_prompts)
            age=time.monotonic()-issued
            if phase:
                candidates.clear()
                if 0<=age<=MAX_AGE and len(examples)>1:
                    eligible = await asyncio.to_thread(registered_teaching_choices,obs,side_views,depth,run.pose,
                                                       require_pair=not deferred_second)
                    updated_view = preceding_view
                    if phase=="deferred":
                        if preceding_view is not None and side_views and not (blank or replayed or inspection):
                            previous_xy = preceding_view[0]
                            occupied = any(np.linalg.norm(o.xy-previous_xy)<=.16 for o in obs)
                            if not occupied:
                                right = np.asarray(run.pose["right"])
                                ranges = [(run.pose,depth)]
                                ranges.extend((dict(run.pose,eye=np.asarray(run.pose["eye"])+v.offset*right),v.depth)
                                              for v in side_views)
                                if run.floor.sees_clear_patch(previous_xy,ranges):
                                    updated_view = None
                        draft, updated_view = deferred_teaching_choices(
                            eligible,examples[EXAMPLE_LABEL],taught_track(EXAMPLE_LABEL).last_appearance,
                            updated_view)
                        eligible = unambiguous_teaching_choices(draft,eligible,obs)
                        ambiguous_teaching = len(eligible)<len(draft)
                    if time.monotonic()<=deadline:
                        preceding_view = updated_view
                        if eligible:
                            candidates.extend(eligible)
                            choice_deadline = issued + 60.
                elif 0<=age<=MAX_AGE:
                    candidates.extend(sorted((o for o in obs if o.appearance is not None and o.appearance.usable),
                                             key=lambda o:o.box[0]))
                if phase == "capturing":
                    candidates.clear()
                    selected = None
                    if 0 <= age <= MAX_AGE:
                        estimate = taught_track(EXAMPLE_LABEL).estimate
                        if lesson == "distance":
                            selected = await asyncio.to_thread(second_distance_candidate,obs,estimate,side_views,depth,run.pose)
                        else:
                            nearby = [o for o in obs if np.linalg.norm(o.xy-estimate)<=.12]
                            selected = nearby[0] if len(nearby)==1 else None
                    if (selected is not None and selected.appearance is not None and
                            examples[EXAMPLE_LABEL].accepts_angle(selected.appearance) and time.monotonic() <= deadline):
                        candidates.append(selected)
                    else:
                        phase = "retry"
            else:
                await asyncio.to_thread(run.advance, obs, age, depth, blank=blank or replayed,
                                        side_views=side_views, color=np.asarray(color) if side_views else None,
                                        deadline=deadline, **({"supplemental":supplemental} if supplemental is not None else {}))
                if run.state!="stale" and 0 <= age <= MAX_AGE:
                    if replayed:
                        run.state="replayed"
                    elif inspection:
                        run.state=inspection
                        if inspection=="unverified" and not rear:
                            # Raw ranges still diagnose a floor calibration
                            # fault when stereo rejected the target geometry.
                            measured = tuple(SideView(offset,image,[]) for offset,image in zip(SIDE_OFFSETS,sides))
                            if run.route_range_below_floor(depth,measured,supplemental):
                                if time.monotonic() < deadline:
                                    run.hold_range_alignment()
                                else:
                                    run.discard_expired()
                if pending_recovery is not None:
                    label,learned = pending_recovery
                    if run.tracker.query!=label:
                        pending_recovery = None
                    elif run.state=="tracking" and run.tracker.locked:
                        examples[label] = learned
                        pending_recovery = None
                    elif run.state!="confirming" or run.tracker.approved is None:
                        pending_recovery = None
                        rejected = run.tracker.veto()
                        if run.state=="review":
                            run.state = rejected
                elif (run.state=="lost" and run.tracker.query in examples
                      and run.tracker.lost_sight
                      and getattr(run,"clearance_pose",None) is None and not (blank or replayed or inspection)
                      and time.monotonic()<deadline):
                    candidate = await asyncio.to_thread(recovery_candidate,examples[run.tracker.query],run.tracker,obs,side_views,depth,run.pose)
                    if candidate is not None and time.monotonic()<deadline and run.tracker.offer_recovery(candidate):
                        run.state = "review"
                        run.observed = run.tracker.review
                        run.visible = [run.tracker.review]
                if run.state=="selection_changed":
                    label = run.tracker.query
                    examples[label] = Example()
                    run.tracker = Tracker(label)
                    phase = "adjusting"
                    run.observed = None
                    run.visible = []
                elif (deferred_second and run.tracker.query==SECOND_EXAMPLE_LABEL
                        and examples[SECOND_EXAMPLE_LABEL].reference is None):
                    phase = "deferred"
                    prior = taught_track(EXAMPLE_LABEL)
                    if prior.last_position is not None and prior.last_appearance is not None:
                        preceding_view = (prior.last_position, prior.last_appearance)
                    run.observed = None
                    run.visible = []
            fault = "replayed" if replayed else inspection
            if phase=="deferred" and time.monotonic()>deadline:
                fault = "stale"
            elif ambiguous_teaching and not candidates:
                fault = "ambiguous"
            notice = None
            if inspected_consent is not None:
                approved,valid_until = inspected_consent
                canonical = unique_example(obs,approved.label)
                if (time.monotonic()>=min(deadline,valid_until) or run.state in ("stale","replayed")
                        or run.tracker.query!=approved.label or not same_inspected_object(approved,canonical)):
                    inspected_consent = None
                    notice = "The target changed or the camera paused. Review a fresh view to continue."
                elif run.state=="review" and not run.tracker.recovery_review:
                    if same_inspected_object(approved,run.tracker.review):
                        start,stop,_ = run.proposed_route(canonical.xy)
                        clear = run.inspection_route_clear(start,stop,depth,side_views,supplemental)
                        if time.monotonic()>=deadline:
                            run.discard_expired()
                            inspected_consent = None
                        elif time.monotonic()>=valid_until:
                            inspected_consent = None
                        elif clear:
                            run.tracker.confirm_identity()
                            run.state = "searching"
                            inspected_consent = None
                        else:
                            run.tracker.review = None
                            run.inspection_blocked = True
                            run.state = "unverified"
                    else:
                        inspected_consent = None
            if (supplemental_needed and run.state=="review" and run.tracker.review is not None
                    and time.monotonic()<deadline):
                # Recheck ordinary floor support at the live review position
                # so approval starts with current scheduling eligibility.
                start,stop,_ = run.proposed_route(run.tracker.review.xy)
                run.inspection_route_clear(start,stop,depth,side_views)
            return response(fault,inspection_notice=notice)

    async def choose(req):
        nonlocal phase,preceding_view
        data=await req.json()
        if (not isinstance(data,dict) or set(data)!={"ticket","index"}
                or type(data["index"]) is not int):
            raise ValueError("Select a highlighted object in this camera view.")
        if (lock.locked() or not ticket or data["ticket"]!=ticket or time.monotonic()-issued>60
                or (len(examples)>1 and time.monotonic()>choice_deadline)
                or not 0<=data["index"]<len(candidates)):
            raise ValueError("That view expired. Choose the object again.")
        # The paused view supplies only a reference. A fresh two-frame lock is
        # required to set a destination, even if the user took time to choose.
        selected=candidates[data["index"]]
        if phase == "capturing":
            examples[EXAMPLE_LABEL] = examples[EXAMPLE_LABEL].with_angle(selected.appearance)
            phase = None
        else:
            label = next(name for name,e in examples.items() if e.reference is None)
            examples[label] = Example(selected.appearance)
            track = taught_track(label)
            track.anchor = selected.feature.copy()
            track.estimate = selected.xy.copy()
            if phase=="deferred":
                track.selection = selected
            if not deferred_second and any(e.reference is None for e in examples.values()):
                candidates[:] = [o for o in candidates if o is not selected and distinct_examples(selected,o)]
                return response()
            phase = "turning" if lesson in ("pair","distance") else None
            preceding_view = None
        candidates.clear()
        return response()

    async def defer(req):
        nonlocal deferred_second,phase
        data = await req.json()
        if (not isinstance(data,dict) or set(data)!={"ticket"} or lock.locked() or not ticket
                or data["ticket"]!=ticket or time.monotonic()-issued>60 or not can_defer_second()):
            raise ValueError("The second object can only be deferred during initial teaching.")
        deferred_second = True
        candidates.clear()
        if examples[EXAMPLE_LABEL].reference is not None:
            phase = None
        return response()

    async def rescan(req):
        nonlocal phase
        data = await req.json()
        if (not isinstance(data,dict) or set(data)!={"ticket"} or lock.locked() or not ticket
                or data["ticket"]!=ticket or time.monotonic()-issued>60
                or (phase!="adjusting" and not (phase=="deferred" and candidates))):
            raise ValueError("Request another view while selecting the second object.")
        candidates.clear()
        phase = "deferred" if phase=="adjusting" else "adjusting"
        if run.state=="selection_changed":
            run.state = "searching"
        return response()

    async def angle(req):
        nonlocal phase
        data = await req.json()
        if (not isinstance(data, dict) or set(data) != {"ticket", "action"}
                or data["action"] not in ("capture", "skip", "adjust") or lock.locked()
                or not ticket or data["ticket"] != ticket or time.monotonic()-issued > 60
                or phase not in ("turning", "retry", "capturing")):
            raise ValueError("Choose a fresh second angle first.")
        candidates.clear()
        # Issue a new pose ticket after the user finishes adjusting the object.
        phase = {"capture":"capturing", "skip":None, "adjust":"turning"}[data["action"]]
        return response()

    async def finish_review(req, *, approve):
        nonlocal pending_recovery,alternate,inspected_consent
        data = await req.json()
        if (not isinstance(data, dict) or set(data) != {"ticket"} or lock.locked()
                or not ticket or data["ticket"] != ticket or time.monotonic()-issued > 60
                or phase or (alternate is None and run.state != "review")
                or (alternate is not None and alternate.candidate is None)):
            raise ValueError("Review a current camera match first.")
        if alternate is not None:
            if approve:
                inspected_consent = (alternate.candidate,time.monotonic()+12.)
            alternate = None
            run.state = "searching"
            return response()
        if approve:
            if run.tracker.query in examples and run.tracker.recovery_review:
                label = run.tracker.query
                pending_recovery = (label,examples[label].with_recovery(run.tracker.review.appearance))
            run.tracker.confirm_identity()
        else:
            # The person may spend longer than the sensor deadline comparing
            # images. Discard this candidate and issue a fresh, unapproved view.
            run.tracker.identity_uncertain = True
            run.tracker.veto()
        run.state = "searching"
        return response()

    async def resolve(req):
        return await finish_review(req,approve=True)

    async def dismiss(req):
        return await finish_review(req,approve=False)

    async def command(req):
        data = await req.json()
        if (not isinstance(data, dict) or set(data) != {"ticket", "text"}
                or not isinstance(data["text"], str) or not 1 <= len(data["text"]) <= 120
                or lock.locked() or not ticket or data["ticket"] != ticket or time.monotonic()-issued > 60
                or phase or alternate is not None or inspected_consent is not None or run.tracker.review is not None):
            raise ValueError("Wait for a current task view before sending a command.")
        run.command(data["text"])
        return response()

    async def asset(req):
        name = req.match_info["name"]
        if name not in ("WaterBottle", "Avocado", "Lantern", "ToyCar"):
            raise web.HTTPNotFound()
        return web.FileResponse(ASSETS / "vision-props" / (name+".glb"))

    async def room(req):
        return web.json_response(Kitchen("g1").info())

    service.router.add_post(PREFIX+"/plan", plan)
    service.router.add_post(PREFIX+"/interpret", interpret)
    service.router.add_post(PREFIX+"/start", start)
    service.router.add_post(PREFIX+"/frame", frame)
    service.router.add_post(PREFIX+"/command", command)
    service.router.add_post(PREFIX+"/choose",choose)
    service.router.add_post(PREFIX+"/defer",defer)
    service.router.add_post(PREFIX+"/rescan",rescan)
    service.router.add_post(PREFIX+"/inspect",inspect)
    service.router.add_post(PREFIX+"/angle",angle)
    service.router.add_post(PREFIX+"/resolve",resolve)
    service.router.add_post(PREFIX+"/dismiss",dismiss)
    service.router.add_get(PREFIX+"/asset/{name}", asset)
    service.router.add_get(PREFIX+"/room", room)
    return service


if __name__ == "__main__":
    torch.set_num_threads(1)
    web.run_app(app(), host="127.0.0.1", port=8099)
