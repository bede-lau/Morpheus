"""Bridge physical execution to the pixel policy and collect its published frames."""
from dataclasses import asdict, replace
from hashlib import sha256
import struct
import zlib

import numpy as np

from . import discovery_backdrop
from .policy_interface import InvalidObservation
from .sensor_integrity import integrity_reason
from .vision_camera import HeadCamera, accumulate_backdrop, calibration, merge_backdrops
from .semantic_request import identity_parts
from .vision_perception import MAX_COAST, Tracker, WORK_VOLUMES
from .vision_policy import Blind, Observation


MAX_FRAMES = 48
MAX_BYTES = 3_000_000
EXPLORATION_FRAMES = 24


def _png(pixels):
    h,w = pixels.shape[:2]
    color, bits = (2,8) if pixels.ndim == 3 else (0,16)
    data = b"".join(b"\0"+row.tobytes() for row in pixels)

    def chunk(tag, body):
        return (struct.pack(">I",len(body))+tag+body
                +struct.pack(">I",zlib.crc32(tag+body)))

    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,bits,color,0,0,0))
            +chunk(b"IDAT",zlib.compress(data,1))+chunk(b"IEND",b""))


PREVIEW_DEPTH_COLORS = ((253,231,37),(94,201,98),(33,145,140),(59,82,139),(68,1,84))
PREVIEW_DEPTH_RANGE_MM = (250,1250)


def preview_images(frame):
    lo,hi = PREVIEW_DEPTH_RANGE_MM
    depth = frame.depth*1000.
    valid = np.isfinite(depth)&(depth>0.)
    palette = np.asarray(PREVIEW_DEPTH_COLORS)
    stops = np.linspace(lo,hi,len(palette))
    colored = np.stack([np.interp(np.where(valid,depth,lo),stops,ch) for ch in palette.T],axis=-1)
    pixels = np.rint(np.where(valid[...,None],colored,28.)).astype(np.uint8)
    return {"rgb":_png(frame.rgb),"depth":_png(pixels)},PREVIEW_DEPTH_RANGE_MM,PREVIEW_DEPTH_COLORS


class CameraRun:
    def __init__(self, model, labels, phase, hook, *, scene, publish=False, tracker=None, visuals=(),
                 recognition_sensor=None, initial_recognition=None, pose=None, backdrop=True, room=None):
        self.sensor = HeadCamera(model,kitchen=backdrop and scene in ("kitchen","manipulation"),
                                 manipulating=scene=="manipulation",visuals=visuals,pose=pose)
        # A calibrated scan brings its own backdrop, object colours and reach.
        scan_room = room if hasattr(room,"work_volume") else None
        if scan_room is not None:
            self.sensor = HeadCamera(model,visuals=(*visuals,*scan_room.visuals(model)),pose=pose,scan=scan_room.scan,
                                     manipulating=scene=="manipulation",work_volume=scan_room.work_volume)
        self.calibration = dict(calibration(pose=pose),work_volume=WORK_VOLUMES[scene] if scan_room is None else scan_room.work_volume)
        if scan_room is not None:
            self.calibration["palette"] = scan_room.palette
        self.tracker = Tracker(labels,self.calibration) if tracker is None else tracker(self.calibration)
        self.recognition_sensor = recognition_sensor
        self.initial_recognition = initial_recognition
        self._recognition_backdrop = None
        self.phase, self.hook, self.publish = phase, hook, publish
        self.current = None
        self.blind = None
        self.integrity_failed = False
        self.depth_lost = False
        self.fresh_approach = False
        self.watch_approach = False
        self.approach_lock_lost = False
        self.segment_index = None
        self.required = None
        self.dark = 0
        self.index = self.bytes = 0
        self.frames, self.images = [], {}
        self.stride = 8
        self.policy_audit = None
        self.stop_on_depth_loss = False
        self.require_registered_kitchen = False
        self.scan_failure = None
        self.guard = None           # called with each raw source frame before its pixels are cleaned
        self.frame_time = None

    def require(self, label):
        if label is not None and label!=self.required and self.tracker.estimates[label].state=="unseen":
            self.tracker.missing[label] = 0
        self.required = label

    def waiting(self):
        return (self.dark or self.required is not None
                and self.tracker.estimates[self.required].state=="unseen")

    def before_segment(self):
        if self.fresh_approach and self.required is not None:
            if self.tracker.estimates[self.required].state!="tracked":
                self.blind = "No fresh RGB-D lock at the approach waypoint."
                raise Blind(self.blind)

    def finish(self):
        if self.require_registered_kitchen:
            self.check_scan()
        if self.dark:
            self.blind = f"{self.required or self.tracker.labels[0]} lost for {self.dark} frames"
            raise Blind(self.blind)

    def _policy_pixels(self,actual):
        frame = actual if self.hook is None else self.hook(actual)
        if frame is None:
            frame = replace(actual,rgb=np.zeros_like(actual.rgb),depth=np.zeros_like(actual.depth))
        if self.guard is not None:
            self.guard(frame,actual)
        self.frame_time = frame.t
        if (frame.rgb.shape != actual.rgb.shape or frame.rgb.dtype != np.uint8
                or frame.depth.shape != actual.depth.shape or frame.depth.dtype != np.float32):
            raise ValueError("Frame hook must preserve calibrated array shapes and dtypes")
        depth = np.where(np.isfinite(frame.depth) & (frame.depth>=self.calibration["depth_min"])
                         & (frame.depth<=self.calibration["depth_max"]),frame.depth,0.)
        rgb = frame.rgb.copy()
        rgb.setflags(write=False)
        depth.setflags(write=False)
        return rgb,depth

    def _guarded_pixels(self,frame,actual,commands):
        try:
            return self._policy_pixels(frame)
        except InvalidObservation as exc:
            self._reject(str(exc),actual,commands,exc)

    def _look_closer(self, data, actual, commands, step):
        """A finer picture from the same place, for a request the first one did not settle. Returns a camera fault or None."""
        sensor = self.recognition_sensor.closer()
        # Every trial of a search starts from the identical scene, so its first closer picture is taken once.
        frame = sensor.first_frame if step==0 and self.initial_recognition is not None else None
        if frame is None:
            frame = sensor.capture(data,step=step,phase=self.phase)
            if step==0:
                sensor.first_frame = frame
        if self.require_registered_kitchen:
            self._require_backdrop(frame.backdrop,actual,commands)
        rgb,depth = self._guarded_pixels(frame,actual,commands)
        if not np.any(depth):
            return None         # the refusal from the first picture stands
        camera = dict(sensor.calibration,work_volume=self.calibration["work_volume"],pixel_scale=sensor.pixel_scale)
        reason = integrity_reason(rgb,depth,camera)
        if reason is None:
            self.tracker.look_closer(rgb,depth,camera)
        return reason

    def capture(self, data, commands, step):
        actual = self.sensor.capture(data,step=step,phase=self.phase)
        if self.policy_audit is not None:
            self.policy_audit["tracking_frames"] += 1
        if self.require_registered_kitchen:
            self._require_backdrop(actual.backdrop,actual,commands)
        rgb,depth = self._guarded_pixels(actual,actual,commands)
        if self.guard is not None:
            actual = replace(actual,t=float(self.frame_time))
        if self.policy_audit is not None and self.index==0:
            self.policy_audit["initial_image_sha256"] = self._image_digest(rgb,depth)
        # The detail sensor identifies semantic lifts, not palette-based discovery.
        semantic = self.recognition_sensor is not None
        reason = integrity_reason(rgb,depth,self.calibration) if semantic and np.any(depth) else None
        if (reason is None and semantic and self.tracker.selection is None
                and self.tracker.error is None and np.any(depth)):
            detail = self.initial_recognition(data,step,self.phase) if self.initial_recognition is not None else (
                self.recognition_sensor.capture(data,step=step,phase=self.phase))
            if detail.backdrop is not None:
                self._recognition_backdrop = accumulate_backdrop(self._recognition_backdrop,detail.backdrop)
            if self.require_registered_kitchen:
                self._require_backdrop(detail.backdrop,actual,commands)
            detail_rgb,detail_depth = self._guarded_pixels(detail,actual,commands)
            if self.policy_audit is not None:
                self.policy_audit.setdefault("recognition_image_sha256",self._image_digest(detail_rgb,detail_depth))
            if np.any(detail_depth):
                camera = dict(self.recognition_sensor.calibration,work_volume=self.calibration["work_volume"],
                              pixel_scale=self.recognition_sensor.pixel_scale)
                reason = integrity_reason(detail_rgb,detail_depth,camera)
                if reason is None:
                    self.tracker.recognize(detail_rgb,detail_depth,actual.t,camera)
                    if getattr(self.tracker,"looking_again",False):
                        reason = self._look_closer(data,actual,commands,step)
            else:
                rgb,depth = np.zeros_like(rgb),np.zeros_like(depth)
                rgb.setflags(write=False)
                depth.setflags(write=False)
        self.depth_lost = self.stop_on_depth_loss and not np.any(depth)
        if reason is not None or self.depth_lost:
            if reason is None:
                scene = "grasp transfer" if self.fresh_approach or self.watch_approach else "semantic manipulation"
                reason = f"RGB-D depth unavailable during {scene}."
            else:
                self.integrity_failed = True
            self._reject(reason,actual,commands)
        estimates = self.tracker.update(rgb,depth,actual.t)
        self.current = Observation(rgb,depth,self.calibration,tuple(commands[-6:]),estimates)
        self.index += 1
        dark = not np.any(depth)
        self.dark = self.dark+1 if dark else 0
        if (self.fresh_approach or self.watch_approach) and dark:
            self.blind = "RGB-D depth unavailable during grasp transfer."
        elif self.dark>MAX_COAST:
            self.blind = f"{self.required or self.tracker.labels[0]} lost for {self.dark} frames"
        elif self.required is not None:
            e = self.tracker.estimates[self.required]
            n = self.tracker.missing[self.required]
            if e.state=="lost" or e.state=="unseen" and n>=EXPLORATION_FRAMES:
                self.blind = f"{e.label} lost for {n} frames"
                self.approach_lock_lost = (self.watch_approach and self.segment_index==0
                                           and e.state=="lost" and not e.visible_px and not dark
                                           and self.required in self.tracker.first_seen)
        if self.publish and ((self.index-1)%self.stride==0 or self.blind):
            self.store(actual,estimates)
        if self.blind:
            raise Blind(self.blind)

    def check_scan(self):
        self._require_backdrop(discovery_backdrop.registered_status())

    def _require_backdrop(self, backdrop, actual=None, commands=()):
        if backdrop and backdrop.get("registered_kitchen"):
            return
        self.scan_failure = merge_backdrops([]) if backdrop is None else backdrop
        if self.scan_failure.get("status")=="registered_scan":
            self.scan_failure = dict(backdrop,status="uncomposited_scan",fallback=True,
                                     reason="The registered scan contributed no pixels to this camera exposure.")
        self._reject(self.scan_failure.get("reason") or "Registered kitchen camera backdrop was not verified.",
                     actual,commands)

    def _reject(self, reason, actual, commands, error=None):
        self.blind = reason
        source = actual if actual is not None else self.current
        if source is not None:
            rgb,depth = np.zeros_like(source.rgb),np.zeros_like(source.depth)
            rgb.setflags(write=False)
            depth.setflags(write=False)
            estimates = tuple(self.tracker.estimates.values())
            self.current = Observation(rgb,depth,self.calibration,tuple(commands[-6:]),estimates)
            if actual is not None:
                self.index += 1
                if self.publish:
                    self.store(actual,estimates)
        raise Blind(reason) if error is None else error

    @staticmethod
    def _image_digest(rgb,depth):
        digest = sha256(rgb.tobytes())
        digest.update(depth.astype("<f4",copy=False).tobytes())
        return digest.hexdigest()

    def store(self, frame, estimates):
        if len(self.frames)>=MAX_FRAMES:
            return
        rgb = _png(self.current.rgb)
        depth = _png(np.rint(self.current.depth*1000).astype(">u2"))
        size = len(rgb)+len(depth)
        if self.bytes+size>MAX_BYTES-12_000:
            return
        k = len(self.frames)
        self.images[k] = {"rgb":rgb,"depth":depth}
        self.frames.append(dict(k=k,t=frame.t,phase=self.phase,blind=self.blind is not None,
                                estimates=[asdict(e) for e in estimates]))
        self.bytes += size

    def backdrop_provenance(self):
        if self.scan_failure is not None:
            return dict(self.scan_failure,total_frames=self.scan_failure.get("total_frames",0),
                        composited_frames=self.scan_failure.get("composited_frames",0))
        primary = self.sensor.backdrop_provenance()
        if self._recognition_backdrop is None:
            return primary
        recognition = merge_backdrops([self._recognition_backdrop],sensor=True)
        return dict(merge_backdrops([primary,recognition]),tracking=primary,recognition=recognition)

    def payload(self):
        backdrop = self.backdrop_provenance()
        view = {k:v for k,v in self.calibration.items() if k not in ("work_volume","palette")}
        return dict(observation=dict(mode="camera",camera=view,backdrop=backdrop),camera_backdrop=backdrop,
                    camera=dict(frames=self.frames,stride=self.stride,stored=len(self.frames)),
                    perception=dict(blind=self.blind is not None,blind_reason=self.blind,
                                    max_coast_frames=MAX_COAST,first_seen_s=self.tracker.first_seen),
                    camera_images=self.images)


def manipulation_verdict(result, lift, replay_span):
    passed = bool(result["success"] and (not lift or (
        result["lift_hold"]+1e-9>=.56 and (not result["frames"] or replay_span(result["frames"])+1e-9>=.5))))
    return passed, float(result["score"])


def verify_lift_identity(result, query, fixtures, *, supports_request=None):
    if not result["success"]:
        return result
    requested,clause = identity_parts(query)
    categories = [identity_parts(item["category"])[0] for item in fixtures]
    exact = [index for index,category in enumerate(categories) if requested==category]
    matches = exact or [index for index,category in enumerate(categories)
                        if requested[-len(category):]==category]
    match = len(matches)==1 and result["evidence"]["selected_object"]==f"prop_{matches[0]}"
    if not match:
        result.update(success=False,failure_code="wrong_identity",
                      reason="Lifted object did not independently match one requested fixture.")
    elif clause or not exact:
        bare = fixtures[matches[0]]["category"]
        match = bool(supports_request is not None and supports_request(query,bare))
        result["evidence"]["request_verified"] = match
        if not match:
            result.update(success=False,failure_code="unsupported_description",
                          reason="Camera evidence did not independently support the full object description.")
    result["evidence"]["identity_verified"] = match
    return result
