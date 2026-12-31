"""Bounded keyframe processing independent of control and fast tracking."""

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import blake2b
from itertools import count

import numpy as np

from .room_inventory import RoomInventory
from .survey_worker import SurveyResult, SurveyWorker


class _LatestWrites:
    """Only one executor task and one replaceable payload, even under overload."""

    def __init__(self):
        self._lock = threading.Lock()
        self._busy = False
        self._pending = None

    def offer(self, pool, write, payload):
        ticket = Future()
        item = ticket, payload
        with self._lock:
            if not self._busy:
                pool.submit(self._drain, write, item)
                self._busy = True
                return ticket
            previous, self._pending = self._pending, item
        if previous is not None:
            # No executor will see the superseded ticket. Notify both its
            # callbacks and any concurrent.futures.wait callers outside the lock.
            previous[0].cancel()
            previous[0].set_running_or_notify_cancel()
        return ticket

    def _drain(self, write, item):
        while item is not None:
            ticket, payload = item
            if ticket.set_running_or_notify_cancel():
                try:
                    report = write(*payload)
                except BaseException as exc:  # noqa: BLE001 - forward to the caller's future
                    ticket.set_exception(exc)
                else:
                    ticket.set_result(report)
            payload.clear()
            with self._lock:
                item, self._pending = self._pending, None
                self._busy = item is not None


class RoomMapper:
    """One room and camera stream per context. Drop frames at capacity.

    Proposer is an optional RGB -> iterable of detections callable. Supply
    a dedicated encoder to score candidate names on a separate keyframe
    schedule. Guesses never become verified names or identity evidence.
    Setting preview_checkpoint saves one local RGB-D reference and historical
    measurements per room. Use a private location and a new room ID when the
    coordinate frame changes. Camera stamps must increase across restarts.
    Enable preview_history on every writing handle to keep last-seen anchors.
    """

    def __init__(
        self,
        path,
        room_id,
        *,
        proposer=None,
        vocabulary=None,
        packed=False,
        visual_memory=False,
        reproject=False,
        multiview=False,
        measure=False,
        steady=False,
        expand_depth=False,
        support_levels=False,
        relocate=False,
        clearance_m=None,
        check_height=False,
        match_height=False,
        follow_moves=False,
        region_survey=False,
        buffer_keyframe=False,
        latest_keyframe=False,
        geometry_preview=False,
        isolated_preview=False,
        preview_checkpoint=None,
        preview_revisit=False,
        preview_history=False,
        cell_landmarks=False,
        stationary_revisit=False,
    ):
        if type(stationary_revisit) is not bool or (
            stationary_revisit and not cell_landmarks
        ):
            raise ValueError("Stationary reinspection requires cell landmarks")
        self._stationary_revisit = stationary_revisit
        if type(cell_landmarks) is not bool or (
            cell_landmarks and preview_checkpoint is None
        ):
            raise ValueError(
                "Cell landmarks require a preview checkpoint and a boolean flag"
            )
        self._cell_landmarks = cell_landmarks
        if type(preview_history) is not bool or (
            preview_history and preview_checkpoint is None
        ):
            raise ValueError(
                "Preview history requires a preview checkpoint and a boolean flag"
            )
        self._keep_preview_history = preview_history
        self._preview_revisit = preview_revisit
        self._checkpoint = preview_checkpoint
        self._room_id = room_id
        self._submission = threading.local()
        if preview_revisit and preview_checkpoint is None:
            raise ValueError("A revisit requires a preview checkpoint")
        if preview_checkpoint is not None and not geometry_preview:
            raise ValueError("Preview checkpoint requires geometry_preview")
        if isolated_preview and not geometry_preview:
            raise ValueError("Isolated preview requires geometry_preview")
        if geometry_preview and not (latest_keyframe and follow_moves):
            raise ValueError(
                "Geometry preview requires latest_keyframe and follow_moves"
            )
        if region_survey and (not reproject or follow_moves):
            raise ValueError("Region survey requires reprojection without follow_moves")
        self._regions = region_survey
        if follow_moves and not relocate:
            raise ValueError("Following moves requires relocation")
        self._follow_moves = follow_moves
        self._sequence = count()
        if (check_height or match_height) and not relocate:
            raise ValueError("Height checks require relocation")
        if relocate and not support_levels:
            raise ValueError("Relocation requires support levels")
        self._relocate = relocate
        if support_levels and not (visual_memory and reproject):
            raise ValueError("Support levels require visual memory and reprojection")
        self._support_levels = support_levels
        self._expand_depth = expand_depth or support_levels
        if visual_memory and (packed or vocabulary is None):
            raise ValueError("Visual memory requires a vocabulary and isolated crops")
        self._visual = visual_memory
        if vocabulary is not None and len(vocabulary.labels) < 2:
            raise ValueError("Provide at least two competing terms")
        self.proposer = proposer
        self.vocabulary = vocabulary
        if packed and vocabulary is None:
            raise ValueError("Packed naming requires a vocabulary")
        self._packed = packed
        self._labels = None
        self._repeat = {}
        self._served = {}
        self._round = 0
        # Never queue an unbounded history of RGB-D frames behind a slow
        # writer. An optional single waiting frame absorbs short bursts.
        self._available = threading.BoundedSemaphore(2 if buffer_keyframe else 1)
        self._latest = _LatestWrites() if latest_keyframe else None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="room-map")
        self._prior = {}
        self._closed = False
        self._surface = self._writer = None
        try:
            self._room = self._pool.submit(
                RoomInventory,
                path,
                room_id,
                visual_encoder=vocabulary.encoder if visual_memory else None,
                reproject=reproject,
                multiview=multiview,
                measure=measure,
                steady=steady,
                clearance_m=clearance_m,
                check_height=check_height,
                match_height=match_height,
            ).result()
        except Exception:
            self._pool.shutdown()
            raise
        self._observer = self._preview = None
        self._preview_process = self._preview_pool = None
        try:
            if follow_moves or region_survey:
                self._observer = SurveyWorker(regions=region_survey)
            if geometry_preview:
                from .angle_survey import GeometryPreview

                if isolated_preview:
                    from .preview_process import PreviewProcess

                    self._preview_process = PreviewProcess(
                        checkpoint=preview_checkpoint,
                        room_id=room_id.strip(),
                        revisit=preview_revisit,
                        history=preview_history,
                    )
                    self._preview = self._preview_process
                elif preview_checkpoint is not None:
                    from .preview_memory import PersistentPreview

                    self._preview = PersistentPreview(
                        preview_checkpoint,
                        room_id.strip(),
                        revisit=preview_revisit,
                        history=preview_history,
                    )
                else:
                    self._preview = GeometryPreview()
                self._preview_queue = _LatestWrites()
                self._preview_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="room-preview"
                )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._pool.submit(self._room.close).result()
            finally:
                self._pool.shutdown()
                self._surface = None
                if self._observer is not None:
                    self._observer.close()
                if self._preview_pool is not None:
                    self._preview_pool.shutdown()
                if self._preview_process is not None:
                    self._preview_process.close()

    def preview_history(self):
        """Read the last committed preview sightings, separate from room IDs.

        Wait for job.preview.result() first to include a specific exposure.
        A historical anchor does not establish present visibility.
        """
        if self._closed:
            raise RuntimeError("Room mapper closed")
        if not self._keep_preview_history:
            return []
        return self._preview.history()

    def preview_inventory(self):
        """Read inspection identities, scoped to one durable room reference.

        These observations are separate from native IDs and trusted edits.
        Wait for the submitted job's preview to see its committed reading.
        """
        if self._closed:
            raise RuntimeError("Room mapper closed")
        if not self._keep_preview_history or not hasattr(self._preview, "inventory"):
            raise ValueError("A local checkpoint with preview history is required")
        return self._preview.inventory()

    def inspect_surfaces(self, job, *, capture_side):
        """Measure the latest retained keyframe from a second virtual camera.

        Wait for submit(..., retain_surface=True) to finish first. Call from
        the producer thread with a simulated capture callback. A different
        frame, room or revision cannot supply identity evidence for this job.
        """

        return self._surface_pass(job, capture_side, extra=False)["first"]

    def inspect_surface_sweep(self, job, *, capture_side):
        """Request up to two virtual views and reconcile fresh measurements.

        Use the combined list for current provisional evidence. Both raw
        lists are retained for auditing even when they disagree.
        """
        return self._surface_pass(job, capture_side, extra=True)

    def _surface_pass(self, job, capture_side, *, extra):
        def current():
            saved = self._surface
            if (
                saved is None
                or saved[0] is not job
                or self._room._memory._frame() != (saved[1], saved[2]["stamp"])
            ):
                raise ValueError("Expected the current retained mapping job")
            return saved

        if self._closed:
            raise RuntimeError("Room mapper closed")
        if (
            not isinstance(job, SurveyResult)
            or not job.done()
            or job.cancelled()
            or job.exception() is not None
        ):
            raise ValueError("Expected a completed mapping job")
        if threading.current_thread() is self._writer:
            raise RuntimeError("Request the side view outside the mapping worker")
        saved = self._pool.submit(current).result()
        _, revision, report, frame = saved
        from .preview_detail import _frame

        def verify():
            if self._closed or self._pool.submit(current).result() is not saved:
                raise ValueError("Room changed during inspection")

        first_frame = None

        def camera(pose):
            nonlocal first_frame
            first_frame = _frame(capture_side(pose), snapshot=True)
            return first_frame

        if not callable(capture_side):
            raise TypeError("Expected a simulated side-view callback")
        first = self._measure_pair(report, frame, capture_side=camera)
        verify()
        second = []
        combined = first
        if extra and first_frame is not None:
            from .return_survey import combine, measure, next_pose

            pose = next_pose(report, frame, first_frame, first)
            if pose is not None:
                verify()
                later = _frame(capture_side(pose.copy()), snapshot=True)
                if (
                    not np.array_equal(later["world_from_camera"], pose)
                    or later["stamp"] <= first_frame["stamp"]
                ):
                    raise ValueError("Expected the requested later survey exposure")
                second = measure(report, frame, later)
                combined = combine(first, second)
                verify()

        def provenance(rows):
            return [
                dict(claim, room=self._room_id, revision=revision) for claim in rows
            ]

        return {
            "first": provenance(first),
            "second": provenance(second),
            "combined": provenance(combined) if extra else [],
        }

    @staticmethod
    def _measure_pair(mapped, frame, *, capture_side):
        """Stateless camera geometry for a trusted snapshot or offline replay."""
        from copy import deepcopy

        from .angle_survey import AngleSurvey
        from .preview_detail import _frame
        from .return_survey import measure

        if not callable(capture_side):
            raise TypeError("Expected a simulated side-view callback")
        base = _frame(frame, snapshot=True)
        report = deepcopy(
            {key: mapped[key] for key in ("stamp", "detections", "objects")}
        )
        poses = AngleSurvey(report, base).poses(tilt=23)
        if not poses:
            return []
        requested = poses[1]
        side = _frame(capture_side(requested.copy()), snapshot=True)
        if not np.array_equal(side["world_from_camera"], requested):
            raise ValueError("Unexpected survey pose")
        return measure(report, base, side)

    def inspect_inventory(
        self, native, detail, *, capture_pair, moved_views=0, reconstruct=False
    ):
        """Map one registered pair and up to three revisits in a frozen simulation.

        Call from the sole producer after earlier jobs complete. On a restart,
        the preview may request a pair at a specific camera pose. Before each
        dispatch we reject an already superseded preview writer. This check
        does not reserve either database. The native and preview databases
        commit independently, so a concurrent write or later failure may leave
        one ahead of the other. Nothing here rolls back committed observations.
        Reopen after a checkpoint failure and resume beyond both saved stamps.
        Native reports and preview identities remain separate throughout.

        With moved_views enabled, request up to four additional registered pairs
        for provisional measurements of moved objects. Their detail exposures
        are never submitted to either writer. With reconstruct=True return a
        historical inspection cloud from the same sweep. Rebuilding the surface
        is an explicit offline operation, never part of normal recognition.
        """
        if self._closed:
            raise RuntimeError("Room mapper closed")
        if type(reconstruct) is not bool:
            raise ValueError("Expected boolean reconstruct option")
        if not self._keep_preview_history or not self._preview_revisit:
            raise ValueError(
                "Inventory inspection requires preview history and revisit"
            )
        if not callable(capture_pair):
            raise TypeError("Expected a simulated camera pair callback")
        if type(moved_views) is not int or not 0 <= moved_views <= 4:
            raise ValueError("Expected an integer moved_views from 0 to 4")
        if threading.current_thread() is self._writer:
            raise RuntimeError("Request inventory outside the mapping worker")
        from .preview_detail import _frame, return_captures

        pose = _frame(native, snapshot=False)["world_from_camera"]
        pairs = return_captures([(native, detail)], requested=pose)
        revision, latest = self._pool.submit(self._room._memory._frame).result()
        inventory = self.preview_inventory()
        if any(
            t is not None and pairs[0][0]["stamp"] <= t
            for t in (latest, inventory["stamp"])
        ):
            raise ValueError("Expected an increasing inventory stamp")
        mapped, previews = [], []

        def current(stamp):
            if self._closed:
                raise RuntimeError("Room mapper closed during inspection")
            snapshot = self.preview_inventory()
            if (
                snapshot["stamp"] != stamp
                or (snapshot["reference_digest"] is not None and not snapshot["live"])
                or self._pool.submit(self._room._memory._frame).result()
                != (revision + len(mapped), stamp)
            ):
                raise ValueError("Room changed during inventory inspection")
            return snapshot

        for index in range(4):
            low, high = pairs[-1]
            stamp = low["stamp"]
            self._preview.check_writer()
            job = self.submit(**low, preview_detail=high, check_detail_splits=True)
            job.result()
            mapped.append(job.mapped.result())
            report = job.preview.result()
            previews.append(report)
            if mapped[-1]["stamp"] != stamp or report["stamp"] != stamp:
                raise ValueError("Mismatched inventory observation stamp")
            inventory = current(stamp)
            if "inspection_pose" not in report:
                break
            if index == 3:
                raise ValueError("Exceeded inventory revisit budget")
            pose = np.array(report["inspection_pose"], dtype=float, copy=True)
            captured = capture_pair(pose.copy())
            pairs.extend(return_captures([captured], previous=pairs, requested=pose))
            # A camera mapping may defer acquiring its pixels until first read.
            current(stamp)
        result = {"mapped": mapped, "previews": previews, "inventory": inventory}

        def finish():
            if reconstruct:
                from .inspection_cloud import reconstruct as build_cloud

                result["reconstruction"] = None
                if inventory["reference_digest"] is not None:
                    result["reconstruction"] = build_cloud(
                        [high for _, high in pairs],
                        previews,
                        inventory,
                        sides=result.get("moved_inspections", ()),
                    )
                    current(stamp)
                    self._preview.check_writer()
            return result

        if not moved_views:
            return finish()
        if inventory["reference_digest"] is None:
            result["moved_inspections"] = []
            return finish()

        from .moved_inspection import inspect_moved

        def verify_current():
            current(stamp)
            self._preview.check_writer()

        def capture_side(pose):
            if len(pairs) - len(mapped) >= moved_views:
                raise ValueError("Exceeded moved inspection budget")
            verify_current()
            requested = np.array(pose, dtype=float, copy=True)
            captured = capture_pair(requested.copy())
            (side,) = return_captures([captured], previous=pairs, requested=requested)
            verify_current()
            pairs.append(side)
            return side[1]

        result["moved_inspections"] = inspect_moved(
            [high for _, high in pairs],
            previews,
            capture_side=capture_side,
            max_views=moved_views,
        )
        # The primary may have been superseded while measuring the final view.
        verify_current()
        return finish()

    def inspect_return(
        self,
        captures,
        *,
        capture_side=None,
        additional_angles=0,
        close_if_empty=False,
        link_returns=False,
    ):
        """Process three registered camera pairs serially on the producer thread.

        Supply (native, detail) pairs from a frozen simulation, optionally
        followed by a callback returning a pair at each requested side pose.
        Up to three extra views can target still-unmeasured translations.
        With close_if_empty, a failed sweep may request one closer primary
        and two side captures. Each requires a new timestamp.
        Use preview_detail.return_poses on the first native frame to plan
        lateral captures. Never call from a mapper worker or interleave submits.
        Each completed exposure is a normal map write. A failed side capture
        leaves earlier writes intact. Fresh dimensions stay provisional.
        With link_returns, the last primary can use a verified displacement
        from two detail views to corroborate an otherwise missing native ID.
        Existing enrollment, ambiguity and alias checks still apply.
        """
        if self._closed or self._preview is None:
            raise RuntimeError("Return inspection requires an open geometry preview")
        if type(link_returns) is not bool or (
            link_returns and self._checkpoint is None
        ):
            raise ValueError("Linking returns requires a persistent preview")
        if capture_side is not None and not callable(capture_side):
            raise ValueError("Expected a side capture callback")
        if (
            type(close_if_empty) is not bool
            or type(additional_angles) is not int
            or not 0 <= additional_angles <= 3
            or ((additional_angles or close_if_empty) and capture_side is None)
        ):
            raise ValueError(
                "Expected up to three extra angles with a side capture callback"
            )
        from .preview_detail import return_captures
        from .relocated_surfaces import close_pose, measure, next_pose
        from .revisit_geometry import propose_pose

        mapped = []

        def submit_pair(pair):
            native, detail = pair
            job = self.submit(
                **native,
                preview_detail=detail,
                check_detail_splits=True,
                **(
                    {"measurement_only": True}
                    if self._stationary_revisit and len(mapped) >= 3
                    else {}
                ),
            )
            # Drain both queues. Latest-frame replacement would invalidate
            # consecutive motion evidence, even if all native writes succeeded.
            job.result()
            mapped.append(job.mapped.result())
            return job.preview.result()

        pairs = return_captures(captures)
        if link_returns:
            from .registered_return import RegisteredReturn

            evidence = RegisteredReturn(
                self._checkpoint, self._room_id.strip(), pairs[0][0]["stamp"]
            )
            previews = [submit_pair(pair) for pair in pairs[:2]]
            # Private to this producer and this capture. The preview worker
            # never waits on a room write, so this dependency is one-way.
            self._submission.registration = (evidence, pairs, previews[-1])
            try:
                previews.append(submit_pair(pairs[-1]))
            finally:
                del self._submission.registration
        else:
            previews = [submit_pair(pair) for pair in pairs]
        result = {
            "mapped": mapped,
            "previews": previews,
            "side": None,
            "measurement": None,
            "additional_views": [],
            "close": None,
        }
        if capture_side is None:
            return result
        current = pairs[-1][1]
        pose = propose_pose(current)
        reference = previews[-1]["reference_stamp"]
        observations = []
        last = []
        for index in range(1 + additional_angles):
            if pose is None:
                break
            (side,) = return_captures(
                [capture_side(pose.copy())], previous=pairs + last, requested=pose
            )
            report = submit_pair(side)
            reading = None
            if reference is not None and reference < previews[-2]["stamp"]:
                reading = measure(
                    pairs[-2][1], previews[-2], current, previews[-1], side[1], report
                )
            event = {"side": report, "measurement": reading}
            if index:
                result["additional_views"].append(event)
            else:
                result.update(event)
            if reading is None:
                break
            observations.append(reading)
            last = [side]
            if index == additional_angles:
                break
            pose = next_pose(current, observations)

        if (
            not close_if_empty
            or not observations
            or any(
                "relocated_surface" in r for obs in observations for r in obs["regions"]
            )
        ):
            return result
        pose = close_pose(current, previews[-1])
        if pose is None:
            return result
        (close,) = return_captures(
            [capture_side(pose.copy())], previous=pairs + last, requested=pose
        )
        primary = submit_pair(close)
        result["close"] = {"primary": primary, "views": []}
        last = []
        for angle in (23, -23):
            pose = propose_pose(close[1], angle=angle)
            if pose is None:
                break
            (side,) = return_captures(
                [capture_side(pose.copy())],
                previous=pairs + [close] + last,
                requested=pose,
            )
            report = submit_pair(side)
            reading = measure(current, previews[-1], close[1], primary, side[1], report)
            result["close"]["views"].append({"side": report, "measurement": reading})
            last = [side]
        return result

    def submit(
        self,
        rgb,
        *,
        stamp,
        depth=None,
        intrinsics=None,
        world_from_camera=None,
        boxes=None,
        preview_detail=None,
        check_detail_splits=False,
        retain_surface=False,
        measurement_only=False,
    ):
        """Copy one keyframe or drop if full. Explicit xyxy boxes bypass detection.

        With expand_depth, search beyond the live boxes on the worker.
        Track IDs, guesses and simulator metadata cannot enter the gallery
        through this interface. With either survey, use job.mapped.result()
        for the committed report and job.result() for the later combined
        report. Neither operation is required to admit the next frame.

        With latest_keyframe, a single producer may replace an unstarted
        waiting frame at capacity. Check job.cancelled() before draining.
        A running write and its survey are never cancelled. Skipped sequence
        numbers break consecutive survey evidence as for an ordinary drop.
        Optional preview_detail supplies a simultaneous, higher-resolution
        registered RGB-D frame. Preview boxes use that exposure's pixels.
        During explicit inspections check_detail_splits can veto a fused
        native proposal. Accepted native boxes still use native pixels.
        With geometry_preview, job.preview is independently superseded. It
        may complete even if the corresponding write has been cancelled.
        Set retain_surface=True with follow_moves to keep a private snapshot
        for inspect_surfaces. A subsequent mapping job invalidates the snapshot.
        """
        if self._closed:
            raise RuntimeError("Room mapper closed")
        if type(measurement_only) is not bool or (
            measurement_only and not (self._stationary_revisit and check_detail_splits)
        ):
            raise ValueError(
                "Measurement-only views require a registered stationary inspection"
            )
        if type(retain_surface) is not bool or (
            retain_surface and not self._follow_moves
        ):
            raise ValueError(
                "A retained surface requires follow_moves and a boolean flag"
            )
        if type(check_detail_splits) is not bool or (
            check_detail_splits and preview_detail is None
        ):
            raise ValueError("Detail split checks require a registered detail exposure")
        if preview_detail is not None and self._preview is None:
            raise ValueError("Detail exposures require geometry_preview")
        if self._preview is not None and any(
            a is None for a in (depth, intrinsics, world_from_camera)
        ):
            raise ValueError("Geometry preview requires registered RGB-D")
        if self._regions and (
            (boxes is None and self.proposer is None)
            or depth is None
            or intrinsics is None
            or world_from_camera is None
        ):
            raise ValueError("Region survey requires registered RGB-D and proposals")
        sequence = next(self._sequence)
        if self._latest is None and not self._available.acquire(blocking=False):
            return None
        try:
            arrays = [
                None if a is None else np.array(a, copy=True)
                for a in (rgb, depth, intrinsics, world_from_camera)
            ]
            regions = None if boxes is None else tuple(tuple(b) for b in boxes)
            result = SurveyResult() if self._observer is not None else None
            if measurement_only:
                result._measurement_only = True
            if retain_surface:
                result._retain_surface = True
            payload = [stamp, *arrays, regions, sequence, result]
            if self._latest is not None:
                if self._preview is not None:
                    # Both workers read the same private snapshot. Neither
                    # sees the other's IDs, proposals or type predictions.
                    frame = {
                        "stamp": stamp,
                        "rgb": arrays[0],
                        "depth": arrays[1],
                        "intrinsics": arrays[2],
                        "world_from_camera": arrays[3],
                    }
                    if preview_detail is not None:
                        # Explicit inspection may veto a merged native region.
                        from .preview_detail import registered_detail

                        frame = registered_detail(frame, preview_detail)
                        if check_detail_splits:
                            payload.append(frame)
                            registration = getattr(
                                self._submission, "registration", None
                            )
                            if registration is not None:
                                payload.append(registration)
                    result.preview = self._preview_queue.offer(
                        self._preview_pool, self._preview, [sequence, frame]
                    )
                job = self._latest.offer(self._pool, self._map, payload)
                return result.attach(job) if result is not None else job
            job = self._pool.submit(self._run, payload)
        except Exception:
            if self._latest is None:
                self._available.release()
            raise

        def finished(future):
            # The executor keeps cancelled work items until the writer is
            # free. Release the image copies before reusing their slot.
            if future.cancelled():
                payload.clear()
                self._available.release()

        job.add_done_callback(finished)
        return result.attach(job) if result is not None else job

    def _run(self, payload):
        try:
            return self._map(*payload)
        finally:
            payload.clear()
            self._available.release()

    def _map(
        self,
        stamp,
        rgb,
        depth,
        k,
        pose,
        boxes,
        sequence,
        result,
        inspection_detail=None,
        registration=None,
    ):
        self._writer = threading.current_thread()
        self._surface = None
        if result is not None:
            # The underlying job has started, so cancellation can no longer win.
            result.set_running_or_notify_cancel()
        if boxes is not None:
            proposals = [{"box": b} for b in boxes]
        else:
            proposals = None if self.proposer is None else list(self.proposer(rgb))
        if self._support_levels and proposals is None:
            proposals = []
        patches = [] if self._follow_moves else None
        evidence = None
        if registration is not None:
            evidence, pairs, prior = registration
            evidence.observe(pairs, prior, result.preview.result())
        rows = self._room.ingest(
            rgb,
            stamp=stamp,
            depth=depth,
            intrinsics=k,
            world_from_camera=pose,
            proposals=proposals,
            recheck=self._prior,
            expand_depth=self._expand_depth
            and (boxes is not None or self._support_levels),
            support_levels=self._support_levels,
            relocate=self._relocate,
            _survey_patches=patches,
            _inspection_detail=inspection_detail,
            _registered_return=evidence,
            **({"_cell_landmarks": True} if self._cell_landmarks else {}),
            **(
                {
                    "_stationary_revisit": True,
                    "_measurement_only": getattr(result, "_measurement_only", False),
                }
                if self._stationary_revisit
                else {}
            ),
        )
        records = [
            {k: v for k, v in r.items() if k != "feature"}
            for r in self._room.snapshot()
        ]
        known = {r["id"] for r in records if r["name"]}
        detected = [
            {k: r[k] for k in ("id", "box", "partial", "position", "visible_span")}
            for r in rows
        ]
        if proposals is not None:
            for item, source in zip(detected[: len(proposals)], proposals, strict=True):
                if "query" in source:
                    item["detector_candidate"] = source["query"]
                    item["detector_score"] = float(source["score"])
            for item in detected[len(proposals) :]:
                item["depth_proposal"] = True
        candidates = [
            r
            for r in detected
            if r["id"] is not None and r["id"] not in known and not r["partial"]
        ]
        current = {}
        if self._visual:
            evidence = {r["id"]: r for r in rows if r["id"] is not None}
            for row, source in zip(detected, rows, strict=True):
                if "support_signature" in source:
                    row["support_measured"] = True
                if source.get("identity_disputed"):
                    row["identity_disputed"] = True
                if source.get("registered_return"):
                    row["registered_return"] = True
                if source.get("surface_reused"):
                    row["surface_reused"] = True
        if self.vocabulary is not None:
            labels = self.vocabulary.labels
            previous = self._prior if self._labels is labels else {}
            repeat = self._repeat if self._labels is labels else {}
            self._repeat = {}
            self._prior = {}
            self._labels = labels
            changed = []
            fingerprints = {}
            for row in candidates:
                key = row["id"]
                x, y, u, v = row["box"]
                crop = rgb[y:v, x:u]
                fingerprint = (
                    evidence[key]["fingerprint"]
                    if self._visual
                    else (
                        crop.shape,
                        blake2b(crop.tobytes(), digest_size=16).digest(),
                    )
                )
                fingerprints[key] = fingerprint
                # The original crop fingerprint stays pinned on a verified
                # steady surface. A repeat cannot cast a second vote.
                if row.get("registered_return"):
                    # Geometry can reconnect identity, never a prior name vote.
                    previous.pop(key, None)
                    repeat.pop(key, None)
                last = repeat.get(key)
                if row.get("surface_reused"):
                    # A noisy cached patch cannot prolong an earlier name.
                    # Pending names were explicitly scheduled for rereading.
                    continue
                if last is not None and last[0] == fingerprint:
                    row["repeated"] = True
                    if key in previous:
                        current[key] = previous[key]
                        if last[1]:
                            row["suggested_name"] = last[1]
                else:
                    changed.append(row)
            complete = candidates
            candidates = changed
            if self._packed:
                from .packed_naming import shortlist

                candidates = shortlist(self.vocabulary, rgb, candidates, previous)
            for start in range(0, len(candidates), 24):
                group = candidates[start : start + 24]
                crops = [rgb[y:v, x:u] for x, y, u, v in (r["box"] for r in group)]
                vectors = (
                    [evidence[r["id"]]["embedding"] for r in group]
                    if self._visual
                    else self.vocabulary.encoder(crops)
                )
                for row, vector in zip(group, vectors, strict=True):
                    vote = self.vocabulary.assess(vector)
                    row["scored"] = True
                    row["isolated"] = True
                    if "detector_candidate" in row:
                        row["crop_candidate"] = vote["candidates"][0]
                        row["crop_similarity"] = vote["similarity"]
                        row["crop_margin"] = vote["margin"]
                    # A repeated hypothesis is still advisory. Require different pixels.
                    word = vote["name"]
                    if not word or vote["similarity"] < 0.15 or vote["margin"] < 0.04:
                        continue
                    key = row["id"]
                    prior = previous.get(key)
                    if (
                        prior
                        and prior[0] == word
                        and not np.array_equal(prior[1], vector)
                    ):
                        row["suggested_name"] = word
                    current[key] = (word, vector.copy())
            if labels is not self.vocabulary.labels:
                current.clear()
                for row in complete:
                    row.pop("suggested_name", None)
            else:
                self._repeat = {
                    row["id"]: (fingerprints[row["id"]], row.get("suggested_name"))
                    for row in complete
                }
        self._prior = current
        # Revisit a disputed foreground from a different angle before asking
        # the captioner for a name. Preserve a slot for ordinary zoom work.
        unresolved = [
            r for r in detected if r["id"] not in known and "suggested_name" not in r
        ]

        def token(r):
            return r["id"] if r["id"] is not None else r["box"]

        def priority(r):
            x, y, u, v = r["box"]
            # A few pixels of edge noise are a poor use of a scarce optical read.
            return (
                self._served.get(token(r), 0),
                not r.get("identity_disputed"),
                not r["partial"],
                min(u - x, v - y) < 12,
                (u - x) * (v - y),
            )

        ranked = sorted(unresolved, key=priority)
        # A border full of clipped detections must not starve the zoom lens.
        focus = next(
            (r for r in ranked if not r["partial"] and r["id"] is not None), None
        )
        if focus is not None:
            ranked.remove(focus)
            ranked.insert(0, focus)
        self._round += 1
        self._served = {token(r): self._served.get(token(r), 0) for r in ranked}
        for row in ranked[:4]:
            self._served[token(row)] = self._round
        requests = [
            {
                "id": r["id"],
                "box": r["box"],
                "action": "change_view"
                if r["partial"] or r.get("identity_disputed")
                else "closer_view",
                **(
                    {"reason": "identity_disputed"}
                    if r.get("identity_disputed")
                    else {}
                ),
            }
            for r in ranked[:4]
        ]
        report = {
            "stamp": stamp,
            "detections": detected,
            "objects": records,
            "requests": requests,
        }
        if self._observer is not None:
            frame = {
                "stamp": stamp,
                "depth": depth,
                "rgb": rgb,
                "intrinsics": k,
                "world_from_camera": pose,
            }
            if getattr(result, "_retain_surface", False):
                from copy import deepcopy

                from .preview_detail import _frame

                # Keep a single private snapshot. The public report, user
                # image buffers and preview worker cannot mutate its pixels.
                self._surface = (
                    result,
                    self._room._memory._revision,
                    deepcopy(report),
                    _frame(frame, snapshot=True),
                )
            if self._regions:
                # Exclude any additional proposals generated from support masks.
                rows = rows[: len(proposals)]
            result._survey = self._observer.offer(
                sequence, frame, patches, rows, records
            )
        return report
