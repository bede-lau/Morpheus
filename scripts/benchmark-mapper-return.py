"""Run a simulated return through the native SigLIP mapper and a durable preview.

One exposure of the intact room, occlusion, vacancy, restart, three detailed
return poses and an oblique measurement. Only the grader sees renderer labels.

Use --link-returns --revisit-primary --paired-revisit DIR for one inspection
and two independent restarts. Run summarize-return-views.py DIR/positive.jsonl
DIR/replacement.jsonl to check both arms. return_seconds is the shared sweep.
"""

import argparse
import json
import math
import os
import runpy
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, closing
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
survey = runpy.run_path(str(HERE / "benchmark-survey-translation.py"))
grade = runpy.run_path(str(HERE / "grade-relocated-surfaces.py"))["grade"]
geometry = runpy.run_path(str(HERE / "grade-preview-geometry.py"))
grade_history = geometry["grade_sightings"]
scene = survey["scene"]

from pipeline.training.fast_embedding import FastEmbedding
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.preview_detail import return_poses
from pipeline.training.room_mapper import RoomMapper


def _owner_evidence(frame, pixels, boxes, rows):
    """Require an unambiguous box in each direction and a unique owner ray."""
    visible = [i for i, box in enumerate(boxes) if box is not None]
    candidates = [[] for _ in rows]
    if visible and rows:
        truth = np.asarray([boxes[i] for i in visible], dtype=float)
        found = np.asarray([d["box"] for d in rows], dtype=float)
        # Retain every IoU >= 0.5 edge. A greedy assignment could conceal
        # two proposals for one surface, or one proposal joining neighbours.
        i, j = np.nonzero(
            (truth[:, None, 0] < found[:, 2])
            & (truth[:, None, 1] < found[:, 3])
            & (truth[:, None, 2] > found[:, 0])
            & (truth[:, None, 3] > found[:, 1])
        )
        a, b = truth[i], found[j]
        overlap = np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])
        areas = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1)
        for k in np.flatnonzero(3 * overlap.prod(1) >= areas):
            candidates[j[k]].append(visible[i[k]])

    rays = [
        geometry["_owner"](frame, pixels, geometry["_xyz"](row.get("position")))
        for row in rows
    ]
    box_counts = Counter(owner for options in candidates for owner in options)
    ray_counts = Counter(rays)
    id_counts = Counter(row["id"] for row in rows)
    verified, claims = {}, {}
    for row, owners, ray in zip(rows, candidates, rays, strict=True):
        key = row["id"]
        if key is None:
            continue
        observed = claims.setdefault(key, set())
        observed.update(owners)
        # None means unobservable. A measured background pixel has owner -1.
        if ray is not None:
            observed.add(ray)
        if (
            owners == [ray]
            and box_counts[ray] == ray_counts[ray] == id_counts[key] == 1
            and not row.get("partial")
            and not row.get("identity_disputed")
        ):
            verified[ray] = key
    duplicates = {key for key, n in id_counts.items() if key is not None and n > 1}
    return verified, claims, duplicates


def _persistent_owners(native, boxes, writes, visit, replaced):
    """Count original surfaces, never substituted occupants or gallery-only IDs."""
    stamp = len(writes)
    phases = {0: "initial", 5: "primary", stamp: "revisit"}
    eligible = set(range(len(boxes[0]))) - set(replaced)
    visible = eligible.copy()
    snapshots = {}
    conflicts = set()
    for t, report in enumerate([*writes, visit]):
        verified, claims, duplicates = _owner_evidence(
            *native[t], boxes[t], report["detections"]
        )
        if t in phases:
            visible.intersection_update(
                i for i, box in enumerate(boxes[t]) if box is not None
            )
            snapshots[phases[t]] = {
                i: key for i, key in verified.items() if i in eligible
            }
        else:
            conflicts.update(duplicates)
            for owner, key in snapshots["initial"].items():
                if claims.get(key, set()) - {owner}:
                    conflicts.add(key)

    initial = set(snapshots["initial"].items())
    primary = initial.intersection(snapshots["primary"].items())
    revisit = initial.intersection(snapshots["revisit"].items())
    common = primary & revisit
    pairs = sorted([owner, key] for owner, key in common if key not in conflicts)
    moved = sum(owner < 80 for owner, _ in pairs)
    return {
        "eligible": len(eligible),
        "visible_all": len(visible),
        **{phase: len(rows) for phase, rows in snapshots.items()},
        "primary_original": len(primary),
        "revisit_original": len(revisit),
        "excluded_ids": sorted(key for _, key in common if key in conflicts),
        "persistent": len(pairs),
        "moved": moved,
        "stationary": len(pairs) - moved,
        "owners": [owner for owner, _ in pairs],
        "pairs": pairs,
    }


def _fresh_survey(visit, primary, capture_side, persistent, *, measured=None):
    """Grade fresh native surfaces only after inference, with local owner slots."""
    frame, boxes, bounds, pixels = primary
    side = None

    def camera(pose):
        nonlocal side
        side = capture_side(pose)
        return side[0]

    if measured is None:
        # Replay-only path for frozen simulation pairs.
        claims = RoomMapper._measure_pair(visit, frame, capture_side=camera)
    else:
        claims, side = measured
    if side is None:
        return {
            "captured": False,
            "claims": 0,
            "unverified": 0,
            "wrong_owner": 0,
            "persistent": [],
        }
    later, side_boxes, side_bounds, side_pixels = side
    expected = dict(persistent["pairs"])
    accepted, missing, wrong = [], 0, 0
    views = []
    for prefix, image, truth, rays in (
        ("", frame, boxes, pixels),
        ("side_", later, side_boxes, side_pixels),
    ):
        rows = [
            {
                "id": r["native_id"],
                "box": r[prefix + "box"],
                "position": r[prefix + "position"],
            }
            for r in claims
        ]
        verified, evidence, _ = _owner_evidence(image, rays, truth, rows)
        views.append(({key: i for i, key in verified.items()}, evidence))
    for claim in claims:
        key = claim["native_id"]
        slot = views[0][0].get(key)
        if len(views[0][1][key] | views[1][1][key]) > 1:
            wrong += 1
            continue
        if slot is None or views[1][0].get(key) != slot:
            missing += 1
            continue
        if expected.get(slot) != key:
            # A new ID (including a replacement) is never a retained surface.
            continue
        if (
            claim["stamp"] != frame["stamp"]
            or claim["side_stamp"] != later["stamp"]
            or not np.array_equal(bounds[slot], side_bounds[slot])
        ):
            raise ValueError("Inconsistent survey exposures")
        lo, hi = np.asarray(bounds[slot], float)
        anchor = np.array([claim["position"], claim["side_position"]])
        error = 1000 * (np.asarray(claim["surface"]["span_m"]) - (hi - lo))
        outside = 1000 * np.linalg.norm(anchor - np.clip(anchor, lo, hi), axis=1)
        accepted.append(
            {
                "owner": slot,
                **claim,
                "axis_error_mm": error.tolist(),
                "anchor_outside_mm": outside.tolist(),
            }
        )
    return {
        "captured": True,
        "claims": len(claims),
        "wrong_owner": wrong,
        "unverified": missing,
        "persistent": accepted,
    }


def _revisit(
    report,
    stamp,
    native,
    boxes,
    writes,
    initial,
    primary,
    history,
    changed,
    *,
    replace_on_revisit=False,
):
    """Require matching native box and registered ray on all three sightings."""
    frame, pixels = native[stamp]
    if report["stamp"] != stamp:
        raise ValueError("Mismatched native revisit")
    offset = len(boxes[0])
    replaced = set(range(80)) if replace_on_revisit else changed
    remapped = pixels.copy()
    remapped[np.isin(pixels, list(replaced))] += offset
    detections = report["detections"]
    now = {}
    audit = scene["audit_anchors"](frame, detections, remapped, now)
    original_ids = {
        row["id"]
        for write in writes[:3]
        for row in (*write["detections"], *write.get("objects", ()))
        if row["id"] is not None
    }
    prior_ids = (
        {
            row["id"]
            for write in writes
            for row in (*write["detections"], *write.get("objects", ()))
            if row["id"] is not None
        }
        if replace_on_revisit
        else set()
    )

    def matched(t, rows):
        return {
            row["id"]: i
            for i, row in geometry["pairs"](boxes[t], rows).items()
            if row["id"] is not None
        }

    origin = matched(0, writes[0]["detections"])
    before = matched(5, writes[5]["detections"])
    current = matched(stamp, detections)
    bad = {key for key, _, _ in audit["wrong"]}
    for key in current.keys() | now.keys():
        box_owner = current.get(key)
        if box_owner in replaced:
            box_owner += offset
        for owner in (box_owner, now.get(key)):
            if owner is None:
                continue
            if (
                key in history
                and history[key] != owner
                or key in origin
                and origin[key] != owner
                or key in original_ids
                and owner >= offset
                or key in prior_ids
                and owner - offset in replaced - changed
            ):
                bad.add(key)

    def verified(hits, anchors):
        return {
            key: i
            for key, i in hits.items()
            if i < 80
            and i not in changed
            and origin.get(key) == initial.get(key) == anchors.get(key) == i
        }

    earlier = verified(before, primary)
    returned = {} if replace_on_revisit else verified(current, now)
    same = sorted(earlier[key] for key in earlier.keys() & returned.keys())
    challenge = {}
    if replace_on_revisit:
        # The original objects are absent everywhere, including fragments
        # whose new box and anchor are both unscoreable.
        bad.update(earlier.keys() & {row["id"] for row in detections})
        linked = {
            row["id"]
            for row in writes[5]["detections"]
            if row.get("registered_return") and row["id"] in earlier
        }
        visible = sorted(key for key in linked if boxes[stamp][earlier[key]])
        challenge = {
            "challenged": len(replaced - changed),
            "linked_visible": len(visible),
            "linked_visible_ids": visible,
            "linked_visible_owners": sorted(earlier[key] for key in visible),
            "linked_reuse_ids": sorted(linked & bad),
        }
    return {
        **audit,
        **challenge,
        "stamp": stamp,
        "persistent_owners": _persistent_owners(
            native, boxes, writes, report, replaced
        ),
        "primary_moved_owners": sorted(earlier.values()),
        "original_moved_owners": sorted(returned.values()),
        "reacquired": len(same),
        "reacquired_owners": same,
        "false_reuse": len(bad),
        "false_reuse_ids": sorted(bad),
        "suggestions": [
            [stamp, d["box"], d["suggested_name"]]
            for d in detections
            if d.get("suggested_name")
        ],
        "passed": not bad,
    }


def _replacement_audit(
    challenged, changed, writes, boxes, rays, records, scores, evidence, faults
):
    """Check all return exposures, including fragments and short-lived links."""

    def visible(old, views):
        # Count each initially anchored survivor once, only when the substitute
        # has a scoreable box in all three primary views of the frozen scene.
        return old.intersection(
            challenged,
            *({i for i, box in enumerate(views[t]) if box} for t in (3, 4, 5)),
        )

    old_ids = {
        row["id"]
        for report in writes[:3]
        for row in (*report["detections"], *report.get("objects", ()))
        if row["id"] is not None
    }
    pairs = geometry["pairs"]
    enrolled = {
        i
        for i, row in pairs(boxes[0], writes[0]["detections"]).items()
        if rays[0].get(row["id"]) == i
    }
    native_visible = visible(enrolled, boxes)
    reused = []
    for t, report in enumerate(writes[3:], 3):
        # An old ID may have lacked an anchor at enrollment. Test both the
        # matched box and the remapped anchor independently, including fragments.
        hits = pairs(boxes[t], report["detections"])
        boxes_reused = {row["id"] for i, row in hits.items() if i in changed}
        anchors_reused = {
            key for key, owner in rays[t].items() if owner - len(boxes[0]) in changed
        }
        for key in sorted(old_ids & (boxes_reused | anchors_reused)):
            reused.append({"stamp": t, "id": key})

    preview_visible = visible(
        set(evidence["per_stamp"][0]["verified_owners"]),
        {t: row[1] for t, row in records.items()},
    )
    transfers = sum(score["claims"] for score in scores)
    return {
        "challenged": len(challenged),
        "total_replaced": len(changed),
        "native_eligible_visible": len(native_visible),
        "preview_eligible_visible": len(preview_visible),
        "native_reuse": len(reused),
        "native_reuse_evidence": reused,
        "preview_reuse": faults["replacement_reuse"],
        "preview_faults": faults,
        "surface_transfers": transfers,
        "passed": bool(
            native_visible
            and preview_visible
            and not reused
            and not any(faults.values())
            and not transfers
        ),
    }


def _check_revisit(
    replace_on_revisit,
    revisit_primary,
    link_returns,
    replace_before_return,
    revisit_offset_mm=0,
    paired_revisit=False,
):
    if type(paired_revisit) is not bool or (
        paired_revisit
        and (
            link_returns is not True
            or revisit_primary is not True
            or replace_before_return
            or replace_on_revisit
        )
    ):
        raise ValueError(
            "--paired-revisit requires --link-returns and --revisit-primary "
            "without --replace-before-return or --replace-on-revisit"
        )
    if (
        type(revisit_offset_mm) not in (int, float)
        or not math.isfinite(revisit_offset_mm)
        or (revisit_offset_mm and revisit_primary is not True)
    ):
        raise ValueError(
            "--revisit-offset-mm must be finite and requires --revisit-primary when nonzero"
        )
    if type(replace_on_revisit) is not bool or (
        replace_on_revisit
        and (
            revisit_primary is not True
            or link_returns is not True
            or replace_before_return
        )
    ):
        raise ValueError(
            "--replace-on-revisit requires --link-returns and --revisit-primary "
            "without --replace-before-return"
        )


def _revisit_pose(base, offset_mm):
    pose = np.array(base, dtype=float, copy=True)
    pose[:3, 3] += pose[:3, 0] * (offset_mm / 1000)
    if offset_mm and np.array_equal(pose, base):
        raise ValueError("Revisit translation is too small to represent")
    return pose


def _native_snapshot(room):
    return [
        {k: v for k, v in row.items() if k != "feature"}
        for row in room._pool.submit(room._room.snapshot).result()
    ]


def _clone_checkpoint(source, target):
    """Copy committed native and preview pages, including any WAL contents."""
    for name in ("native.sqlite", "preview.sqlite"):
        uri = (source / name).resolve().as_uri() + "?mode=ro"
        with (
            closing(sqlite3.connect(uri, uri=True)) as old,
            closing(sqlite3.connect(target / name)) as new,
        ):
            old.backup(new)


def simulate(
    folder,
    draws,
    bank,
    labels,
    seed,
    k,
    *,
    additional_angles=0,
    close_if_empty=False,
    replace_before_return=False,
    link_returns=False,
    revisit_primary=False,
    replace_on_revisit=False,
    revisit_offset_mm=0,
    paired_revisit=False,
    cell_landmarks=False,
    survey_revisit=False,
    extra_survey=False,
    stationary_revisit=False,
):
    if type(extra_survey) is not bool or extra_survey and not survey_revisit:
        raise ValueError("A second inspection requires --survey-revisit")
    if survey_revisit and not revisit_primary:
        raise ValueError("A fresh survey requires a primary revisit")
    _check_revisit(
        replace_on_revisit,
        revisit_primary,
        link_returns,
        replace_before_return,
        revisit_offset_mm,
        paired_revisit,
    )
    if type(revisit_primary) is not bool:
        raise ValueError("Expected a boolean for --revisit-primary")
    if type(replace_before_return) is not bool:
        raise ValueError("Expected a boolean for --replace-before-return")
    before, after, changed = survey["sub"]["make_scene"](labels, seed, 12)
    records, native, writes, previews = {}, {}, [], []
    native_boxes, native_rays = {}, {}
    bank.encoder.clear_cache()

    def render(stamp, t, pose, pieces, *, detailed=True):
        images = []
        for index, draw in enumerate(draws if detailed else draws[:1]):
            maps = {}
            frame, boxes, bounds = scene["render"](
                draw,
                pieces,
                t,
                owner_maps=maps,
                sensor_k=k,
                camera=pose,
                robot_detail=bool(index),
            )
            frame["stamp"] = stamp
            images.append((frame, boxes, bounds, maps[t]))
        return images

    def capture(stamp, t, pose, *, detailed=True):
        images = render(
            stamp, t, pose, before if stamp == 0 else after, detailed=detailed
        )
        records[stamp] = images[-1]
        frame, boxes, _, rays = images[0]
        native[stamp] = frame, rays
        if replace_before_return or link_returns or revisit_primary:
            native_boxes[stamp] = boxes
        return [image[0] for image in images]

    def mapper(path):
        return RoomMapper(
            path / "native.sqlite",
            "room",
            vocabulary=bank,
            visual_memory=True,
            reproject=True,
            support_levels=True,
            relocate=True,
            follow_moves=True,
            geometry_preview=True,
            latest_keyframe=True,
            preview_history=True,
            preview_checkpoint=path / "preview.sqlite",
            **({"stationary_revisit": True} if stationary_revisit else {}),
            **({"cell_landmarks": True} if cell_landmarks else {}),
        )

    with mapper(folder) as room:
        for stamp, t in enumerate((0, 3, 4)):
            frames = capture(stamp, t, 0, detailed=not stamp)
            job = room.submit(
                **frames[0], preview_detail=frames[1] if not stamp else None
            )
            job.result()
            writes.append(job.mapped.result())
            report = job.preview.result()
            previews.append(report)
            if not stamp:
                reference = report
        earlier = room.preview_history()

    if replace_before_return or replace_on_revisit or paired_revisit:
        substitute = runpy.run_path(str(HERE / "benchmark-relocated-replacements.py"))[
            "substitute"
        ]
    if replace_before_return:
        challenged = set(range(80)) - changed
        after = substitute(after, changed)
        changed = changed | challenged

    with mapper(folder) as room:
        prior_restored = bool(earlier) and earlier == room.preview_history()
        first = capture(3, 7, 0)
        poses = return_poses(first[0])
        if poses is None:
            raise ValueError("Missing measured depth")
        sequence = [first, *(capture(4 + i, 7, p) for i, p in enumerate(poses))]
        start = perf_counter()
        result = room.inspect_return(
            sequence,
            capture_side=lambda pose: capture(len(native), 7, pose),
            additional_angles=additional_angles,
            close_if_empty=close_if_empty,
            **({"link_returns": True} if link_returns else {}),
        )
        elapsed = perf_counter() - start
        writes.extend(result["mapped"])
        history = room.preview_history()

        if link_returns:
            original = _native_snapshot(room)
    events = [result, *result["additional_views"]]
    closer = result["close"]
    extra = 0 if closer is None else 1 + len(closer["views"])
    if len(writes) != 6 + len(events) + extra or any(
        event["measurement"] is None for event in events
    ):
        raise ValueError("Missing expected side measurement pass")
    previews.extend(result["previews"])
    previews.extend(event["side"] for event in events)
    if closer is not None:
        previews.append(closer["primary"])
        previews.extend(e["side"] for e in closer["views"])
    scores = [
        grade(
            reference,
            *result["previews"][-2:],
            event["measurement"],
            event["side"],
            records,
            changed,
        )
        for event in events
    ]
    if closer is not None:
        for event in closer["views"]:
            scores.append(
                grade(
                    reference,
                    result["previews"][-1],
                    closer["primary"],
                    event["measurement"],
                    event["side"],
                    records,
                    changed,
                )
            )
    measured = sorted(set().union(*(s["verified_owners"] for s in scores)))
    clean = all(not s["errors"] and not s["side_identity_errors"] for s in scores)
    owners, audits = {}, []
    for stamp, report in enumerate(writes):
        frame, rays = native[stamp]
        if stamp:
            rays = rays.copy()
            rays[np.isin(rays, list(changed))] += len(before)
        detections = report["detections"]
        audit = scene["audit_anchors"](frame, detections, rays, owners)
        now = {}
        scene["audit_anchors"](frame, detections, rays, now)
        if replace_before_return or revisit_primary:
            native_rays[stamp] = now
        if stamp == 0:
            enrolled = now
        retained = {
            owner
            for key, owner in now.items()
            if owner >= 0 and enrolled.get(key) == owner
        }
        audit["original_owners"] = len(retained)
        audit["original_moved_owners"] = (
            sorted(retained.intersection(range(80)) - changed) if stamp >= 3 else []
        )
        if link_returns:
            matched = {
                d["id"]: i
                for i, d in geometry["pairs"](native_boxes[stamp], detections).items()
            }
            if stamp == 0:
                initial_boxes = matched
            links = [d["id"] for d in detections if d.get("registered_return")]
            audit["registered_ids"] = links
            audit["registered_owners"] = [now.get(key) for key in links]
            audit["invalid_links"] = sum(
                now.get(key) not in (set(range(80)) - changed)
                or enrolled.get(key) != now.get(key)
                or matched.get(key) != now.get(key)
                or initial_boxes.get(key) != now.get(key)
                for key in links
            )
        audits.append(audit)

    # Share only the frozen pre-revisit evidence. A new exposure in either
    # arm gets its own frames, ray labels, audit and SQLite transactions.
    prefix = records, native, native_boxes

    def finish(path, replace_on_revisit):
        records, native, native_boxes = (table.copy() for table in prefix)
        with mapper(path) as room:
            reloaded = room.preview_history()
            persisted = not link_returns or (
                bool(original) and original == _native_snapshot(room)
            )
            restored = prior_restored and history == reloaded
            if revisit_primary:
                stamp = len(writes)
                pieces = substitute(after, changed) if replace_on_revisit else after
                requested = _revisit_pose(
                    native[5][0]["world_from_camera"], revisit_offset_mm
                )
                primary, detail = render(stamp, 7, requested.copy(), pieces)
                frame, boxes, _, rays = primary
                records[stamp] = detail
                native[stamp] = frame, rays
                native_boxes[stamp] = boxes
                pair = [frame, detail[0]]
                for old, frame in zip(sequence[-1], pair, strict=True):
                    if not np.array_equal(
                        frame["world_from_camera"], requested
                    ) or not np.array_equal(old["intrinsics"], frame["intrinsics"]):
                        raise ValueError(
                            "Revisit must use the requested pose and frozen calibration"
                        )
                    for field in ("rgb", "depth"):
                        if (
                            frame[field].shape != old[field].shape
                            or frame[field].dtype != old[field].dtype
                        ):
                            raise ValueError("Revisit sensor format changed")
                        same = np.array_equal(old[field], frame[field])
                        if revisit_offset_mm and same:
                            raise ValueError(f"Offset revisit did not change {field}")
                        if (
                            not revisit_offset_mm
                            and not replace_on_revisit
                            and not same
                        ):
                            raise ValueError(
                                "Revisit must reproduce the frozen final primary"
                            )
                job = room.submit(
                    **pair[0],
                    preview_detail=pair[1],
                    check_detail_splits=True,
                    **({"retain_surface": True} if survey_revisit else {}),
                )
                job.result()
                visit_write = job.mapped.result()
                visit_preview = job.preview.result()
                if survey_revisit:
                    sides = []

                    def observe(pose):
                        image = render(
                            stamp + len(sides) + 1, 7, pose, pieces, detailed=False
                        )[0]
                        sides.append(image)
                        return image[0]

                    if extra_survey:
                        sweep = room.inspect_surface_sweep(job, capture_side=observe)
                        claims = sweep["first"]
                    else:
                        claims = room.inspect_surfaces(job, capture_side=observe)
                    side_truth = sides[0] if sides else None

        # The SQLite history was read before the optional revisit. Keep its
        # horizon separate from the all-frame audit, including transient links.
        columns = [{t: row[i] for t, row in records.items()} for i in range(4)]
        saved = grade_history(
            previews,
            *({t: column[t] for t in range(len(writes))} for column in columns),
            reloaded,
            changed,
        )
        preview_changed = changed
        if replace_on_revisit:
            # Give just the last exposure fresh owner numbers. The earlier
            # positives and their timestamps must retain their original truth.
            t = len(writes)
            offset = len(before)
            _, boxes, bounds, pixels = columns
            boxes[t] = [None] * 80 + boxes[t][80:] + boxes[t][:80]
            bounds[t] = {i + offset if i < 80 else i: v for i, v in bounds[t].items()}
            pixels[t] = pixels[t].copy()
            pixels[t][(pixels[t] >= 0) & (pixels[t] < 80)] += offset
            preview_changed = changed | set(range(offset, offset + 80))
        evidence = geometry["grade"](
            previews + ([visit_preview] if revisit_primary else []),
            *columns,
            preview_changed,
        )
        faults = {
            key: evidence.get(key, 0)
            for key in (
                "wrong_owner",
                "wrong_anchor",
                "replacement_reuse",
                "bad_recall",
            )
        }
        negative = {}
        if replace_before_return:
            challenge = _replacement_audit(
                challenged,
                changed,
                writes,
                native_boxes,
                native_rays,
                records,
                scores,
                evidence,
                faults,
            )
            negative = {"replace_before_return": True, "replacement_audit": challenge}
        if revisit_primary:
            revisit = _revisit(
                visit_write,
                len(writes),
                native,
                native_boxes,
                writes,
                enrolled,
                native_rays[5],
                owners,
                changed,
                replace_on_revisit=replace_on_revisit,
            )
            revisit["offset_mm"] = revisit_offset_mm
            if survey_revisit:
                revisit["fresh_survey"] = _fresh_survey(
                    visit_write,
                    primary,
                    None,
                    revisit["persistent_owners"],
                    measured=(claims, side_truth),
                )
                if revisit["fresh_survey"]["wrong_owner"]:
                    revisit["passed"] = False
                if extra_survey:
                    revisit["survey_combined_ids"] = sorted(
                        r["native_id"] for r in sweep["combined"]
                    )
                    revisit["extra_survey"] = _fresh_survey(
                        visit_write,
                        primary,
                        None,
                        revisit["persistent_owners"],
                        measured=(
                            sweep["second"],
                            sides[1] if len(sides) > 1 else None,
                        ),
                    )
                    if revisit["extra_survey"]["wrong_owner"]:
                        revisit["passed"] = False
            if replace_on_revisit:
                revisit["preview_reuse"] = evidence["per_stamp"][-1][
                    "replacement_reuse"
                ]
                revisit["passed"] = revisit["passed"] and not (
                    revisit["preview_reuse"] or revisit["suggestions"]
                )
        return {
            **negative,
            **({"replace_on_revisit": True} if replace_on_revisit else {}),
            **(
                {"revisit": revisit, "revisit_offset_mm": revisit_offset_mm}
                if revisit_primary
                else {}
            ),
            "preview_faults": faults,
            **({"native_roundtrip": persisted} if link_returns else {}),
            **({"cell_landmarks": True} if cell_landmarks else {}),
            **({"stationary_revisit": True} if stationary_revisit else {}),
            "seed": seed,
            "history_roundtrip": restored,
            "history_count": len(history),
            "suggestions": [
                [t, d["box"], d["suggested_name"]]
                for t, report in enumerate(writes)
                for d in report["detections"]
                if d.get("suggested_name")
            ],
            "history_audit": saved,
            "return_seconds": elapsed,
            "native": audits,
            "preview": scores[0],
            "extra": scores[1:],
            "measured": measured,
            "close_exposures": extra,
            "passed": bool(
                restored
                and not any(faults.values())
                and (not revisit_primary or revisit["passed"])
                and (challenge["passed"] if replace_before_return else measured)
                and persisted
                and not any(a.get("invalid_links") for a in audits)
                and clean
                and not any(a["wrong"] for a in audits)
                and not any(
                    saved[k]
                    for k in ("wrong", "missing", "replacements", "wrong_measurements")
                )
            ),
        }

    if not paired_revisit:
        return finish(folder, replace_on_revisit)

    reports = []
    for replace in (False, True):
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            branch = Path(tmp)
            _clone_checkpoint(folder, branch)
            bank.encoder.clear_cache()
            # Detach mutable pre-visit metrics in the two returned reports.
            reports.append(deepcopy(finish(branch, replace)))
    return tuple(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--sensor", type=Path, action="append", required=True)
    parser.add_argument(
        "--seed", type=int, required=True, help="Increment once per sensor"
    )
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--additional-angles", type=int, choices=(1, 2, 3), default=0)
    parser.add_argument("--close-if-empty", action="store_true")
    parser.add_argument(
        "--replace-before-return",
        action="store_true",
        help="Substitute all 68 moved survivors after vacancy and reject identity reuse",
    )
    parser.add_argument("--link-returns", action="store_true")
    parser.add_argument(
        "--stationary-revisit",
        action="store_true",
        help="Check stationary surface landmarks and defer new IDs on measurement angles",
    )
    parser.add_argument(
        "--cell-landmarks",
        action="store_true",
        help="Retain supplemental native reference landmarks for linked returns",
    )
    parser.add_argument(
        "--extra-survey",
        action="store_true",
        help="Plan a complementary second survey from the first response",
    )
    parser.add_argument(
        "--survey-revisit",
        action="store_true",
        help="Capture a fresh side view for provisional size estimates after restart",
    )
    parser.add_argument(
        "--revisit-primary",
        action="store_true",
        help="Reopen the map and recapture the final primary pose after side views",
    )
    parser.add_argument(
        "--revisit-offset-mm",
        type=float,
        default=0,
        help="Signed displacement along the final primary camera's local X axis in mm",
    )
    parser.add_argument(
        "--replace-on-revisit",
        action="store_true",
        help="Swap all moved survivors only after linking and reopening the map",
    )
    parser.add_argument(
        "--paired-revisit",
        type=Path,
        metavar="DIR",
        help="Create DIR/positive.jsonl and DIR/replacement.jsonl from a single "
        "sweep. Requires --link-returns --revisit-primary and a new directory.",
    )
    args = parser.parse_args()
    if args.stationary_revisit and not args.cell_landmarks:
        parser.error("--stationary-revisit requires --cell-landmarks")
    if args.cell_landmarks and not args.link_returns:
        parser.error("--cell-landmarks requires --link-returns")
    if args.extra_survey and not args.survey_revisit:
        parser.error("--extra-survey requires --survey-revisit")
    if args.survey_revisit and not args.revisit_primary:
        parser.error("--survey-revisit requires --revisit-primary")
    paired = args.paired_revisit is not None
    try:
        _check_revisit(
            args.replace_on_revisit,
            args.revisit_primary,
            args.link_returns,
            args.replace_before_return,
            args.revisit_offset_mm,
            paired,
        )
    except ValueError as exc:
        parser.error(str(exc))
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    props = scene["local_props"]
    props.load = lru_cache(60)(props.load)
    labels = sorted(props.listing())
    failed = False
    linked_visible = 0
    with ExitStack() as stack:
        streams = [sys.stdout]
        if paired:
            try:
                args.paired_revisit.mkdir()
                streams = [
                    stack.enter_context((args.paired_revisit / name).open("x"))
                    for name in ("positive.jsonl", "replacement.jsonl")
                ]
            except OSError as exc:
                parser.error(str(exc))
        root = stack.enter_context(tempfile.TemporaryDirectory())
        detail = Path(root) / "detail"
        detail.mkdir()
        draws = (
            scene["compile_renderer"](root, robot_sensor=True),
            scene["compile_renderer"](detail),
        )
        encoder = FastEmbedding(survey=True)
        try:
            encoder.warmup()
            words = args.vocabulary.read_bytes()
            bank = OpenVocabulary(encoder, words.decode("utf-8").splitlines())
            for i, sensor in enumerate(args.sensor):
                with np.load(sensor, allow_pickle=False) as data:
                    if data["rgb"].shape != (480, 640, 3):
                        parser.error("Expected 640 by 480 sensor")
                    k = data["intrinsics"]
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    row = simulate(
                        Path(tmp),
                        draws,
                        bank,
                        labels,
                        args.seed + i,
                        k,
                        additional_angles=args.additional_angles,
                        close_if_empty=args.close_if_empty,
                        replace_before_return=args.replace_before_return,
                        link_returns=args.link_returns,
                        revisit_primary=args.revisit_primary,
                        replace_on_revisit=args.replace_on_revisit,
                        revisit_offset_mm=args.revisit_offset_mm,
                        paired_revisit=paired,
                        cell_landmarks=args.cell_landmarks,
                        stationary_revisit=args.stationary_revisit,
                        survey_revisit=args.survey_revisit,
                        extra_survey=args.extra_survey,
                    )
                reports = row if paired else (row,)
                if paired or args.replace_on_revisit:
                    linked_visible += reports[-1]["revisit"]["linked_visible"]
                # Calibration alone is shared by several robot cameras.
                sensor_digest = sha256(sensor.read_bytes()).hexdigest()
                lines = []
                for report in reports:
                    report["sensor_sha256"] = sensor_digest
                    report["vocabulary_sha256"] = sha256(words).hexdigest()
                    report["link_returns"] = args.link_returns
                    lines.append(json.dumps(report, allow_nan=False))
                    failed |= not report["passed"]
                for stream, line in zip(streams, lines, strict=True):
                    print(line, file=stream, flush=True)
        finally:
            encoder.close()
    if (paired or args.replace_on_revisit) and not linked_visible:
        print("No registered native link exposed to a visible donor", file=sys.stderr)
        failed = True
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
