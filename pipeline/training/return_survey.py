"""Inspect a frozen simulated room from two fresh native RGB-D exposures.

The committed primary supplies room IDs. The oblique view can corroborate a
surface but cannot recover a missing ID or modify trusted dimensions. The
caller must separately establish persistence across visits.
"""

from collections import Counter
from copy import deepcopy

import numpy as np

from .angle_survey import AngleSurvey
from .preview_detail import _frame
from .preview_memory import _stamp, _valid
from .relocated_surfaces import _appearance
from .revisit_geometry import _compatible, _isolated, _same
from .room_inventory import _View
from .room_supports import levels


def _current(write, stamp):
    rows = write["detections"]
    ids = Counter(row["id"] for row in rows)
    boxes = Counter(tuple(row["box"]) for row in rows)
    records = {r["id"]: r for r in write["objects"]}
    if len(records) != len(write["objects"]):
        raise ValueError("Ambiguous room snapshot")
    for row in rows:
        key = row["id"]
        record = records.get(key)
        if (
            type(key) is int
            and key > 0
            and ids[key] == boxes[tuple(row["box"])] == 1
            and row.get("depth_proposal") is True
            and row.get("partial") is False
            and not any(
                row.get(k) for k in ("identity_disputed", "uncertain", "recently_moved")
            )
            and "translation_m" not in row
            and record is not None
            and record["status"] == "visible"
            and _stamp(record["last_seen"]) == stamp
            and np.array_equal(record["position"], row["position"])
        ):
            # No cached geometry, caption, or user metadata enters the survey.
            yield {
                k: row[k]
                for k in (
                    "id",
                    "depth_proposal",
                    "partial",
                    "box",
                    "position",
                    "visible_span",
                )
            }


def _native_rim(view, box, level):
    """Require a complete measured support ring at native camera resolution.

    In a dense native image, the detail preview's 12-pixel margin often
    reaches the next object. Use the physical 6 mm clearance in both views,
    with at least two sensor pixels and no interpolation across missing rays.
    """
    x, y, u, v = box
    h, w = view.depth.shape
    patch = view.depth[y:v, x:u]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if not valid.size:
        return False
    # Use the nearest depth so the ring spans the requested metric clearance
    # even when most pixels in a concave object's rectangle are background.
    pixels = 0.006 * max(view.k[0, 0], view.k[1, 1]) / float(valid.min())
    if not np.isfinite(pixels) or pixels > min(h, w):
        return False
    pad = max(2, int(np.ceil(pixels)))
    if min(x, y, w - u, h - v) < pad:
        return False
    crop = view.depth[y - pad : v + pad, x - pad : u + pad]
    rim = np.ones(crop.shape, bool)
    rim[pad:-pad, pad:-pad] = False
    dy, dx = np.nonzero(rim)
    depth = crop[dy, dx]
    if not np.all(np.isfinite(depth) & (depth > 0)):
        return False
    a, b, c = view.rays[2]
    z = (a * (dx + x - pad) + b * (dy + y - pad) + c) * depth + view.origin[2]
    return bool(np.max(np.abs(z - level)) <= 0.0006)


def _pair(write, frame, side_frame):
    base = _frame(frame, snapshot=False)
    side = _frame(side_frame, snapshot=False)
    if (
        _stamp(write["stamp"]) != base["stamp"]
        or side["stamp"] <= base["stamp"]
        or base["depth"].shape != side["depth"].shape
        or not np.allclose(base["intrinsics"], side["intrinsics"], rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected ordered native exposures of one calibrated camera")
    return base, side


def measure(visit_write, frame, side_frame):
    """Return JSON-safe, provisional world-axis spans and measured ray anchors.

    Use a completed RoomMapper mapped result and its exact registered frame.
    Anchors lie on observed surfaces. Sampled spans may omit hidden material.
    An empty list indicates that the pair supplied no safe claims.
    """
    base, side = _pair(visit_write, frame, side_frame)
    now, later = base["stamp"], side["stamp"]

    rows = list(_current(visit_write, now))
    if not rows:
        return []
    survey = AngleSurvey({"stamp": now, "detections": rows}, base)
    source = {row["id"]: row for row in rows}
    indices = {key: i for i, key in survey.keys.items()}
    if not indices:
        return []
    matches = survey.observe(side)["detections"]
    counts = Counter(tuple(row["box"]) for row in matches)
    side_view = _View(side["depth"], side["intrinsics"], side["world_from_camera"])
    supports = levels(survey.base.view)
    side_supports = levels(side_view)
    # Use AngleSurvey's existing dense-scene cutoff. Sparse views retain
    # the wider preview guard against disjoint patches of a single item.
    crowded = max(len(survey.base.rows), len(matches)) >= 96
    claims = []
    for match in matches:
        key = match["id"]
        surface = match.get("observed_surface")
        if key not in indices or not surface or match["partial"]:
            continue
        i, row = indices[key], source[key]
        if (
            counts[tuple(match["box"])] != 1
            or not _same(row, survey.base.rows[i])
            or not _valid(dict(surface, stamp=later), now, later)
            or not _compatible(row, surface, now, later)
            or not _compatible(match, surface, now, later)
            or not _appearance(survey.base, i, side, side_view)
        ):
            continue
        if crowded:
            level = survey.base.rows[i]["support_z"]
            if (
                level not in supports
                or level not in side_supports
                or not _native_rim(survey.base.view, row["box"], level)
                or not _native_rim(side_view, match["box"], level)
            ):
                continue
        elif not (
            _isolated(survey.base.view, row["box"], supports)
            and _isolated(side_view, match["box"], side_supports)
        ):
            continue
        claims.append(
            {
                "native_id": key,
                "stamp": now,
                "side_stamp": later,
                "box": list(map(int, row["box"])),
                "side_box": list(map(int, match["box"])),
                "position": list(map(float, row["position"])),
                "side_position": list(map(float, match["position"])),
                "surface": surface,
            }
        )
    return claims


def _primary(claim):
    # Live reports include room provenance. Internal calls and synthetic
    # replay may omit it, but never mix tagged and untagged patches.
    room, revision = claim.get("room"), claim.get("revision")
    if ("room" in claim or "revision" in claim) and (
        not isinstance(room, str)
        or not room.strip()
        or type(revision) is not int
        or revision < 1
    ):
        raise ValueError("Invalid room or revision for a native survey")
    return room, revision, _stamp(claim["stamp"])


def _validate(claim):
    key = claim["native_id"]
    stamp, later = _stamp(claim["stamp"]), _stamp(claim["side_stamp"])
    surface = claim["surface"]
    if (
        type(key) is not int
        or key <= 0
        or not isinstance(surface, dict)
        or "stamp" in surface
        or not _valid(dict(surface, stamp=later), stamp, later)
    ):
        raise ValueError("Invalid native survey claim")
    for prefix in ("", "side_"):
        box = claim[prefix + "box"]
        xyz = np.asarray(claim[prefix + "position"])
        if (
            len(box) != 4
            or any(type(v) is not int for v in box)
            or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
            or xyz.shape != (3,)
            or xyz.dtype.kind not in "iuf"
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Invalid native survey geometry")


def inconsistent(first, second):
    """Check repeat readings against the original primary, never against truth."""
    _validate(first)
    _validate(second)
    a, b = first["surface"], second["surface"]
    height = "height_above_support_m"
    # Match the preview's 8 mm span and 4 mm support-height tolerances.
    return bool(
        first["native_id"] != second["native_id"]
        or _primary(first) != _primary(second)
        or first["side_stamp"] >= second["side_stamp"]
        or not np.array_equal(first["box"], second["box"])
        or not np.array_equal(first["position"], second["position"])
        or np.max(np.abs(np.subtract(a["span_m"], b["span_m"]))) > 0.008
        or (height in a and height in b and abs(a[height] - b[height]) > 0.004)
    )


def _index(claims):
    result = {}
    exposures = set()
    boxes = set()
    side_boxes = set()
    for claim in claims:
        _validate(claim)
        key = claim["native_id"]
        box, side = tuple(claim["box"]), tuple(claim["side_box"])
        exposures.add((_primary(claim), claim["side_stamp"]))
        if key in result or box in boxes or side in side_boxes or len(exposures) != 1:
            raise ValueError("Expected unique measurements from one side exposure")
        boxes.add(box)
        side_boxes.add(side)
        result[key] = claim
    return result


def combine(first_claims, second_claims):
    """Keep each primary ID once. Veto both claims when repeat evidence conflicts."""
    first, second = _index(first_claims), _index(second_claims)
    if first and second:
        a, b = next(iter(first.values())), next(iter(second.values()))
        if _primary(a) != _primary(b) or a["side_stamp"] >= b["side_stamp"]:
            raise ValueError("Expected a common primary and ordered side exposures")
    blocked = {
        k for k in first.keys() & second.keys() if inconsistent(first[k], second[k])
    }
    owners = {}
    for row in (*first.values(), *second.values()):
        k = row["native_id"]
        previous = owners.setdefault(tuple(row["box"]), k)
        if previous != k:
            blocked.update((previous, k))
    # No component-wise fusion: each output retains one verifiable source.
    return [
        deepcopy(row) for key, row in (second | first).items() if key not in blocked
    ]


def next_pose(visit_write, frame, side_frame, first_claims):
    """Aim at unmeasured native anchors, orbiting away from the first side.

    Score virtual poses by new patches likely to fit on the sensor and have
    enough parallax. These projections only plan a capture; neither visibility
    nor measurement is inferred without the actual second exposure.
    """
    base, side = _pair(visit_write, frame, side_frame)
    rows = {r["id"]: r for r in _current(visit_write, base["stamp"])}
    measured = _index(first_claims)
    for key, c in measured.items():
        if (
            key not in rows
            or c["stamp"] != base["stamp"]
            or c["side_stamp"] != side["stamp"]
            or not np.array_equal(c["box"], rows[key]["box"])
            or not np.array_equal(c["position"], rows[key]["position"])
        ):
            raise ValueError(
                "First survey is from a different primary or side exposure"
            )
    pending = [
        row
        for k, row in rows.items()
        if k not in measured and row["position"] is not None
    ]
    if not pending:
        return None
    xyz = np.asarray([row["position"] for row in pending], float)
    boxes = np.asarray([row["box"] for row in pending], float)
    # Leave room for the complete object and its support rim.
    margin = np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1) * 0.5 + 2
    centre = np.median(xyz, axis=0)
    camera = base["world_from_camera"]
    origin = camera[:3, 3]
    distance = np.linalg.norm(centre - origin)
    rays = xyz - origin
    ranges = np.linalg.norm(rays, axis=1)
    if not np.isfinite(distance) or distance < 0.1 or np.min(ranges) < 0.01:
        return None
    rays /= ranges[:, None]
    forward = (centre - origin) / distance
    first = side["world_from_camera"][:3, 3] - origin
    first = first - (first @ forward) * forward
    length = np.linalg.norm(first)
    if length < 1e-6:
        return None
    first /= length
    across = np.cross(forward, first)
    size = np.asarray(base["depth"].shape[::-1])
    best = None
    best_score = (0, 0)
    for tangent in (across, -across, -first):
        for tilt in (20, 23):
            a = np.deg2rad(tilt)
            z = np.cos(a) * forward - np.sin(a) * tangent
            right = np.cross(camera[:3, 1], z)
            norm = np.linalg.norm(right)
            if norm < 1e-6:
                continue
            right /= norm
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack((right, np.cross(z, right), z))
            pose[:3, 3] = centre - distance * z
            direction = xyz - pose[:3, 3]
            uvz = direction @ pose[:3, :3] @ base["intrinsics"].T
            pixels = uvz[:, :2] / np.maximum(uvz[:, 2:], 0.01)
            inside = (uvz[:, 2] > 0.01) & (
                np.minimum(pixels, size - pixels) > margin[:, None]
            ).all(axis=1)
            cosine = np.sum(direction * rays, axis=1) / np.maximum(
                np.linalg.norm(direction, axis=1), 0.01
            )
            visible = inside & (cosine <= np.cos(np.deg2rad(15)))
            # Prefer less foreshortening when equal numbers of patches fit.
            score = (int(visible.sum()), float(cosine[visible].sum()))
            if score > best_score:
                best_score, best = score, pose
    return best
