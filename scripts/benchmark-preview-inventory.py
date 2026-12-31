"""Audit only persistent inspection identities from calibrated detail RGB-D.

Simulated camera inputs, independent of native gallery IDs and language.
A separate shifted restart replaces every object with a held-out mesh.

Return arrays start at the first shifted exposure. Each entry grades the
prefix ending there against the original and primary views. A loss means
the same (slot, preview ID) no longer qualifies, including occlusion or an
ownership conflict. A gain can be a first confirmation or a recovery.
These counts do not establish a causal advantage over passive viewing.
"""

import argparse
import json
import os
import runpy
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.preview_detail import return_poses
from pipeline.training.preview_memory import PersistentPreview, _valid
from pipeline.training.revisit_geometry import propose_pose

control = runpy.run_path(
    str(Path(__file__).with_name("benchmark-stationary-revisit.py"))
)
bench = control["bench"]
scene = bench["scene"]


def published(report, snapshot):
    """Publish committed sightings. Keep anonymous competitors for box/ray vetoes."""
    stamp = report["stamp"]
    digest = snapshot["reference_digest"]
    if (
        snapshot["live"] is not True
        or type(stamp) is not int
        or stamp < 0
        or type(snapshot["stamp"]) is not int
        or snapshot["stamp"] != stamp
        or not isinstance(digest, str)
        or len(digest) != 64
        or bytes.fromhex(digest).hex() != digest
    ):
        raise ValueError("Uncommitted preview")
    current, known = {}, set()
    for item in snapshot["records"]:
        key, last = item["preview_id"], item["last_seen"]
        if (
            type(key) is not int
            or key <= 0
            or key in known
            or type(last) is not int
            or not 0 <= last <= stamp
            or item["current"] is not (last == stamp)
        ):
            raise ValueError("Invalid preview record")
        known.add(key)
        if item["current"]:
            current[key] = item
    rows = []
    for row in report["regions"]:
        key = row["preview_id"]
        rows.append({**row, "id": key})
        if key is None:
            continue
        if type(key) is not int or key <= 0:
            raise ValueError("Invalid preview ID")
        if (
            row.get("partial")
            or row.get("identity_disputed")
            or row.get("position") is None
        ):
            continue
        item = current.pop(key, None)
        if item is None or not np.array_equal(item["position"], row["position"]):
            raise ValueError("Preview ID and committed position differ")
        surface = row.get("observed_surface")
        expected = (
            dict(surface, stamp=stamp)
            if surface is not None
            else row.get("remembered_surface")
        )
        if item.get("measurement") != expected:
            raise ValueError("Measurement does not match the published preview")
    if current:
        raise ValueError("Inventory contains unobserved current IDs")
    return {"detections": rows}


def _persistent(samples, observations, changed):
    native = {t: (s[0], s[3]) for t, s in enumerate(samples)}
    boxes = {t: s[1] for t, s in enumerate(samples)}
    return bench["_persistent_owners"](
        native, boxes, observations[:-1], observations[-1], changed
    )


def grade(samples, observations, changed):
    results = _persistent(samples, observations, changed)
    wrong, enrolled = set(), set()
    origins = {}
    stamps = []
    for t, report in enumerate(observations):
        frame, boxes, _, pixels = samples[t]
        verified, claims, duplicates = bench["_owner_evidence"](
            frame, pixels, boxes, report["detections"]
        )
        stamps.append(verified)
        if not t:
            enrolled.update(claims)
        wrong.update(claims.keys() - enrolled)
        wrong.update(duplicates)
        for key, seen in claims.items():
            for owner in seen:
                if (
                    owner < 0
                    or (t and owner in changed)
                    or origins.setdefault(key, owner) != owner
                ):
                    wrong.add(key)
    return results, sorted(wrong), stamps


def _trajectory(returns):
    """Track verified pairs, never the difference between two raw totals."""
    pairs = [{tuple(pair) for pair in row["pairs"]} for row in returns]

    def counts(name, subset):
        return {
            name: len(subset),
            "moved_" + name: sum(slot < 80 for slot, _ in subset),
        }

    def compare(before, after):
        return {
            **counts("retained", before & after),
            **counts("lost", before - after),
            **counts("gained", after - before),
        }

    transitions = []
    seen = pairs[0].copy()
    for previous, current in pairwise(pairs):
        # Regained is a subset of gained that qualified on a prior shifted view.
        transitions.append(
            {
                **compare(previous, current),
                **counts("regained", (current - previous) & seen),
            }
        )
        seen.update(current)
    return {
        "persistent_by_return": [r["persistent"] for r in returns],
        "moved_by_return": [r["moved"] for r in returns],
        "return_transitions": transitions,
        "first_to_final": compare(pairs[0], pairs[-1]),
    }


def _exchange_copies(after, replacements, changed):
    """Rotate physical copies within each design, preserving destination jitter.

    The fixture reuses one face-color buffer per source design. Only the
    evaluator uses that property. Images delivered to inspection carry no IDs.
    """
    groups = {}
    if len(after) != len(replacements) or not set(changed) <= set(range(len(after))):
        raise ValueError("Mismatched replacement slots")
    for i, (mesh, _, _, _) in enumerate(after):
        if i not in changed:
            groups.setdefault(id(mesh[1]), []).append(i)
    if not groups:
        raise ValueError("No surviving originals")
    out = list(replacements)
    for slots in groups.values():
        for target, source in zip(slots, slots[1:] + slots[:1], strict=True):
            mesh, _, lo, hi = after[source]
            if np.array_equal(mesh[0], after[target][0][0]):
                raise ValueError("Need distinct physical copies of every original")
            out[target] = mesh, after[target][1].copy(), lo, hi
    return out


def _inspect_returns(
    samples, previews, after, replacements, render, result, changed, verified, budget
):
    """Keep positive primaries fixed. Switch all occupants only at the side view."""
    from pipeline.training.inspection_evidence import grade_moved
    from pipeline.training.moved_inspection import inspect_moved

    frames = [sample[0] for sample in samples]

    def visit(pieces):
        views = []
        render_ms = []

        def capture_side(pose):
            started = perf_counter()
            stamp = frames[-1]["stamp"] + 1 + len(views)
            sample = render(stamp, 7, pieces, pose.copy())
            render_ms.append((perf_counter() - started) * 1000)
            if not np.array_equal(sample[0]["world_from_camera"], pose):
                raise ValueError("Unexpected side camera pose")
            views.append(sample)
            return sample[0]

        started = perf_counter()
        readings = inspect_moved(
            frames, previews, capture_side=capture_side, max_views=budget
        )
        elapsed = (perf_counter() - started) * 1000
        if len(views) != len(readings) or len(views) > budget:
            raise ValueError("Expected one reading per requested side view")
        return views, readings, elapsed - sum(render_ms), sum(render_ms)

    sides, readings, ms, render_ms = visit(after)
    donors, negative, _, _ = visit(replacements)
    # Later poses may adapt to new pixels. The first must always match.
    if bool(sides) != bool(donors) or (
        sides
        and not np.array_equal(
            sides[0][0]["world_from_camera"], donors[0][0]["world_from_camera"]
        )
    ):
        raise ValueError("Unmatched first side request")
    evidence = grade_moved(
        samples,
        previews,
        sides,
        readings,
        owners=verified,
        persistent=result["pairs"],
        changed=changed,
        owner_evidence=bench["_owner_evidence"],
    )
    reused = [
        row["preview_id"]
        for report in negative
        for row in report["regions"]
        if "relocated_surface" in row
    ]
    return {
        **evidence,
        "views": len(sides),
        "replacement_views": len(donors),
        "replacement_claims": reused,
        "inspection_ms": ms,
        "render_ms": render_ms,
        "passed": evidence["passed"] and not reused,
    }


def _permutation(seed):
    """Shuffle the destination slots independently of catalogue sampling."""
    rng = np.random.default_rng([seed, 0x524F4F4D])
    while True:
        order = rng.permutation(80)
        if np.all(order != np.arange(80)):
            return tuple(order.tolist())


def _motion_errors(pairs, records, initial, final):
    """Compare live estimated shifts to renderer translations after inference."""
    shifts = {}
    for row in records:
        key = row["id"]
        if key is None:
            continue
        if key in shifts:
            raise ValueError("Duplicate reported ID")
        shifts[key] = row.get("translation_m")

    def numeric(value, shape):
        raw = np.asarray(value, dtype=object)
        if raw.shape != shape or not all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool)
            for v in raw.flat
        ):
            raise ValueError("Expected numeric motion samples")
        result = np.asarray(value, float)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite motion sample")
        return result

    errors, slots, keys = [], set(), set()
    for slot, key in pairs:
        if (
            type(slot) is not int
            or not 0 <= slot < 320
            or type(key) is not int
            or key < 1
            or slot in slots
            or key in keys
        ):
            raise ValueError("Expected unique verified owners")
        slots.add(slot)
        keys.add(key)
        if slot >= 80:
            continue
        if key not in shifts:
            raise ValueError("Missing final detection")
        start = numeric(initial[slot], (2, 3))
        end = numeric(final[slot], (2, 3))
        shift = numeric(shifts[key], (3,))
        delta = end - start
        if (
            np.any(start[0] > start[1])
            or np.any(end[0] > end[1])
            or not np.allclose(delta[0], delta[1], rtol=0, atol=1e-7)
        ):
            raise ValueError("Expected a verified rigid translation")
        error = float(1000 * np.linalg.norm(shift - delta[0]))
        if not np.isfinite(error):
            raise ValueError("Invalid displacement")
        errors.append(error)
    return errors


def run(
    draw,
    names,
    k,
    seed,
    path,
    *,
    follow_requests=False,
    moved_views=0,
    exchange_copies=False,
    shuffle_moves=False,
    recall=False,
):
    if type(moved_views) is not int or not 0 <= moved_views <= 4:
        raise ValueError("Expected a moved view budget between zero and four")
    if type(exchange_copies) is not bool or (exchange_copies and not moved_views):
        raise ValueError("Copy exchange requires a moved view budget")
    if moved_views and not follow_requests:
        raise ValueError("Moved views require inventory follow-ups")
    motion_order = _permutation(seed) if shuffle_moves else None
    revisit_previews = []
    before, after, changed = bench["survey"]["sub"]["make_scene"](names, seed, 12)
    _, replacements = control["fixtures"](names, seed)
    samples, observations, times = [], [], []

    def render(stamp, t, pieces, pose):
        owner = {}
        frame, boxes, bounds = scene["render"](
            draw,
            pieces,
            t,
            owner_maps=owner,
            camera=pose,
            sensor_k=k,
            robot_detail=True,
            **({"motion_order": motion_order} if shuffle_moves else {}),
        )
        frame["stamp"] = stamp
        return frame, boxes, bounds, owner[t]

    def record(preview, sequence, sample, *, returning=False):
        started = perf_counter()
        report = preview(sequence, sample[0])
        state = preview.inventory()
        times.append(1000 * (perf_counter() - started))
        if moved_views and returning:
            revisit_previews.append(report)
        return {
            **published(report, state),
            "request": report.get("inspection_pose"),
        }, state

    def reopen(db, saved):
        restored = PersistentPreview(
            db, "room", history=True, revisit=follow_requests, recall=recall
        )
        prior = restored.inventory()
        expected = {
            **saved,
            "live": False,
            "records": [{**r, "current": False} for r in saved["records"]],
        }
        if prior != expected:
            raise ValueError("Reopened reference or historical sightings changed")
        return restored

    database = path / "preview.sqlite"
    writer = PersistentPreview(
        database, "room", history=True, revisit=follow_requests, recall=recall
    )
    for t in (0, 3, 4):
        sample = render(len(samples), t, before if t == 0 else after, 0)
        obs, state = record(writer, len(samples), sample)
        observations.append(obs)
        samples.append(sample)
    writer = reopen(database, state)
    primary = render(3, 7, after, 0)
    poses = return_poses(primary[0])
    for seq in range(4):
        if seq == 0:
            sample = primary
        elif seq <= 2:
            sample = render(seq + 3, 7, after, poses[seq - 1])
        else:
            sample = render(6, 7, after, propose_pose(samples[5][0]))
        obs, state = record(writer, seq, sample)
        samples.append(sample)
        observations.append(obs)
    pose = bench["_revisit_pose"](samples[5][0]["world_from_camera"], 60)
    shifted = render(7, 7, after, pose)
    swapped = render(7, 7, replacements, pose)
    if any(
        np.array_equal(shifted[0][key], samples[5][0][key]) for key in ("rgb", "depth")
    ):
        raise ValueError("No camera displacement")
    negative = path / "negative.sqlite"
    with (
        closing(sqlite3.connect(database)) as db,
        closing(sqlite3.connect(negative)) as target,
    ):
        db.backup(target)
    live = reopen(database, state)
    control_stream = reopen(negative, state)
    visit, final = record(live, 0, shifted, returning=True)
    donor, replaced = record(control_stream, 0, swapped)
    donor_reuse = [sum(d["id"] is not None for d in donor["detections"])]
    samples.append(shifted)
    observations.append(visit)
    shifted_length = len(samples)
    # Replay the positive arm's exact active camera motion on the control.
    # Frames, SQLite writes and predictions remain independent.
    for seq in range(1, 4):
        if not follow_requests or visit["request"] is None:
            break
        request = np.asarray(visit["request"], dtype=float)
        stamp = len(samples)
        fresh = render(stamp, 7, after, request.copy())
        other = render(stamp, 7, replacements, request.copy())
        if not all(
            np.array_equal(s[0]["world_from_camera"], request) for s in (fresh, other)
        ):
            raise ValueError("Camera did not follow the requested pose")
        visit, final = record(live, seq, fresh, returning=True)
        donor, replaced = record(control_stream, seq, other)
        samples.append(fresh)
        observations.append(visit)
        donor_reuse.append(sum(d["id"] is not None for d in donor["detections"]))
    reopen(database, final)
    reopen(negative, replaced)
    result, identity_errors, verified = grade(samples, observations, changed)
    # Grade after capture. Later conflicts cannot erase earlier verified sightings.
    returns = [
        _persistent(samples[:n], observations[:n], changed)
        for n in range(shifted_length, len(samples))
    ]
    returns.append(result)
    initial = returns[0]
    unverified = set()
    returned = {r["preview_id"]: r for r in final["records"] if r["current"]}
    held = 0
    errors = []
    for slot, key in result["pairs"]:
        entry = returned[key]
        m = entry.get("measurement")
        if m is None:
            continue
        # A remembered span is creditable only at the exact original
        # measurement, never another sighting of the same track.
        stamp = m.get("stamp") if isinstance(m, dict) else None
        if type(stamp) is not int or not _valid(m, 0, len(samples) - 1):
            unverified.add(key)
            continue
        source = [
            d.get("observed_surface")
            for d in observations[stamp]["detections"]
            if d["id"] == key
        ]
        if (
            verified[stamp].get(slot) != key
            or len(source) != 1
            or source[0] is None
            or dict(source[0], stamp=stamp) != m
            or not np.array_equal(samples[stamp][2][slot], shifted[2][slot])
        ):
            unverified.add(key)
            continue
        if key in identity_errors:
            continue
        lo, hi = shifted[2][slot]
        errors.append(float(1000 * np.max(np.abs(m["span_m"] - np.subtract(hi, lo)))))
        held += 1
    extra = {}
    if moved_views:
        start = shifted_length - 1
        if exchange_copies:
            replacements = _exchange_copies(after, replacements, changed)
        extra["moved_inspection"] = _inspect_returns(
            samples[start:],
            revisit_previews,
            after,
            replacements,
            render,
            result,
            changed,
            verified[start:],
            moved_views,
        )
        if exchange_copies:
            extra["moved_inspection"]["exchanged_copies"] = len(after) - len(changed)
        if live.inventory() != final or control_stream.inventory() != replaced:
            raise ValueError("Side inspection changed the inventory")
        reopen(database, final)
    motion = {}
    if shuffle_moves:
        motion = {
            "shuffled_moves": True,
            "displacement_errors_mm": _motion_errors(
                result["pairs"],
                observations[-1]["detections"],
                samples[0][2],
                shifted[2],
            ),
        }
    bad = set(identity_errors) | unverified
    return {
        "seed": seed,
        **motion,
        "persistent": result["persistent"],
        "moved": result["moved"],
        "stationary": result["stationary"],
        "visible_all": result["visible_all"],
        "initial": result["initial"],
        "current": len(returned),
        "primary": result["primary"],
        "measured_retained": held,
        "largest_axis_errors_mm": errors,
        "identity_error_ids": sorted(identity_errors),
        "unverified_measurement_ids": sorted(unverified),
        "wrong_or_unverified_ids": sorted(bad),
        **_trajectory(returns),
        "first_shifted": initial["persistent"],
        "first_shifted_moved": initial["moved"],
        "follow_ups": len(donor_reuse) - 1,
        "donor_reuse": sum(donor_reuse),
        "reuse_by_exposure": donor_reuse,
        "donors_visible": sum(b is not None for b in swapped[1]),
        "all_camera_ms": times,
        **extra,
        "passed": not bad
        and not any(donor_reuse)
        and (not moved_views or extra["moved_inspection"]["passed"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--sensor", action="append", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--follow-requests",
        action="store_true",
        help="Honor up to three live requests and repeat the motion on the replacement arm",
    )
    parser.add_argument(
        "--moved-views",
        type=int,
        choices=range(5),
        default=0,
        help="Inspect movers after follow-ups, including separate replacement-only side views",
    )
    parser.add_argument(
        "--exchange-copies",
        action="store_true",
        help="Use other copies of the same designs for side-view replacements",
    )
    parser.add_argument(
        "--shuffle-moves",
        action="store_true",
        help="Move every foreground item to a different random slot and score its displacement",
    )
    parser.add_argument(
        "--recall",
        action="store_true",
        help="Opt in to size-gated nomination of movers the shortlist missed",
    )
    args = parser.parse_args()
    if args.exchange_copies and not args.moved_views:
        parser.error("--exchange-copies requires --moved-views")
    if args.moved_views and not args.follow_requests:
        parser.error("--moved-views requires --follow-requests")
    entries = json.loads(args.manifest.read_text())
    profiles = {r["sha256"]: r["profile"] for r in entries}
    hashes = [sha256(s.read_bytes()).hexdigest() for s in args.sensor]
    if (
        len(profiles) != 10
        or len(set(profiles.values())) != 10
        or len(set(hashes)) != len(hashes)
        or not set(hashes) <= profiles.keys()
    ):
        parser.error("Expected distinct registered cameras from a ten-camera manifest")
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    props = scene["local_props"]
    names = sorted(props.listing())
    # The original and donor fixtures each walk the full catalogue. A cache
    # smaller than the 100-object panel evicts each mesh before its next use.
    props.load = lru_cache(min(len(names), 128))(props.load)
    geometry = sorted(
        sha256(props.load(name).triangles.tobytes()).hexdigest() for name in names
    )
    if len(geometry) != len(set(geometry)):
        parser.error("Catalog contains duplicate geometry")
    catalog = sha256("".join(geometry).encode("ascii")).hexdigest()
    failed = False
    with TemporaryDirectory() as d:
        draw = scene["compile_renderer"](Path(d))
        for i, sensor in enumerate(args.sensor):
            with np.load(sensor, allow_pickle=False) as data:
                k = data["intrinsics"]
            with TemporaryDirectory(dir=d) as path:
                row = run(
                    draw,
                    names,
                    k,
                    args.seed + i,
                    Path(path),
                    follow_requests=args.follow_requests,
                    moved_views=args.moved_views,
                    exchange_copies=args.exchange_copies,
                    shuffle_moves=args.shuffle_moves,
                    recall=args.recall,
                )
            print(
                json.dumps(
                    {
                        **row,
                        "profile": profiles[hashes[i]],
                        "sensor_sha256": hashes[i],
                        "catalog_sha256": catalog,
                        "mesh_count": len(geometry),
                    },
                    allow_nan=False,
                ),
                flush=True,
            )
            failed |= not row["passed"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
