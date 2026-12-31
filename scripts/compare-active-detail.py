"""Plan causal detail requests and replay paired native/detail captions offline."""

import argparse
import json
import runpy
import sys
from collections import Counter
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipeline.training.replay_detail import read_registered_detail
from pipeline.training.temporal_rgb import _iou
from pipeline.training.track_views import (
    _detection,
    is_occluded_or_low_quality,
    score_crop_quality,
    weak_evidence,
)

ARMS = ("native", "detail")
REQUEST_CAP = 24
RUN_CAP = 2
MIN_GAP = 4
MAX_SHORT_SIDE = 64


def _script(name):
    return runpy.run_path(str(HERE / f"{name}.py"))


def _digest(rgb):
    return sha256(rgb.tobytes()).hexdigest()


def _padded(box, rgb):
    x, y, u, v = box
    pad = max(8, round(0.35 * max(u - x, v - y)))
    h, w = rgb.shape[:2]
    return (
        max(0, floor(x) - pad),
        max(0, floor(y) - pad),
        min(w, ceil(u) + pad),
        min(h, ceil(v) + pad),
    )


def _stable(old, new):
    box, core = new
    if _iou(box, old[0]) < 0.35:
        return False
    diff = core.astype(np.int16) - old[1]
    tiles = diff.reshape(4, 6, 4, 6, 3)
    return (
        np.abs(tiles).mean() <= 22 and np.abs(np.median(tiles, axis=(1, 3))).max() <= 24
    )


def _plan(rows, frames, *, cap=REQUEST_CAP):
    """Yield each observation's requests before consuming the next native frame."""
    active = {}
    requested = 0
    for frame, (row, rgb) in enumerate(zip(rows, frames, strict=True)):
        tracks = {}
        for track in row["tracks"]:
            ident, box = _detection(track, allow_clipped=True)
            if ident in tracks:
                raise ValueError("Duplicate display ID")
            tracks[ident] = box, weak_evidence(track)
        current, requests = {}, []
        for ident, (box, weak) in sorted(tracks.items()):
            quality = score_crop_quality(rgb, box)
            if (
                weak
                or quality["border_clip_ratio"] > 0
                or is_occluded_or_low_quality(quality)
                or any(i != ident and _iou(box, b) > 0 for i, (b, _) in tracks.items())
            ):
                continue
            x, y, u, v = box
            core = cv2.resize(
                rgb[floor(y) : ceil(v), floor(x) : ceil(u)],
                (24, 24),
                interpolation=cv2.INTER_AREA,
            )
            observation = (box, core)
            prior = active.get(ident)
            if prior is None or not _stable(prior[0], observation):
                current[ident] = observation, frame, []
                continue
            _, start, history = prior
            current[ident] = observation, start, history
            if (
                requested < cap
                and len(history) < RUN_CAP
                and min(u - x, v - y) <= MAX_SHORT_SIDE
                and (
                    not history
                    or (
                        frame - history[-1][0] >= MIN_GAP
                        and _iou(box, history[-1][1]) <= 0.90
                    )
                )
            ):
                history.append((frame, box))
                requested += 1
                requests.append(
                    {"id": ident, "start": start, "frame": frame, "box": box}
                )
        yield frame, rgb, current, requests
        active = current


def _validate_report(report, clip):
    if (
        report["clip"] != clip
        or type(report["start_frame"]) is not int
        or report["start_frame"] != 0
        or report.get("independent_trajectory") is not True
        or report.get("mode") != "live"
        or report.get("continuous") is not True
        or report.get("realtime") is not True
        or len(report["rows"]) != 65
    ):
        raise ValueError("Expected a complete independent live report")


def _prepare(folder, report, stager, *, output=None, plan_only=False):
    rows = report["rows"]

    def frames():
        shape = None
        for t in range(len(rows)):
            rgb = np.asarray(stager["_read"](folder, t))
            if shape is not None and shape != rgb.shape:
                raise ValueError("Inconsistent native exposure dimensions")
            shape = rgb.shape
            yield rgb

    runs, plan = {}, []
    for t, rgb, active, requests in _plan(rows, frames()):
        if plan_only:
            plan.extend(requests)
            continue
        for ident, (_, start, _) in active.items():
            run = runs.setdefault(
                (start, ident), {"id": ident, "start": start, "requests": []}
            )
            run["stop"] = t + 1
        for request in requests:
            box = _padded(request["box"], rgb)
            x, y, u, v = request["box"]
            detail, status, digest = read_registered_detail(
                folder, t, rgb, box, (floor(x), floor(y), ceil(u), ceil(v))
            )
            entry = {
                "frame": t,
                "box": request["box"],
                "crop_box": list(box),
                "native_frame_sha256": _digest(rgb),
                "status": status,
            }
            if detail is not None:
                entry["detail_frame_sha256"] = digest
                x, y, u, v = box
                native = rgb[y:v, x:u]
                for arm, pixels in zip(ARMS, (native, detail), strict=True):
                    image = ImageOps.pad(
                        Image.fromarray(pixels),
                        (224, 224),
                        method=Image.Resampling.BICUBIC,
                        color=(127, 127, 127),
                    )
                    dest = output / arm / "temporal" if output is not None else None
                    entry[arm] = {
                        "size": list(pixels.shape[1::-1]),
                        "sha256": _digest(pixels),
                        "crop": stager["_write"](dest, image),
                    }
            runs[request["start"], request["id"]]["requests"].append(entry)
    return plan if plan_only else [runs[key] for key in sorted(runs)]


def _projection(manifest, arm):
    result = {}
    for clip, runs in manifest.items():
        result[clip] = []
        for run in runs:
            paired = [r for r in run["requests"] if r["status"] == "fulfilled"]
            if any(len({r[a]["crop"] for r in paired}) != len(paired) for a in ARMS):
                paired = []
            result[clip].append(
                {
                    "id": run["id"],
                    "start": run["start"],
                    "stop": run["stop"],
                    "views": [
                        {"frame": r["frame"], "box": r["box"], "crop": r[arm]["crop"]}
                        for r in paired
                    ],
                }
            )
    return result


def _prepare_batch(root, reports, ablation, *, output=None, plan_only=False, read=None):
    stager = _script("inspect-track-views")
    batch, manifest = {}, {}
    for clip, path in ablation["_paths"](root, reports).items():
        report = batch[clip] = read(path) if read else json.loads(path.read_text())
        _validate_report(report, clip)
        manifest[clip] = _prepare(
            root / clip, report, stager, output=output, plan_only=plan_only
        )
    return batch, manifest


def stage(root, reports, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    ablation = _script("ablate-temporal-context")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "staged"
        for arm in ARMS:
            (staged / arm / "temporal").mkdir(parents=True)
        _, manifest = _prepare_batch(root, reports, ablation, output=staged)
        ablation["_write"](staged / "manifest.json", manifest)
        for arm in ARMS:
            ablation["_write"](
                staged / arm / "manifest.json", _projection(manifest, arm)
            )
        staged.rename(output)
    return {"clips": len(manifest)}


def caption(staged, model, output, *, baseline_captions=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    namer = _script("name-camera-crops")
    ablation = _script("ablate-temporal-context")
    manifest = json.loads((staged / "manifest.json").read_text())
    model = model.expanduser().resolve()
    for arm in ARMS:
        directory = staged / arm
        expected = _projection(manifest, arm)
        if json.dumps(expected, sort_keys=True) != json.dumps(
            json.loads((directory / "manifest.json").read_text()), sort_keys=True
        ):
            raise ValueError("Caption manifest disagrees with staged pairs")
        for run in namer["_temporal_groups"](directory):
            for view in run["views"]:
                path = directory / "temporal" / view["crop"]
                image = namer["read_pixels"](path)
                if image.size != (224, 224) or _digest(image) != path.stem:
                    raise ValueError("Invalid staged pixels")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "captions"
        dest.mkdir()
        for arm in ARMS:
            if arm == "native" and baseline_captions is not None:
                verify = _script("grade-temporal-context")
                data = verify["_read"](baseline_captions)
                verify["_verify_captions"](
                    data, ablation["_runs"](_projection(manifest, arm), verify["_key"])
                )
                if data["model_dir"] != str(model):
                    raise ValueError("Baseline uses a different checkpoint path")
            else:
                data = namer["run"](model, staged / arm, temporal_context=True)
                if data["error"] or data["errors"]:
                    raise ValueError(f"Captioning failed for {arm}")
            ablation["_write"](dest / f"{arm}.json", data)
        dest.rename(output)
    return {"arms": list(ARMS)}


def _verify_native(root, archive_root, clips):
    if root.resolve() == archive_root.resolve():
        raise ValueError(
            "Native verification requires a separate archived capture root"
        )
    archive_clips = {p.parent.name for p in archive_root.glob("*/truth.json")}
    if archive_clips != set(clips):
        raise ValueError("Archived clip population mismatch")
    expected = {f"{frame}.png" for frame in range(65)}
    for clip in clips:
        regenerated, archived = root / clip, archive_root / clip
        if (regenerated / "truth.json").read_bytes() != (
            archived / "truth.json"
        ).read_bytes():
            raise ValueError(f"Regenerated truth differs: {clip}")
        for folder in (regenerated, archived):
            if {p.name for p in folder.glob("[0-9]*.png")} != expected:
                raise ValueError(f"Expected complete native timeline: {folder}")
        for frame in range(65):
            name = f"{frame}.png"
            with (
                Image.open(regenerated / name, formats=("PNG",)) as actual,
                Image.open(archived / name, formats=("PNG",)) as original,
            ):
                if (
                    actual.mode != "RGB"
                    or original.mode != "RGB"
                    or actual.size != original.size
                    or _digest(actual) != _digest(original)
                ):
                    raise ValueError(f"Regenerated native pixels differ: {clip}/{name}")


def _grade(root, reports, staged, captions, archive_root):
    verify = _script("grade-temporal-context")
    ablation = _script("ablate-temporal-context")
    read, key = verify["_read"], verify["_key"]
    if archive_root is not None:
        _verify_native(root, archive_root, ablation["_paths"](root, reports))
    batch, manifest = _prepare_batch(root, reports, ablation, read=read)
    if list(batch) != verify["replay"]["_population"](root, False):
        raise ValueError("Clip population mismatch")
    if not verify["_same"](read(staged / "manifest.json"), manifest):
        raise ValueError("Stale or mismatched detail provenance")
    projections, names, models = {}, {}, set()
    for arm in ARMS:
        directory = staged / arm
        projected = projections[arm] = _projection(manifest, arm)
        if not verify["_same"](read(directory / "manifest.json"), projected):
            raise ValueError("Caption manifest disagrees with recomputed pairs")
        runs = ablation["_runs"](projected, key)
        verify["_verify_pixels"](directory / "temporal", runs)
        data = read(captions / f"{arm}.json")
        names[arm] = verify["_verify_captions"](data, runs)
        models.add(data["model_dir"])
    if len(models) != 1:
        raise ValueError("Caption checkpoint paths differ")
    totals = {}
    for clip, report in batch.items():
        truth, display = verify["_ownership"](root / clip, report)
        decisions, fields = {}, {}
        for arm in ARMS:
            decisions[arm] = {"unbound": {}}
            fields[arm] = verify["_score"](
                [{"clip": clip, **run} for run in projections[arm][clip]],
                report["rows"],
                display,
                truth["objects"],
                names[arm],
                decisions=decisions[arm],
            )
        costs = Counter(
            dict.fromkeys(
                (
                    "planned",
                    "fulfilled",
                    "rejected",
                    "absent",
                    "invalid_resolution_or_file",
                    "misregistered",
                    "no_independent_detail",
                ),
                0,
            )
        )
        for run in manifest[clip]:
            for request in run["requests"]:
                costs["planned"] += 1
                costs[request["status"]] += 1
        costs["rejected"] = costs["planned"] - costs["fulfilled"]
        costs["request_budget"] = REQUEST_CAP
        costs["detail_crops_captioned"] = sum(
            len(r["views"]) for r in projections["detail"][clip]
        )
        fields["requests"] = costs
        fields["delta"], fields["opportunity_transitions"] = ablation["_delta"](
            decisions["native"], decisions["detail"]
        )
        for scope in ("all", truth["camera"]):
            summary = totals.setdefault(scope, {})
            for field, counts in fields.items():
                summary.setdefault(field, Counter()).update(counts)
    return {"offline": True, "clips": len(batch), "totals": totals}


def grade(root, reports, staged, captions, *, archive_root=None):
    try:
        return _grade(root, reports, staged, captions, archive_root)
    except (OSError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid active detail evidence: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, paths in (
        ("plan", ("root", "reports")),
        ("stage", ("root", "reports", "output")),
        ("caption", ("staged", "model", "output")),
        ("grade", ("root", "reports", "staged", "captions")),
    ):
        command = commands.add_parser(action)
        for path in paths:
            command.add_argument(f"--{path}", type=Path, required=True)
        if action == "caption":
            command.add_argument("--baseline-captions", type=Path)
        if action == "grade":
            command.add_argument(
                "--archive-root",
                type=Path,
                help="Verify regenerated native pixels and truth against this capture root",
            )
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    result = (
        _prepare_batch(
            **args, ablation=_script("ablate-temporal-context"), plan_only=True
        )[1]
        if action == "plan"
        else globals()[action](**args)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
