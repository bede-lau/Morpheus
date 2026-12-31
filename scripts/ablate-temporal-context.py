"""Blind crop × prompt ablation, or pass --centered at all three steps to
compare wide and centered crops with the same temporal prompt.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ARMS = {
    "wide_temporal": ("wide", "temporal"),
    "wide_neutral": ("wide", "neutral"),
    "tight_temporal": ("tight", "temporal"),
    "tight_neutral": ("tight", "neutral"),
}
COMPARISONS = {
    "baseline_to_wide_neutral": ("wide_temporal", "wide_neutral"),
    "baseline_to_tight_temporal": ("wide_temporal", "tight_temporal"),
    "baseline_to_tight_neutral": ("wide_temporal", "tight_neutral"),
    "crop_at_neutral": ("wide_neutral", "tight_neutral"),
    "prompt_at_tight": ("tight_temporal", "tight_neutral"),
}
CENTERED_ARMS = {
    "wide_temporal": ARMS["wide_temporal"],
    "centered_temporal": ("centered", "temporal"),
}
CENTERED_COMPARISONS = {
    "baseline_to_centered_temporal": ("wide_temporal", "centered_temporal"),
}
DELTA_FIELDS = tuple(
    f"{direction}_{outcome}"
    for outcome in ("exact", "wrong", "unbound", "false_acceptance", "abstention")
    for direction in ("gained", "lost")
)


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _paths(root, reports):
    clips = {path.parent.name for path in root.glob("*/[0-9]*.png")}
    paths = {path.stem: path for path in reports.glob("*.json")}
    if not clips or clips != paths.keys():
        raise ValueError("Clip population mismatch")
    return dict(sorted(paths.items()))


def _centered_crop(rgb, box, wide):
    """Restore only missing context around fully in-frame detections."""
    x, y, u, v = box
    h, w = rgb.shape[:2]
    if x < 0 or y < 0 or u > w or v > h:
        return wide
    # Match extract_context_crop's wide extent before clipping to the frame.
    pad = max(8, round(0.35 * max(u - x, v - y)))
    left, top = floor(x) - pad, floor(y) - pad
    right, bottom = ceil(u) + pad, ceil(v) + pad
    if left >= 0 and top >= 0 and right <= w and bottom <= h:
        return wide
    fill = (127, 127, 127)
    canvas = Image.new("RGB", (right - left, bottom - top), fill)
    patch = rgb[max(0, top) : min(h, bottom), max(0, left) : min(w, right)]
    canvas.paste(Image.fromarray(patch), (max(0, -left), max(0, -top)))
    return ImageOps.pad(canvas, wide.size, method=Image.Resampling.BICUBIC, color=fill)


def _paddings(centered):
    return ("wide", "centered" if centered else "tight")


def _prepare(folder, rows, stager, output=None, *, centered=False):
    array = stager["np"].asarray
    read = stager["_read"]
    crop = stager["extract_context_crop"]
    runs = stager["select_quality_views"](
        rows, (array(read(folder, t)) for t in range(len(rows)))
    )
    paddings = _paddings(centered)
    for run in runs:
        for view in run["views"]:
            rgb = array(read(folder, view["frame"]))
            box = view["box"]
            wide = crop(rgb, box)
            alternative = (
                _centered_crop(rgb, box, wide)
                if centered
                else crop(rgb, box, pad_ratio=0.08, min_pad=2)
            )
            for padding, image in zip(paddings, (wide, alternative), strict=True):
                dest = output / padding / "temporal" if output else None
                view[padding] = stager["_write"](dest, image)
        views = run["views"]
        run["duplicate_pixels"] = any(
            len({view[padding] for view in views}) < len(views) for padding in paddings
        )
    return runs


def _projection(manifest, padding, *, include_duplicates=False):
    return {
        clip: [
            {
                "id": run["id"],
                "start": run["start"],
                "stop": run["stop"],
                "views": [
                    {"frame": view["frame"], "box": view["box"], "crop": view[padding]}
                    for view in run["views"]
                    if include_duplicates or not run["duplicate_pixels"]
                ],
            }
            for run in runs
        ]
        for clip, runs in manifest.items()
    }


def _stage(root, reports, output, *, centered=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    paths = _paths(root, reports)
    stager = runpy.run_path(str(HERE / "inspect-track-views.py"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "staged"
        for padding in _paddings(centered):
            (staged / padding / "temporal").mkdir(parents=True)
        manifest = {}
        for clip, path in paths.items():
            report = json.loads(path.read_text())
            if report["clip"] != clip or report["start_frame"] != 0:
                raise ValueError("Mismatched track report")
            manifest[clip] = _prepare(
                root / clip, report["rows"], stager, staged, centered=centered
            )
        _write(staged / "manifest.json", manifest)
        for padding in _paddings(centered):
            _write(staged / padding / "manifest.json", _projection(manifest, padding))
        staged.rename(output)
    return {"clips": len(manifest), "runs": sum(map(len, manifest.values()))}


def _caption(staged, model, output, *, centered=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    arms = CENTERED_ARMS if centered else ARMS
    if not all((staged / p / "manifest.json").is_file() for p in _paddings(centered)):
        raise ValueError("Missing staged manifests for the requested ablation")
    name = runpy.run_path(str(HERE / "name-camera-crops.py"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        captions = Path(temporary) / "captions"
        captions.mkdir()
        for arm, (padding, prompt) in arms.items():
            report = name["run"](
                model,
                staged / padding,
                temporal_context=True,
                neutral_prompt=prompt == "neutral",
            )
            if report["error"] or report["errors"]:
                error = report["error"] or next(
                    row["error"] for row in report["results"] if row["error"]
                )
                raise ValueError(f"{arm}: {error}")
            _write(captions / f"{arm}.json", report)
        captions.rename(output)
    return {"arms": list(arms)}


def _runs(manifest, key):
    flat = ({"clip": clip, **run} for clip, runs in manifest.items() for run in runs)
    return {key(run): run for run in flat}


def _delta(before, after):
    counts = Counter(dict.fromkeys(DELTA_FIELDS, 0))
    transitions = Counter()
    for key, old in before["bound"].items():
        new = after["bound"][key]
        transitions[f"{old}->{new}"] += 1
        if old != new:
            counts[f"gained_{new}"] += 1
            counts[f"lost_{old}"] += 1
    for key, old in before["unbound"].items():
        new = after["unbound"][key]
        counts["gained_unbound"] += new and not old
        counts["lost_unbound"] += old and not new
    for direction in ("gained", "lost"):
        counts[f"{direction}_false_acceptance"] = (
            counts[f"{direction}_unbound"] + counts[f"{direction}_wrong"]
        )
    return counts, transitions


def _grade(root, reports, staged, captions, require_ten, *, centered=False):
    arms = CENTERED_ARMS if centered else ARMS
    contrasts = CENTERED_COMPARISONS if centered else COMPARISONS
    verifier = runpy.run_path(str(HERE / "grade-temporal-context.py"))
    stager = runpy.run_path(str(HERE / "inspect-track-views.py"))
    namer = runpy.run_path(str(HERE / "name-camera-crops.py"))
    read = verifier["_read"]
    paths = _paths(root, reports)
    if list(paths) != verifier["replay"]["_population"](root, require_ten):
        raise ValueError("Clip population mismatch")
    batch, recomputed = {}, {}
    for clip, path in paths.items():
        report = read(path)
        verifier["_validate_report"](report, clip)
        recomputed[clip] = _prepare(
            root / clip, report["rows"], stager, centered=centered
        )
        batch[clip] = report
    if not verifier["_same"](read(staged / "manifest.json"), recomputed):
        raise ValueError("Ablation manifest disagrees with recomputed views")

    groups = {}
    runs_by_clip = {}
    for padding in _paddings(centered):
        expected = _projection(recomputed, padding)
        if not verifier["_same"](read(staged / padding / "manifest.json"), expected):
            raise ValueError(f"{padding} manifest disagrees with shared views")
        all_views = _projection(recomputed, padding, include_duplicates=True)
        verifier["_verify_pixels"](
            staged / padding / "temporal", _runs(all_views, verifier["_key"])
        )
        groups[padding] = _runs(expected, verifier["_key"])
        runs_by_clip[padding] = defaultdict(list)
        for run in groups[padding].values():
            runs_by_clip[padding][run["clip"]].append(run)

    if {path.stem for path in captions.glob("*.json")} != arms.keys():
        raise ValueError("Expected exactly one caption report per ablation arm")
    names, models = {}, set()
    for arm, (padding, prompt) in arms.items():
        data = read(captions / f"{arm}.json")
        instruction = namer[
            "PROMPT" if prompt == "neutral" else "TEMPORAL_CONTEXT_PROMPT"
        ]
        names[arm] = verifier["_verify_captions"](
            data, groups[padding], instruction=instruction
        )
        models.add(data["model_dir"])
    if len(models) != 1:
        raise ValueError("Caption checkpoints differ across ablation arms")

    totals = {arm: defaultdict(Counter) for arm in arms}
    comparisons = {pair: {} for pair in contrasts}
    for clip, report in batch.items():
        truth, display = verifier["_ownership"](root / clip, report)
        decisions = {}
        camera = truth["camera"]
        for arm, (padding, _) in arms.items():
            decisions[arm] = {"unbound": {}}
            counts = verifier["_score"](
                runs_by_clip[padding][clip],
                report["rows"],
                display,
                truth["objects"],
                names[arm],
                decisions=decisions[arm],
            )
            for scope in ("all", camera):
                totals[arm][scope].update(counts)
        for pair, (base, changed) in contrasts.items():
            counts, transitions = _delta(decisions[base], decisions[changed])
            for scope in ("all", camera):
                summary = comparisons[pair].setdefault(
                    scope, {"delta": Counter(), "opportunity_transitions": Counter()}
                )
                summary["delta"].update(counts)
                summary["opportunity_transitions"].update(transitions)
    result = {
        "offline": True,
        "clips": len(batch),
        "shared_duplicate_runs_withheld": sum(
            run["duplicate_pixels"] for runs in recomputed.values() for run in runs
        ),
        "arms": totals,
        "comparisons": {
            pair: {"from": base, "to": changed, "totals": comparisons[pair]}
            for pair, (base, changed) in contrasts.items()
        },
    }
    if centered:
        # Count paired input exposures, excluding shared duplicate runs.
        coverage = Counter(changed=0, unchanged=0)
        for runs in recomputed.values():
            for run in runs:
                if not run["duplicate_pixels"]:
                    for view in run["views"]:
                        changed = view["wide"] != view["centered"]
                        coverage["changed" if changed else "unchanged"] += 1
        result["centered_exposures"] = coverage
    return result


def grade(root, reports, staged, captions, *, require_ten=False, centered=False):
    try:
        return _grade(root, reports, staged, captions, require_ten, centered=centered)
    except (OSError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid ablation evidence: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, paths in (
        ("stage", ("root", "reports", "output")),
        ("caption", ("staged", "model", "output")),
        ("grade", ("root", "reports", "staged", "captions")),
    ):
        command = commands.add_parser(action)
        command.add_argument(
            "--centered",
            action="store_true",
            help="Compare wide vs centered temporal crops. Use on stage, caption and grade.",
        )
        for key in paths:
            command.add_argument("--" + key, type=Path, required=True)
        if action == "grade":
            command.add_argument("--require-ten", action="store_true")
    args = vars(parser.parse_args(argv))
    run = {"stage": _stage, "caption": _caption, "grade": grade}[args.pop("action")]
    try:
        print(json.dumps(run(**args), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, IndexError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
