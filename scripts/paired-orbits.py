"""Stage blind orbit pairs. Grade only after local naming has finished."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def panel(left, right):
    for view in (left, right):
        require(view.mode == "RGB" and view.size == (224, 224), "Unexpected orbit size")
    require(left.tobytes() != right.tobytes(), "Repeated exposure")
    image = Image.new("RGB", (456, 224), (127, 127, 127))
    image.paste(left, (0, 0))
    image.paste(right, (232, 0))
    return image


def load_view(folder, key):
    require(Path(key).name == key, "Expected local image")
    with Image.open(folder / "images" / key, formats=("PNG",)) as im:
        pixels = im.convert("RGB")
    require(
        hashlib.sha256(pixels.tobytes()).hexdigest() + ".png" == key,
        "Orbit pixels changed",
    )
    return pixels


def batches(first, other):
    a, b = (
        json.loads((folder / "manifest.json").read_text()) for folder in (first, other)
    )
    require(
        len(a) == len(b) == 20 and len({r["clip"] for r in a}) == 20,
        "Expected 20 clips",
    )
    require(len({r["path"] for r in a + b}) == 40, "Duplicate camera inputs")
    right = {r["clip"]: r for r in b}
    for x, y in zip(a, b, strict=True):
        require(
            all(x[k] == y[k] for k in ("clip", "run", "seed", "native_sha256")),
            "Pair mismatch",
        )
        require(
            x.get("azimuth_offset_deg", 45) == 45 and y["azimuth_offset_deg"] == -45,
            "Unexpected angle",
        )
        view, trial = x["clip"].rsplit("-", 1)
        require(trial in ("0", "1"), "Unknown trial")
        # Trials have disjoint fixtures. Verify both track bindings only at grading.
        rival = right[f"{view}-{1 - int(trial)}"]
        left = load_view(first, x["path"])
        for kind, h in (("paired", y), ("negative", rival)):
            image = panel(left, load_view(other, h["path"]))
            name = hashlib.sha256(image.tobytes()).hexdigest() + ".png"
            yield x["clip"], kind, name, image


def stage(first, other, output, negatives):
    require(not output.exists(), "Use a fresh output path")
    with TemporaryDirectory(dir=output.parent) as folder:
        dest = Path(folder) / "images"
        dest.mkdir()
        for _, kind, key, image in batches(first, other):
            if kind == "paired" or negatives:
                require(not (dest / key).exists(), "Duplicate panel")
                image.save(dest / key)
        dest.rename(output)


def score(rows, key):
    named = [r for r in rows if r[key]]
    eligible = [r for r in named if r["expected"]]
    return {
        "named": len(named),
        "bound": len(eligible),
        "unbound": len(named) - len(eligible),
        "strict": sum(r[key] == r["expected"] for r in eligible),
        "partial": sum(
            bool(set(r[key].split()) & set(r["expected"].split())) for r in eligible
        ),
    }


def negative_metrics(rows):
    """Restrict confirmed mismatches to two bound tracks of different types."""
    by_clip = {r["clip"]: r for r in rows}
    confirmed = []
    for row in rows:
        view, trial = row["clip"].rsplit("-", 1)
        other = by_clip[f"{view}-{1 - int(trial)}"]
        if (
            row["expected"]
            and other["expected"]
            and row["expected"] != other["expected"]
        ):
            confirmed.append(row)
    return {
        "pairs": len(rows),
        "named": sum(r["negative"] is not None for r in rows),
        "confirmed_different": len(confirmed),
        "confirmed_different_named": sum(r["negative"] is not None for r in confirmed),
    }


class _SavedCaptions:
    """Use the exact single-view reports checked by compare(), before aliasing."""

    def __init__(self, path):
        self.text = path.read_text()
        data = json.loads(self.text)
        model = data.get("model_dir")
        require(isinstance(model, str) and model.strip(), "Missing single-view model")
        self.rows = data["results"]

    def read_text(self):
        return self.text


def grade(
    scripts,
    first,
    other,
    root,
    reports,
    first_names,
    other_names,
    names=None,
    negatives=False,
    *,
    guard_panel=False,
    neutral_prompt=False,
    reuse_single=False,
):
    require(reuse_single == (names is None), "Choose --names or --reuse-single")
    require(
        not reuse_single or neutral_prompt, "--reuse-single requires --neutral-prompt"
    )
    require(
        not neutral_prompt or guard_panel, "--neutral-prompt requires --guard-panel"
    )
    if reuse_single:
        first_names, other_names = (
            _SavedCaptions(first_names),
            _SavedCaptions(other_names),
        )
    reference = runpy.run_path(str(scripts / "compare-orbits.py"))["compare"](
        scripts, root, reports, first, first_names, other, other_names
    )
    grader = runpy.run_path(str(scripts / "grade-track-views.py"))
    if not reuse_single:
        data = json.loads(names.read_text())
        prompt = grader["PROMPT" if neutral_prompt else "PAIRED_PROMPT"]
        require(
            data["instruction_sha256"] == hashlib.sha256(prompt.encode()).hexdigest(),
            "Wrong prompt",
        )
        require(
            data["model_dir"] == json.loads(first_names.read_text())["model_dir"],
            "Wrong model",
        )
        require(
            all(item["pixel_size"] == [456, 224] for item in data["results"]),
            "Wrong dimensions",
        )
    index = {}
    views = {}
    withheld = set()
    if guard_panel:
        namer = runpy.run_path(str(scripts / "name-camera-crops.py"))
    for clip, kind, key, image in batches(first, other):
        if kind == "negative" and not negatives:
            continue
        index[key] = (clip, kind)
        if guard_panel:
            halves = namer["split_views"](image)
            if namer["panel_conflict"](*halves):
                withheld.add(key)
            if reuse_single:
                views[key] = tuple(
                    hashlib.sha256(half.tobytes()).hexdigest() + ".png"
                    for half in halves
                )
    require(len(index) == (40 if negatives else 20), "Wrong count")
    if reuse_single:
        singles = first_names.rows + other_names.rows
        answers, _ = grader["_reuse_single_votes"](singles, views, withheld)
    else:
        answers, _ = grader["_captions"](
            data,
            set(index),
            withheld_panels=withheld if guard_panel else None,
            neutral_prompt=neutral_prompt,
        )
    rows = {r["clip"]: r for r in reference["rows"]}
    for key, name in answers.items():
        clip, kind = index[key]
        rows[clip][kind] = name
    reference["metrics"]["paired"] = score(reference["rows"], "paired")
    if negatives:
        reference["negatives"] = negative_metrics(reference["rows"])
    timings = {"paired": reference["metrics"]["paired"]}
    if guard_panel and negatives:
        timings["negative"] = reference["negatives"]
    timing_key = "panel_p50_p95_ms" if neutral_prompt else "model_p50_p95_ms"
    for kind, metrics in timings.items():
        if reuse_single:
            keys = {key for key, (_, arm) in index.items() if arm == kind}
            metrics.update(
                processed=len(keys),
                calls=0,
                reused_votes=2 * len(keys - withheld),
                panel_p50_p95_ms=None,
            )
            continue
        items = [row for row in data["results"] if index[row["path"]][1] == kind]
        ms = [row["elapsed_s"] * 1000 for row in items if row["path"] not in withheld]
        metrics[timing_key] = (
            np.percentile(ms, [50, 95]).round(2).tolist() if ms else None
        )
        if guard_panel:
            metrics.update(
                processed=len(items), calls=len(ms) * (2 if neutral_prompt else 1)
            )
    return reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn in (stage, grade):
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for key in ("first", "other") + (
            ("output",)
            if fn == stage
            else ("scripts", "root", "reports", "first-names", "other-names")
        ):
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--negatives", action="store_true")
        if fn == grade:
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--names", type=Path)
            source.add_argument(
                "--reuse-single",
                action="store_true",
                help="Reuse verified neutral single-view replies on the original panel halves",
            )
            p.add_argument(
                "--guard-panel",
                action="store_true",
                help="Verify withheld panels from the original orbit pixels",
            )
            p.add_argument(
                "--neutral-prompt",
                action="store_true",
                help="Verify independent neutral votes for each admitted panel",
            )
    args = vars(parser.parse_args())
    if args.get("reuse_single") and not args["neutral_prompt"]:
        parser.error("--reuse-single requires --neutral-prompt")
    if args.get("neutral_prompt") and not args["guard_panel"]:
        parser.error("--neutral-prompt requires --guard-panel")
    result = args.pop("fn")(**args)
    if result is not None:
        print(json.dumps(result, indent=2))
