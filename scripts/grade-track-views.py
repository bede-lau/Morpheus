"""Evaluate offline caption proposals without feeding any names back to tracking."""

import argparse
import hashlib
import json
import runpy
import sys
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.caption_backends import PAIRED_PROMPT, PROMPT, normalize

transitions = runpy.run_path(
    str(Path(__file__).with_name("grade-repeat-transitions.py"))
)
replay = transitions["replay"]
prepare = runpy.run_path(str(Path(__file__).with_name("inspect-track-views.py")))[
    "prepare"
]
modes = ("single", "paired", "agreement", "unanimous")


def _word(text):
    return replay["pair"]["words"]([text]).pop()


def _captions(data, expected, *, withheld_panels=None):
    rows = data["results"]
    if (
        not expected
        or type(data["count"]) is not int
        or type(data["errors"]) is not int
        or data["count"] != len(expected)
        or len(rows) != len(expected)
        or {row["path"] for row in rows} != expected
        or data["errors"] != 0
        or data["error"] is not None
    ):
        raise ValueError("Incomplete caption run")
    if withheld_panels is None:
        if "withheld_panels" in data:
            raise ValueError("Guarded captions require explicit panel verification")
    else:
        recorded = data.get("withheld_panels")
        if (
            not withheld_panels <= expected
            or not isinstance(recorded, list)
            or not all(isinstance(key, str) for key in recorded)
            or len(recorded) != len(withheld_panels)
            or {key + ".png" for key in recorded} != withheld_panels
        ):
            raise ValueError("Panel vetoes disagree with recomputed evidence")
    names = {}
    timings = []
    for row in rows:
        name = row["name"]
        elapsed = row["elapsed_s"]
        if (
            not isinstance(name, str)
            or normalize(name) != name
            or row["error"] is not None
            or type(elapsed) not in (float, int)
            or not isfinite(elapsed)
            or not 0 < elapsed <= 1e6
            or row.get("pixels_sha256") != row["path"].removesuffix(".png")
        ):
            raise ValueError("Invalid caption result")
        if withheld_panels is not None and row["path"] in withheld_panels:
            if name != "unknown":
                raise ValueError("Withheld panel cannot have a name")
        else:
            timings.append(elapsed)
        names[row["path"]] = None if name == "unknown" else _word(name)
    stats = {
        "calls": len(timings),
        "median_ms": 1000 * median(timings) if timings else None,
    }
    if withheld_panels is not None:
        stats["processed"] = len(rows)
    return names, stats


def _panel_vetoes(directory, expected):
    """Bind the staged panels to digests independently rebuilt from source frames."""
    namer = runpy.run_path(str(Path(__file__).with_name("name-camera-crops.py")))
    withheld = set()
    for name in sorted(expected):
        with Image.open(directory / name, formats=("PNG",)) as panel:
            if (
                panel.mode != "RGB"
                or panel.size != (456, 224)
                or hashlib.sha256(panel.tobytes()).hexdigest() + ".png" != name
            ):
                raise ValueError("Invalid staged panel pixels")
            if namer["panel_conflict"](*namer["split_views"](panel)):
                withheld.add(name)
    return withheld


def propose(run, singles, panels):
    views = run["views"]
    name = singles[views[0]["crop"]]
    panel = agreement = None
    if run["panel"]:
        panel = panels[run["panel"]]
        if name == singles[views[1]["crop"]]:
            agreement = name
    return {
        "single": name,
        "paired": panel,
        "agreement": agreement,
        "unanimous": agreement if panel == agreement else None,
    }


def _owner(run, display):
    # Truth can reject credit, never select a better view, name or hypothesis.
    slots = set()
    for t in range(run["start"], run["stop"]):
        matched = display[t]
        if matched.count(run["id"]) != 1:
            return None
        slots.add(matched.index(run["id"]))
    return slots.pop() if len(slots) == 1 else None


def score(runs, display, objects, singles, panels):
    totals = {
        kind: Counter(correct=0, wrong=0, withheld=0, unbound_names=0) for kind in modes
    }
    used = set()
    for run in sorted(runs, key=lambda x: (x["stop"], x["start"], x["id"])):
        proposed = propose(run, singles, panels)
        slot = _owner(run, display)
        if slot == 2:
            continue  # Continuous control, not one of the two return targets.
        phase = next(
            (
                key
                for key, window in transitions["phases"].items()
                if run["start"] in window and run["stop"] - 1 in window
            ),
            None,
        )
        for kind, name in proposed.items():
            if name is None:
                continue
            if slot is None or phase is None:
                totals[kind]["unbound_names"] += 1
                continue
            key = (kind, slot, phase)
            if key not in used:
                used.add(key)
                totals[kind][
                    "correct" if name == _word(objects[slot]) else "wrong"
                ] += 1
    for counts in totals.values():
        counts["withheld"] = (
            2 * len(transitions["phases"]) - counts["correct"] - counts["wrong"]
        )
    return totals


def grade(
    root, reports, manifest, single, paired, *, guard_panel=False, panel_dir=None
):
    if guard_panel and panel_dir is None:
        raise ValueError("Guarded grading requires a staged panel directory")
    clips = replay["_population"](root, True)
    if (
        sorted(manifest) != clips
        or sorted(p.stem for p in reports.glob("*.json")) != clips
    ):
        raise ValueError("Clip population mismatch")
    if not single["model_dir"] or single["model_dir"] != paired["model_dir"]:
        raise ValueError("Caption checkpoints differ")
    for data, prompt in ((single, PROMPT), (paired, PAIRED_PROMPT)):
        if (
            data.get("instruction_sha256")
            != hashlib.sha256(prompt.encode()).hexdigest()
        ):
            raise ValueError("Unexpected caption instruction")
    for data, size in ((single, [224, 224]), (paired, [456, 224])):
        if any(row.get("pixel_size") != size for row in data["results"]):
            raise ValueError("Unexpected caption image dimensions")
    cases = {}
    for clip in clips:
        folder = root / clip
        replay["_check_exposures"](folder, independent=True)
        truth = replay["_read"](folder / "truth.json")
        data = replay["_read"](reports / f"{clip}.json")
        if data["clip"] != clip:
            raise ValueError("Report clip mismatch")
        display, _ = replay["_inputs"](data, truth, independent=True)
        runs = prepare(folder, data["rows"])
        if runs != manifest[clip]:
            raise ValueError("Manifest disagrees with displayed pixels")
        cases[clip] = runs, display, truth["objects"]
    all_runs = [r for runs, _, _ in cases.values() for r in runs]
    singles, one = _captions(single, {v["crop"] for r in all_runs for v in r["views"]})
    expected = {r["panel"] for r in all_runs if r["panel"]}
    withheld = _panel_vetoes(panel_dir, expected) if guard_panel else None
    panels, two = _captions(paired, expected, withheld_panels=withheld)
    totals = defaultdict(lambda: defaultdict(Counter))
    for clip, args in cases.items():
        for kind, counts in score(*args, singles, panels).items():
            for key in ("all", clip.partition("-")[0]):
                totals[key][kind].update(counts)
    return {
        "offline": True,
        "runs": len(all_runs),
        "single": one,
        "paired": two,
        "totals": totals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reports", "manifest", "single", "paired"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--guard-panel",
        action="store_true",
        help="Verify guarded nominations against the staged paired/ directory",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            grade(
                args.root,
                args.reports,
                *[
                    replay["_read"](path)
                    for path in (args.manifest, args.single, args.paired)
                ],
                guard_panel=args.guard_panel,
                panel_dir=args.manifest.parent / "paired",
            ),
            allow_nan=False,
            indent=2,
        )
    )
