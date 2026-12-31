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


def _captions(data, expected, *, withheld_panels=None, neutral_prompt=False):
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
    if neutral_prompt:
        if (
            withheld_panels is None
            or data.get("instruction_sha256")
            != hashlib.sha256(PROMPT.encode()).hexdigest()
        ):
            raise ValueError("Expected guarded neutral panel captions")
        normalise_vote = runpy.run_path(
            str(Path(__file__).with_name("name-camera-crops.py"))
        )["normalize_offline"]
    elif "caption_calls" in data or any("votes" in row for row in rows):
        raise ValueError("Unexpected per-view votes in a single-call report")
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
        withheld = withheld_panels is not None and row["path"] in withheld_panels
        if neutral_prompt:
            votes = row.get("votes")
            if (
                not isinstance(votes, list)
                or len(votes) != (0 if withheld else 2)
                or any(not isinstance(v, str) or normalise_vote(v) != v for v in votes)
            ):
                raise ValueError("Invalid neutral panel votes")
            agreed = votes[0] if votes and votes[0] == votes[1] else "unknown"
            if name != agreed:
                raise ValueError("Panel nomination disagrees with its votes")
        if withheld:
            if name != "unknown":
                raise ValueError("Withheld panel cannot have a name")
        else:
            timings.append(elapsed)
        names[row["path"]] = None if name == "unknown" else _word(name)
    calls = len(timings) * (2 if neutral_prompt else 1)
    if neutral_prompt and (
        type(data.get("caption_calls")) is not int or data["caption_calls"] != calls
    ):
        raise ValueError("Incorrect neutral panel call count")
    latency = "median_panel_ms" if neutral_prompt else "median_ms"
    stats = {"calls": calls, latency: 1000 * median(timings) if timings else None}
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


def _reuse_single_votes(rows, views, withheld):
    """Replay verified single captions for the exact RGB halves, before aliasing."""
    if not views:
        raise ValueError("Incomplete caption run")
    namer = runpy.run_path(str(Path(__file__).with_name("name-camera-crops.py")))
    raw = {row["path"]: row["name"] for row in rows}
    if len(raw) != len(rows) or any(
        namer["normalize_offline"](name) != name for name in raw.values()
    ):
        raise ValueError("Invalid neutral single votes")
    answers = {}
    for panel, (left, right) in views.items():
        if panel in withheld:
            answers[panel] = None
            continue
        name = namer["agree_temporal_names"]([raw[left], raw[right]])
        answers[panel] = None if name == "unknown" else _word(name)
    return answers, {
        "calls": 0,
        "processed": len(views),
        "reused_votes": 2 * (len(views) - len(withheld)),
        "median_panel_ms": None,
    }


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
    root,
    reports,
    manifest,
    single,
    paired,
    *,
    guard_panel=False,
    panel_dir=None,
    neutral_prompt=False,
    reuse_single=False,
):
    if reuse_single:
        if paired is not None or not neutral_prompt:
            raise ValueError("Expected neutral grading without paired captions")
        model = single.get("model_dir")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Missing single-view model")
    if neutral_prompt and not guard_panel:
        raise ValueError("Neutral panel grading requires the panel guard")
    if guard_panel and panel_dir is None:
        raise ValueError("Guarded grading requires a staged panel directory")
    clips = replay["_population"](root, True)
    if (
        sorted(manifest) != clips
        or sorted(p.stem for p in reports.glob("*.json")) != clips
    ):
        raise ValueError("Clip population mismatch")
    if not single["model_dir"] or (
        not reuse_single and single["model_dir"] != paired["model_dir"]
    ):
        raise ValueError("Caption checkpoints differ")
    inputs = [(single, PROMPT, [224, 224])]
    if not reuse_single:
        inputs.append((paired, PROMPT if neutral_prompt else PAIRED_PROMPT, [456, 224]))
    for data, prompt, size in inputs:
        if (
            data.get("instruction_sha256")
            != hashlib.sha256(prompt.encode()).hexdigest()
        ):
            raise ValueError("Unexpected caption instruction")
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
    if reuse_single:
        # prepare() rebuilt these ordered crop and panel digests from the frames.
        views = {
            r["panel"]: tuple(v["crop"] for v in r["views"])
            for r in all_runs
            if r["panel"]
        }
        panels, two = _reuse_single_votes(single["results"], views, withheld)
    else:
        panels, two = _captions(
            paired, expected, withheld_panels=withheld, neutral_prompt=neutral_prompt
        )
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
    for key in ("root", "reports", "manifest", "single"):
        parser.add_argument("--" + key, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--paired", type=Path)
    source.add_argument(
        "--reuse-single",
        action="store_true",
        help="Replay verified single votes for guarded neutral panels. This adds no independent evidence.",
    )
    parser.add_argument(
        "--guard-panel",
        action="store_true",
        help="Verify guarded nominations against the staged paired/ directory",
    )
    parser.add_argument(
        "--neutral-prompt",
        action="store_true",
        help="Require two neutral votes per admitted panel and verify exact agreement",
    )
    args = parser.parse_args()
    if args.reuse_single and not args.neutral_prompt:
        parser.error("--reuse-single requires --neutral-prompt")
    if args.neutral_prompt and not args.guard_panel:
        parser.error("--neutral-prompt requires --guard-panel")
    print(
        json.dumps(
            grade(
                args.root,
                args.reports,
                replay["_read"](args.manifest),
                replay["_read"](args.single),
                None if args.reuse_single else replay["_read"](args.paired),
                reuse_single=args.reuse_single,
                guard_panel=args.guard_panel,
                neutral_prompt=args.neutral_prompt,
                panel_dir=args.manifest.parent / "paired",
            ),
            allow_nan=False,
            indent=2,
        )
    )
