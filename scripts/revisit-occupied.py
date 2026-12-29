"""Repeat a real RGB sequence backwards to stress memory across a second gap.

The reverse leg reuses old exposures and provides no independent evidence of
novelty or robustness to unseen views. Both returns refer to the same IDs at
frame 22. Neither numerically agreeing with a new ID nor returning to a new
ID from the first window counts as original identity recovery.

Use --independent for a separately rendered 65-frame trajectory with the
same visibility schedule and unique per-frame camera offsets. This tests
new camera views, not novelty of the object instances.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

audit = runpy.run_path(str(Path(__file__).with_name("grade-return-memory.py")))
pair = audit["pair"]
schedule = audit["base"]["schedule"]
LEAVE, BACK, COUNT = audit["LEAVE"], audit["BACK"], audit["COUNT"]
ORDER = [*range(COUNT), *range(COUNT - 2, schedule["ENTRIES"][2] - 1, -1)]
WINDOWS = {
    "first": range(BACK, ORDER.index(BACK, COUNT) + 1),
    "second": range(ORDER.index(LEAVE - 1, COUNT), len(ORDER)),
}
REPLAY = {
    "source_frames": ORDER,
    "repeated_exposures": True,
    "independent_novelty_evidence": False,
}


def _read(path):
    return json.loads(path.read_text(), object_pairs_hook=audit["_unique"])


def _validate(truth, clip, *, replay, independent=False):
    camera = truth["camera"]
    frames = truth["frames"]
    if independent:
        offsets = truth.get("camera_offsets")
        if (
            not replay
            or "replay" in truth
            or truth.get("independent_trajectory") is not True
            or truth.get("second_return_frame") != WINDOWS["second"].start
            or not isinstance(offsets, list)
            or len(offsets) != len(ORDER)
            or any(type(v) not in (int, float) or not isfinite(v) for v in offsets)
            or any(a >= b for a, b in pairwise(offsets))
        ):
            raise ValueError(
                "Expected strictly increasing offsets for a fresh two-gap trajectory"
            )
    elif truth.get("independent_trajectory"):
        raise ValueError("Independent camera trajectories require explicit opt-in")
    if (
        camera not in pair["CAMERAS"]
        or clip not in {f"{camera}-0", f"{camera}-1"}
        or truth.get("continuous_distractor") is not True
        or truth.get("relocated") is not True
        or truth.get("replacements")
        or truth.get("stationary")
        or truth.get("return_frame") != BACK
        or len(truth["objects"]) != 3
        or len(pair["words"](truth["objects"])) != 3
        or len(frames) != (len(ORDER) if replay else COUNT)
        or (replay and not independent and truth.get("replay") != REPLAY)
        or (not replay and "replay" in truth)
    ):
        raise ValueError(
            "Expected a complete original occupied clip"
            if not replay
            else "Invalid repeat replay"
        )
    for t, boxes in enumerate(frames):
        source = ORDER[t]
        if (
            len(boxes) != 3
            or (not independent and boxes != frames[source])
            or any(
                (box is not None)
                != schedule["visible"](source, i, BACK, continuous_distractor=True)
                or box is not None
                and not pair["_valid_box"](box)
                for i, box in enumerate(boxes)
            )
        ):
            raise ValueError(f"Inconsistent visibility or repeated box at frame {t}")


def _population(root, require_ten):
    clips = {p.parent.name for p in root.glob("*/truth.json")}
    if not clips or (
        require_ten and clips != {f"{c}-{i}" for c in pair["CAMERAS"] for i in (0, 1)}
    ):
        raise ValueError("Incomplete replay set")
    return sorted(clips)


def build(source, root, *, require_ten=False):
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    clips = _population(source, require_ten)
    with TemporaryDirectory(dir=root.parent) as tmp:
        out = Path(tmp) / "clips"
        out.mkdir()
        for clip in clips:
            src = source / clip
            truth = _read(src / "truth.json")
            _validate(truth, clip, replay=False)
            if {p.name for p in src.glob("[0-9]*.png")} != {
                f"{i}.png" for i in range(COUNT)
            }:
                raise ValueError("Incomplete source images")
            size = None
            for i in range(COUNT):
                with Image.open(src / f"{i}.png") as im:
                    size = size or im.size
                    if (
                        im.format != "PNG"
                        or im.mode != "RGB"
                        or im.size != size
                        or any(
                            b and (b[2] > size[0] or b[3] > size[1])
                            for b in truth["frames"][i]
                        )
                    ):
                        raise ValueError("Inconsistent RGB frame")
                    im.verify()
            dest = out / clip
            dest.mkdir()
            for t, i in enumerate(ORDER):
                (dest / f"{t}.png").symlink_to((src / f"{i}.png").resolve(strict=True))
            truth.update(replay=REPLAY, frames=[truth["frames"][i] for i in ORDER])
            (dest / "truth.json").write_text(json.dumps(truth, allow_nan=False))
        out.rename(root)
    return {
        "clips": len(clips),
        "frames_per_clip": len(ORDER),
        "repeated_per_clip": len(ORDER) - COUNT,
    }


def _inputs(data, truth, *, independent=False):
    if isinstance(data, list):
        report, memory = data
        if "current_memory" in report:
            raise ValueError("Ambiguous memory source")
    else:
        report, memory = data, data.get("current_memory")
    _validate(truth, report["clip"], replay=True, independent=independent)
    if report.get("independent_trajectory", False) is not independent:
        raise ValueError("Report trajectory does not match the requested mode")
    rows = report["rows"]
    if (
        not isinstance(memory, dict)
        or set(memory) != {str(i) for i in range(len(ORDER))}
        or len(rows) != len(ORDER)
        or report["camera"] != truth["camera"]
        or report.get("start_frame", 0) != 0
        or report["mode"] != "live"
        or report["realtime"] is not True
        or report["continuous"] is not True
    ):
        raise ValueError("Expected a complete synchronized live replay")
    display = audit["_assign"](rows, truth["frames"])
    if any(row.get("matched") != ids for row, ids in zip(rows, display, strict=True)):
        raise ValueError("Displayed assignments disagree with boxes")
    current = audit["_assign"](
        [memory[str(i)] for i in range(len(ORDER))], truth["frames"]
    )
    return display, current


def _stream(c, name, ids):
    owners = {}
    last = {}
    for t, row in enumerate(ids):
        for i, key in enumerate(row):
            if key is None:
                continue
            wrong = owners.setdefault(key, i) != i
            switched = i in last and last[i] != key
            last[i] = key
            if i == 2:
                continue
            for window, times in WINDOWS.items():
                if t in times:
                    prefix = f"{window}_{name}_"
                    c[prefix + "wrong_owner_frames"] += wrong
                    c[prefix + "switches"] += switched
    control = ids[LEAVE - 1][2]
    c[name + "_control_sustained"] += control is not None and all(
        row[2] == control for row in ids[LEAVE:]
    )
    for window, times in WINDOWS.items():
        prefix = f"{window}_{name}_"
        c[prefix + "wrong_owner_frames"] += 0
        c[prefix + "switches"] += 0
        for j in range(2):
            old = ids[LEAVE - 1][j]
            sequence = [ids[t][j] for t in times]
            c[prefix + "missed_frames"] += sequence.count(None)
            c[prefix + "unreferenced_frames"] += sum(
                key is not None and old is None for key in sequence
            )
            c[prefix + "wrong_id_frames"] += sum(
                key is not None and old is not None and key != old for key in sequence
            )
            c[prefix + "immediate"] += old is not None and sequence[0] == old
            c[prefix + "final"] += old is not None and sequence[-1] == old
            c[prefix + "sustained"] += old is not None and all(
                key == old for key in sequence
            )


def grade(data, truth, *, independent=False):
    display, memory = _inputs(data, truth, independent=independent)
    c = Counter(clips=1, targets=2)
    _stream(c, "display", display)
    _stream(c, "memory", memory)
    for j in range(2):
        old = display[LEAVE - 1][j]
        agreed = old is not None and memory[LEAVE - 1][j] == old
        c["before_agreed"] += agreed
        both = True
        for window, times in WINDOWS.items():
            matched = [agreed and display[t][j] == memory[t][j] == old for t in times]
            c[window + "_opportunities"] += len(times)
            c[window + "_mismatch_frames"] += sum(
                display[t][j] != memory[t][j] for t in times
            )
            # Disjoint categories. A positive contradiction takes precedence
            # over a missing observation on the other stream.
            wrong = sum(
                agreed
                and (
                    display[t][j] not in (None, old) or memory[t][j] not in (None, old)
                )
                for t in times
            )
            c[window + "_joint_correct_frames"] += sum(matched)
            c[window + "_joint_wrong_id_frames"] += wrong
            c[window + "_joint_missed_frames"] += (
                (len(times) - wrong - sum(matched)) if agreed else 0
            )
            c[window + "_joint_unreferenced_frames"] += 0 if agreed else len(times)
            c[window + "_joint_immediate"] += matched[0]
            c[window + "_joint_final"] += matched[-1]
            c[window + "_joint_sustained"] += all(matched)
            both &= all(matched)
        c["joint_both_sustained"] += both
    return c


def _check_exposures(folder, *, independent=False):
    if {p.name for p in folder.glob("[0-9]*.png")} != {
        f"{i}.png" for i in range(len(ORDER))
    }:
        raise ValueError("Expected a complete 65-frame sequence")
    if independent:
        truth = _read(folder / "truth.json")
        _validate(truth, folder.name, replay=True, independent=True)
        seen = set()
        size = None
        for i in range(len(ORDER)):
            path = folder / f"{i}.png"
            info = path.stat()
            key = (info.st_dev, info.st_ino)
            if not path.is_file() or key in seen:
                raise ValueError("Expected a distinct image file for each pose")
            seen.add(key)
            with Image.open(path) as im:
                size = size or im.size
                if (
                    im.format != "PNG"
                    or im.mode != "RGB"
                    or im.size != size
                    or any(
                        box and (box[2] > size[0] or box[3] > size[1])
                        for box in truth["frames"][i]
                    )
                ):
                    raise ValueError("Invalid independent RGB exposure")
                im.verify()
        return
    if any(
        not (folder / f"{i}.png").samefile(folder / f"{ORDER[i]}.png")
        for i in range(COUNT, len(ORDER))
    ):
        raise ValueError("Unverified replay files or repeated exposures")


def _runtime():
    return runpy.run_path(str(Path(__file__).with_name("benchmark-name-transfer.py")))


def replay(root, seed, output, *, require_ten=False, independent=False):
    """Alternate treatments without sending any evaluator labels to the tracker."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    clips = _population(root, require_ten)
    for clip in clips:
        camera, _, index = clip.partition("-")
        if camera not in pair["CAMERAS"] or index not in ("0", "1"):
            raise ValueError("Expected a camera-prefixed clip folder")
        _check_exposures(root / clip, independent=independent)
    runtime = _runtime()
    labels = runtime["grade"]["_seed"](seed)
    runtime["cv2"].setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    db = output / "empty.sqlite"
    runtime["VocabularyDiscovery"](db, source="initialization")
    digest, origins, _ = runtime["grade"]["_snapshot"](db)
    snapshot = db.read_bytes()
    if origins or sha256(snapshot).hexdigest() != digest:
        raise ValueError("Expected a frozen empty gallery")
    arms = ("empty", "temporal")
    for arm in arms:
        (output / arm).mkdir()
    detector = runtime["object_proposals"].compact_detector()
    encoder = runtime["FastEmbedding"]()
    try:
        encoder.warmup()
        bank = runtime["OpenVocabulary"](encoder, labels)
        for n, clip in enumerate(clips):
            camera = clip.partition("-")[0]
            for arm in arms if n % 2 == 0 else reversed(arms):
                report = runtime["replay"](
                    root / clip,
                    snapshot,
                    bank,
                    encoder,
                    detector,
                    camera,
                    temporal_pairs=arm == "temporal",
                    audit_memory=True,
                )
                if independent:
                    report["independent_trajectory"] = True
                (output / arm / f"{clip}.json").write_text(
                    json.dumps(report, allow_nan=False)
                )
            print(n + 1, len(clips), clip, flush=True)
    finally:
        encoder.close()
    return {"clips": len(clips), "reports": 2 * len(clips), "snapshot_sha256": digest}


def grade_files(root, reports, *, require_ten=False, independent=False):
    clips = _population(root, require_ten)
    if clips != sorted(p.stem for p in reports.glob("*.json")):
        raise ValueError("Expected one report per replay clip")
    totals = defaultdict(Counter)
    for clip in clips:
        folder = root / clip
        _check_exposures(folder, independent=independent)
        truth = _read(folder / "truth.json")
        data = _read(reports / f"{clip}.json")
        report = data[0] if isinstance(data, list) else data
        if report["clip"] != clip:
            raise ValueError("Mismatched clip")
        counts = grade(data, truth, independent=independent)
        totals["all"].update(counts)
        totals[truth["camera"]].update(counts)
    return dict(totals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    actions = {"build": build, "grade": grade_files, "replay": replay}
    for name in actions:
        cmd = subs.add_parser(name)
        cmd.add_argument("--root", type=Path, required=True)
        if name == "replay":
            cmd.add_argument("--seed", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
        else:
            cmd.add_argument(
                "--source" if name == "build" else "--reports", type=Path, required=True
            )
        if name != "build":
            cmd.add_argument(
                "--independent",
                action="store_true",
                help="Require distinct render files and a unique camera pose at every step",
            )
        cmd.add_argument("--require-ten", action="store_true")
    args = vars(parser.parse_args(argv))
    fn = actions[args.pop("action")]
    print(json.dumps(fn(**args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
