"""Replace both targets after a real return and a second six-frame absence.

The 65-frame matched path follows the positive replay exactly, using the
replacement donor at source frames 22 down to 14. The opt-in forward tail
instead uses occupied replacement frames 29 to 39, with a camera jump from
source 23 to 29. The two designs must be scored separately. Repeated views
provide no fresh novelty evidence. Keep all source folders in place.

With --independent, use two direct render-two-gaps.py captures with matching
camera offsets, unchanged third control and disjoint target pairs. This RGB
test validates renderer metadata and gap pixels. It has no measured depth.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
repeat = runpy.run_path(str(HERE / "revisit-occupied.py"))
occupied = runpy.run_path(str(HERE / "build-occupied-replacements.py"))
audit = repeat["audit"]
pair = repeat["pair"]
read = repeat["_read"]
FIRST = repeat["WINDOWS"]["first"]
CUT = repeat["WINDOWS"]["second"].start
BACK = repeat["BACK"]
COUNT = repeat["COUNT"]


def _schedule(forward, independent=False):
    if independent and forward:
        raise ValueError("A fresh camera sweep cannot use the replay tail")
    if independent:
        return {
            "source_frames": list(range(len(repeat["ORDER"]))),
            "replacement_frame": CUT,
            "forward_tail": False,
            "camera_jump": None,
            "independent_trajectory": True,
            "independent_novelty_evidence": False,
        }
    return {
        "source_frames": repeat["ORDER"][:CUT]
        + (list(range(BACK, COUNT)) if forward else repeat["ORDER"][CUT:]),
        "replacement_frame": CUT,
        "forward_tail": forward,
        "camera_jump": [23, 29] if forward else None,
        "independent_novelty_evidence": False,
    }


def _source(first, negative, temp):
    # Recover the actual alternate render, including its pre-swap views.
    donor = (negative / f"{BACK}.png").resolve(strict=True).parent
    if donor.name != first.name or donor.resolve() == first.resolve():
        raise ValueError("Expected a distinct registered donor for the same clip")
    camera = first.name.partition("-")[0]
    original = read(first / "truth.json")
    repeat["_validate"](original, first.name, replay=False)
    # Revalidate native and detail frames, calibrated RGB-D, gap appearance
    # and all control boxes. Never trust a splice based on filenames alone.
    occupied["join"](first, donor, temp, camera)
    negative_truth = read(negative / "truth.json")
    if read(temp / "truth.json") != negative_truth or any(
        not (negative / p.name).samefile(p)
        for p in temp.iterdir()
        if p.name != "truth.json"
    ):
        raise ValueError("Replacement source does not reproduce the paired capture")
    return donor, original, read(donor / "truth.json"), negative_truth["objects"]


def _fresh_source(first, donor):
    if first.name != donor.name or first.resolve() == donor.resolve():
        raise ValueError("Expected distinct captures of the same camera and set")
    for folder in (first, donor):
        repeat["_check_exposures"](folder, independent=True)
    a, b = (read(folder / "truth.json") for folder in (first, donor))
    names = a["objects"] + b["objects"][:2]
    keys = ("camera", "seed", "miniature", "textured", "camera_offsets")
    if (
        any(a.get(k) != b.get(k) for k in keys)
        or any(
            type(r.get("seed")) is not int
            or type(r.get("textured")) is not bool
            or type(r.get("miniature")) is not bool
            for r in (a, b)
        )
        or a["objects"][2] != b["objects"][2]
        or len(pair["words"](names)) != 5
    ):
        raise ValueError(
            "Unregistered camera sweep, changed control or repeated object"
        )
    changed = set()
    for t, (left, right) in enumerate(zip(a["frames"], b["frames"], strict=True)):
        if any(
            (folder / f"{t}.png").resolve(strict=True).parent != folder.resolve()
            for folder in (first, donor)
        ):
            raise ValueError(f"Unexpected source frame link at {first.name} frame {t}")
        if left[2] != right[2]:
            raise ValueError(f"Control box changed at {first.name} frame {t}")
        gap = repeat["LEAVE"] <= t < BACK or FIRST.stop <= t < CUT
        if not gap and t < CUT:
            continue
        old, new = (occupied["_rgb"](folder / f"{t}.png") for folder in (first, donor))
        if old.shape != new.shape:
            raise ValueError("Capture resolution changed")
        # Preserve the original occupied benchmark's two-level 8-bit MAE
        # tolerance. The full image is comparable only during the gaps.
        x, y, u, v = left[2]
        delta = abs(old.astype("int16") - new)
        control = delta[y:v, x:u].mean()
        if t >= CUT:
            for j, (left_x, top, right_x, bottom) in enumerate(right[:2]):
                # Relabelled copies cannot supply negative evidence. Require
                # a change beyond the gap noise tolerance for each new slot.
                if delta[top:bottom, left_x:right_x].mean() > 2:
                    changed.add(j)
        if control > 2 or (gap and delta.mean() > 2):
            raise ValueError(
                f"Appearance changed at {first.name} frame {t}: control {control:.3f}, scene {delta.mean():.3f}"
            )
    if len(changed) != 2:
        raise ValueError("Expected a visual change for each replacement")
    return donor, a, b, names


def _fresh_truth(a, b, names):
    frames = [row + [None, None] for row in a["frames"][:CUT]]
    frames.extend([None, None, z, x, y] for x, y, z in b["frames"][CUT:])
    return dict(
        a,
        objects=names,
        frames=frames,
        replacements=True,
        second_gap=_schedule(False, True),
    )


def build(
    source,
    replacements,
    root,
    *,
    require_ten=False,
    forward_tail=False,
    independent=False,
):
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    clips = repeat["_population"](source, require_ten)
    if clips != repeat["_population"](replacements, require_ten):
        raise ValueError("Expected identical clip populations")
    schedule = _schedule(forward_tail, independent)
    with TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp) / "clips"
        staged.mkdir()
        for clip in clips:
            first = source / clip
            if independent:
                donor, a, b, names = _fresh_source(first, replacements / clip)
            else:
                donor, a, b, names = _source(
                    first, replacements / clip, Path(tmp) / clip
                )
            dest = staged / clip
            dest.mkdir()
            frames = []
            for t, k in enumerate(schedule["source_frames"]):
                if t < CUT:
                    path = first
                    boxes = a["frames"][k] + [None, None]
                else:
                    path = donor
                    x, y, control = b["frames"][k]
                    boxes = [None, None, control, x, y]
                frames.append(boxes)
                (dest / f"{t}.png").symlink_to((path / f"{k}.png").resolve(strict=True))
            truth = dict(
                a, objects=names, frames=frames, replacements=True, second_gap=schedule
            )
            (dest / "truth.json").write_text(json.dumps(truth, allow_nan=False))
        staged.rename(root)
    return {
        "clips": len(clips),
        "frames_per_clip": len(schedule["source_frames"]),
        "camera_jump": schedule["camera_jump"],
    }


def _population(root, require_ten, *, independent=False):
    clips = repeat["_population"](root, require_ten)
    lengths = set()
    for clip in clips:
        camera, _, index = clip.partition("-")
        folder = root / clip
        names = {p.name for p in folder.glob("[0-9]*.png")}
        lengths.add(len(names))
        if (
            camera not in pair["CAMERAS"]
            or index not in ("0", "1")
            or len(names) not in (len(repeat["ORDER"]), CUT + COUNT - BACK)
            or names != {f"{i}.png" for i in range(len(names))}
        ):
            raise ValueError("Invalid second-gap replay files")
        # Check frame order without opening object metadata before inference.
        original = (folder / "0.png").resolve(strict=True).parent
        donor = (folder / f"{CUT}.png").resolve(strict=True).parent
        order = _schedule(len(names) != len(repeat["ORDER"]), independent)[
            "source_frames"
        ]
        if independent:
            seen = set()
            for t in order:
                path = folder / f"{t}.png"
                info = path.stat()
                key = (info.st_dev, info.st_ino)
                if (
                    not path.is_file()
                    or key in seen
                    or path.resolve(strict=True).name != f"{t}.png"
                ):
                    raise ValueError("Expected fresh registered exposures")
                seen.add(key)
        if (
            original == donor
            or original.name != clip
            or donor.name != clip
            or any(
                not (folder / f"{t}.png").samefile(
                    (original if t < CUT else donor) / f"{k}.png"
                )
                for t, k in enumerate(order)
            )
        ):
            raise ValueError("Invalid source or frame provenance")
    if len(lengths) != 1:
        raise ValueError("Cannot pool matched and forward-tail replays")
    return clips


def replay(root, seed, output, *, require_ten=False, independent=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    clips = _population(root, require_ten, independent=independent)
    runtime = repeat["_runtime"]()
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
        for i, clip in enumerate(clips):
            for arm in arms if i % 2 == 0 else reversed(arms):
                report = runtime["replay"](
                    root / clip,
                    snapshot,
                    bank,
                    encoder,
                    detector,
                    clip.partition("-")[0],
                    temporal_pairs=arm == "temporal",
                    audit_memory=True,
                )
                if independent:
                    report["independent_trajectory"] = True
                    report["second_gap_replacements"] = True
                (output / arm / f"{clip}.json").write_text(
                    json.dumps(report, allow_nan=False)
                )
            print(i + 1, len(clips), clip, flush=True)
    finally:
        encoder.close()
    return {"clips": len(clips), "snapshot_sha256": digest}


def _inputs(data, truth, *, independent=False):
    if isinstance(data, list):
        report, memory = data
        if "current_memory" in report:
            raise ValueError("Ambiguous memory")
    else:
        report, memory = data, data.get("current_memory")
    frames = truth["frames"]
    meta = truth.get("second_gap", {})
    forward = meta.get("forward_tail")
    if (
        type(forward) is not bool
        or meta != _schedule(forward, independent)
        or report.get("independent_trajectory", False) is not independent
        or report.get("second_gap_replacements", False) is not independent
        or len(frames) != len(meta["source_frames"])
        or truth.get("replacements") is not True
        or len(truth["objects"]) != 5
        or len(pair["words"](truth["objects"])) != 5
        or any(len(boxes) != 5 for boxes in frames)
    ):
        raise ValueError("Expected second-gap replacement schedule")
    prefix = dict(
        truth,
        objects=truth["objects"][:3],
        replacements=False,
        frames=[r[:3] for r in frames[:COUNT]],
    )
    if independent:
        prefix["frames"].extend(r[:3] for r in frames[COUNT:CUT])
        prefix["frames"].extend([x, y, z] for _, _, z, x, y in frames[CUT:])
        repeat["_validate"](prefix, report["clip"], replay=True, independent=True)
    else:
        repeat["_validate"](prefix, report["clip"], replay=False)
    for t, k in enumerate(meta["source_frames"]):
        boxes = frames[t]
        if t < CUT:
            if boxes != prefix["frames"][k] + [None, None]:
                raise ValueError("Invalid first return")
        elif (
            boxes[:2] != [None, None]
            or boxes[2] != frames[k][2]
            or not all(pair["_valid_box"](x) for x in boxes[3:])
        ):
            raise ValueError("Invalid replacement slots or control")
    rows = report["rows"]
    if (
        len(rows) != len(frames)
        or report["camera"] != truth["camera"]
        or report["mode"] != "live"
        or report.get("realtime") is not True
        or report.get("continuous") is not True
        or report.get("start_frame", 0) != 0
        or not isinstance(memory, dict)
        or set(memory) != {str(t) for t in range(len(rows))}
    ):
        raise ValueError("Expected complete synchronized recording")
    display = audit["_assign"](rows, frames)
    current = audit["_assign"]([memory[str(t)] for t in range(len(rows))], frames)
    if any(r.get("matched") != ids for r, ids in zip(rows, display, strict=True)):
        raise ValueError("Reported assignments disagree with boxes")
    return display, current


def grade(data, truth, *, independent=False):
    display, memory = _inputs(data, truth, independent=independent)
    c = Counter(
        clips=1,
        returns=2,
        replacements=2,
        replacement_opportunities=(len(display) - CUT) * 2,
    )
    ref = repeat["LEAVE"] - 1
    # IDs share one namespace. A new box in one stream may inherit an ID
    # whose original owner only appeared in the other stream.
    prior = {
        key
        for stream in (display, memory)
        for row in stream[:CUT]
        for key in row
        if key is not None
    }
    for name, stream in (("display", display), ("memory", memory)):
        owners = {}
        for t, row in enumerate(stream):
            for i, key in enumerate(row):
                if key is not None:
                    wrong = owners.setdefault(key, i) != i
                    c[name + "_wrong_owner_frames"] += wrong
                    c[name + "_first_wrong_owner_frames"] += (
                        wrong and t in FIRST and i < 2
                    )
        control = stream[ref][2]
        c[name + "_control_sustained"] += control is not None and all(
            r[2] == control for r in stream[ref:]
        )
        for j in (0, 1):
            old = stream[ref][j]
            c[name + "_first_immediate"] += old is not None and stream[BACK][j] == old
            c[name + "_first_sustained"] += old is not None and all(
                stream[t][j] == old for t in FIRST
            )
            keys = [r[j + 3] for r in stream[CUT:] if r[j + 3] is not None]
            c[name + "_replacement_hits"] += len(keys)
            c[name + "_replacement_detected"] += bool(keys)
            c[name + "_false_reuse_frames"] += sum(k in prior for k in keys)
            c[name + "_false_reuse_targets"] += bool(prior.intersection(keys))
    for i in (0, 1):
        old = display[ref][i]
        agreed = old is not None and memory[ref][i] == old
        c["before_agreed"] += agreed
        c["first_joint_sustained"] += agreed and all(
            display[t][i] == memory[t][i] == old for t in FIRST
        )
        c["first_joint_final"] += (
            agreed and display[FIRST[-1]][i] == memory[FIRST[-1]][i] == old
        )
        c["replacement_mismatches"] += sum(
            display[t][i + 3] != memory[t][i + 3] for t in range(CUT, len(display))
        )
    return c


def grade_files(root, reports, *, require_ten=False, independent=False):
    clips = _population(root, require_ten, independent=independent)
    if clips != sorted(f.stem for f in reports.glob("*.json")):
        raise ValueError("Expected one report per clip")
    results = defaultdict(Counter)
    for clip in clips:
        truth = read(root / clip / "truth.json")
        data = read(reports / (clip + ".json"))
        report = data[0] if isinstance(data, list) else data
        if report["clip"] != clip:
            raise ValueError("Mismatched clip")
        if independent:
            first = (root / clip / "0.png").resolve(strict=True).parent
            second = (root / clip / f"{CUT}.png").resolve(strict=True).parent
            _, a, b, names = _fresh_source(first, second)
            if truth != _fresh_truth(a, b, names):
                raise ValueError(
                    "Replacement annotations differ from registered donors"
                )
        counts = grade(data, truth, independent=independent)
        results["all"].update(counts)
        results[truth["camera"]].update(counts)
    return dict(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"build": build, "replay": replay, "grade": grade_files}
    sub = parser.add_subparsers(dest="action", required=True)
    for name in actions:
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--require-ten", action="store_true")
        command.add_argument(
            "--independent",
            action="store_true",
            help="Use two registered, fresh 65-frame camera sweeps",
        )
        if name == "build":
            command.add_argument("--source", type=Path, required=True)
            command.add_argument("--replacements", type=Path, required=True)
            command.add_argument("--forward-tail", action="store_true")
        elif name == "replay":
            command.add_argument("--seed", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--reports", type=Path, required=True)
    args = vars(parser.parse_args())
    fn = actions[args.pop("action")]
    print(json.dumps(fn(**args), sort_keys=True, indent=2))
