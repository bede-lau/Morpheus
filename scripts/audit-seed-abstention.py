"""Offline shadow veto for saved camera-prompt seed decisions.

Pass --text panel.npz (seed, labels) or --text matrix.npy --labels words.txt
and --reference anchors.npz (shape). Use the exact unit-normalized SigLIP 2
embeddings from the run. Label order is verified, embedding provenance is not.
Repeat --pair TRUTH_ROOT REPORT_ROOT for disjoint fixtures with one bank.
Default: three targets in the 20- or 40-frame schedule. --two-gap requires
independently rendered reports with current_memory and excludes the control.

The fixed half-sigma/two-neighbor hypothesis was selected after inspecting
forward1220 / verify1246 errors. Treat that sample as development data.
Use separate invocations for held-out objects and report any lost correct
names. The audit can only suppress logged names. It cannot observe changes
to downstream memory, latency or tracking. Cameras, repeated appearances
and cached track predictions are correlated, not independent trials.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

transition = runpy.run_path(
    str(Path(__file__).with_name("grade-repeat-transitions.py"))
)
replay = transition["replay"]
pair = replay["pair"]
read = replay["_read"]


def word(x):
    if not isinstance(x, str) or not (value := pair["words"]([x]).pop()):
        raise ValueError("Invalid label")
    return value


class Bank:
    def __init__(self, labels, text, reference):
        self.labels = list(labels)
        self.index = {word(label): i for i, label in enumerate(labels)}
        if len(self.index) < 64 or len(self.index) != len(labels):
            raise ValueError("Expected distinct seed labels in a large camera bank")
        for a, n in ((text, len(labels)), (reference, 12)):
            if (
                a.shape != (n, 768)
                or a.dtype.kind != "f"
                or not np.isfinite(a).all()
                or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4)
            ):
                raise ValueError("Expected finite unit 768D camera embeddings")
        self.text = text
        prior = text @ reference.mean(axis=0)
        self.high = prior > prior.mean() + 0.5 * prior.std()
        self.neighbors = {}

    def veto(self, track):
        """Use only pre-existing camera evidence, with no access to truth."""
        if track["name"] is None:
            return False
        names = track["candidates"]
        if (
            not isinstance(names, list)
            or len(names) != 3
            or len({word(s) for s in names}) != 3
            or names[0] != track["name"]
            or any(word(s) not in self.index for s in names)
            or track.get("calibrated") is not True
            or track.get("recognition") != "named"
            or any(k.endswith("_evidence") for k in track)
        ):
            raise ValueError(
                "Expected a calibrated seed winner and two distinct runners"
            )
        winner, a, b = (self.index[word(s)] for s in names)
        if not self.high[winner]:
            return False
        if winner not in self.neighbors:
            similarity = self.text @ self.text[winner]
            similarity[winner] = -np.inf
            self.neighbors[winner] = set(np.argsort(-similarity, kind="stable")[:2])
        return self.neighbors[winner].isdisjoint((a, b))


def load_bank(text, labels, reference):
    if labels is None:
        with np.load(text, allow_pickle=False) as panel:
            names, matrix = panel["labels"].tolist(), panel["seed"]
    else:
        names = labels.read_text().splitlines()
        matrix = np.load(text, allow_pickle=False)
    with np.load(reference, allow_pickle=False) as anchors:
        return Bank(names, matrix, anchors["shape"])


def _windows(report, truth, two_gap):
    if two_gap:
        replay["_inputs"](report, truth, independent=True)
        return transition["phases"], 2
    rows, frames = report["rows"], truth["frames"]
    n = len(truth["objects"])
    if (
        n != 3
        or len(frames) not in (20, replay["COUNT"])
        or truth.get("return_frame") != replay["BACK"]
        or len(frames) != len(rows)
        or truth.get("continuous_distractor")
        or truth.get("replacements")
        or truth.get("replay")
        or truth.get("independent_trajectory")
        or any(
            len(boxes) != n
            or any(
                (box is not None) != replay["schedule"]["visible"](t, i, replay["BACK"])
                or box is not None
                and not pair["_valid_box"](box)
                for i, box in enumerate(boxes)
            )
            for t, boxes in enumerate(frames)
        )
    ):
        raise ValueError("Expected a 20- or 40-frame three-target clip")
    ids = replay["audit"]["_assign"](rows, frames)
    if any(row["matched"] != assigned for row, assigned in zip(rows, ids, strict=True)):
        raise ValueError("Saved assignments disagree with boxes")
    windows = {"initial": range(min(replay["LEAVE"], len(rows)))}
    if len(rows) == replay["COUNT"]:
        windows["first"] = range(replay["BACK"], len(rows))
    return windows, n


def _score(expected, known, accepted):
    first = accepted[0] if accepted else None
    kept = next((x for x in accepted if not x[2]), None)
    c = Counter(events=1, absent=int(not known))
    for key, event in (("baseline", first), ("shadow", kept)):
        c[key + "_correct"] = int(event is not None and event[1] == expected)
        c[key + "_wrong"] = int(event is not None and event[1] != expected)
        c[key + "_abstained"] = int(event is None)
        c[key + "_absent_accepted"] = int(not known and event is not None)
    c["lost_correct"] = int(c["baseline_correct"] and not c["shadow_correct"])
    c["wrong_to_abstain"] = int(c["baseline_wrong"] and kept is None)
    c["wrong_to_correct"] = int(c["baseline_wrong"] and c["shadow_correct"])
    c["delayed"] = int(kept is not None and kept[0] > first[0])
    return c


def grade(bank, report, truth, *, two_gap=False):
    if (
        report["camera"] != truth["camera"]
        or report["start_frame"] != 0
        or report["mode"] != "live"
        or report["realtime"] is not True
        or report["labels"] != bank.labels
        or report["open_vocabulary"]["calibration"].get("camera_prompts") is not True
    ):
        raise ValueError(
            "Expected synchronized live camera reports with the identical ordered seed vocabulary"
        )
    decisions = [
        {
            t["id"]: (word(t["name"]), bank.veto(t))
            for t in row["tracks"]
            if t["name"] is not None
        }
        for row in report["rows"]
    ]
    windows, n = _windows(report, truth, two_gap)
    targets = [word(x) for x in truth["objects"][:n]]
    c = Counter(clips=1, baseline_off_box=0, shadow_off_box=0)
    for row, named in zip(report["rows"], decisions, strict=True):
        for key, (_, veto) in named.items():
            if key not in row["matched"]:
                c["baseline_off_box"] += 1
                c["shadow_off_box"] += int(not veto)
    phases = {}
    for phase, times in windows.items():
        subtotal = Counter()
        for slot, expected in enumerate(targets):
            accepted = []
            for t in times:
                key = report["rows"][t]["matched"][slot]
                if key in decisions[t]:
                    accepted.append((t, *decisions[t][key]))
            subtotal.update(_score(expected, expected in bank.index, accepted))
        phases[phase] = subtotal
        c.update(subtotal)
    return c, phases, targets


def audit(bank, pairs, *, two_gap=False, require_ten=False):
    cameras, phases = defaultdict(Counter), defaultdict(Counter)
    total, targets = Counter(), set()
    used = set()
    settings = None
    for root, reports in pairs:
        clips = {p.parent.name: p for p in root.glob("*/truth.json")}
        if not clips or set(clips) != {p.stem for p in reports.glob("*.json")}:
            raise ValueError("Expected exactly one report per truth clip")
        if require_ten and set(clips) != {
            f"{cam}-{i}" for cam in pair["CAMERAS"] for i in range(2)
        }:
            raise ValueError("Expected both clips on all ten profiles in each pair")
        for clip, path in sorted(clips.items()):
            source = reports / f"{clip}.json"
            if {source.resolve(), path.resolve()} & used:
                raise ValueError("Repeated truth or report")
            used.update((source.resolve(), path.resolve()))
            data = read(source)
            camera = data["camera"]
            if (
                data["clip"] != clip
                or camera not in pair["CAMERAS"]
                or not clip.startswith(camera + "-")
            ):
                raise ValueError("Mismatched clip or camera")
            if settings is not None and settings != data["open_vocabulary"]:
                raise ValueError("Mixed calibration")
            settings = data["open_vocabulary"]
            counts, windows, labels = grade(bank, data, read(path), two_gap=two_gap)
            cameras[camera].update(counts)
            total.update(counts)
            targets.update(labels)
            for key, values in windows.items():
                phases[key].update(values)
    if not total:
        raise ValueError("No clips")
    return {
        "shadow_only": True,
        "labels": len(bank.labels),
        "targets": sorted(targets),
        "absent_targets": sorted(targets - bank.index.keys()),
        "calibration": settings,
        "pooled": total,
        "by_camera": cameras,
        "by_phase": phases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("TRUTH", "REPORTS"),
    )
    parser.add_argument("--two-gap", action="store_true")
    parser.add_argument("--require-ten", action="store_true")
    args = parser.parse_args()
    bank = load_bank(args.text, args.labels, args.reference)
    print(
        json.dumps(
            audit(bank, args.pair, two_gap=args.two_gap, require_ten=args.require_ten),
            allow_nan=False,
            sort_keys=True,
        )
    )
