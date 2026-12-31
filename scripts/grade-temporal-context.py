"""Blindly grade saved temporal-context proposals on independent two-gap replays."""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
locked = runpy.run_path(str(HERE / "grade-track-views.py"))
replay = locked["replay"]
prepare = locked["prepare"]
word = locked["_word"]
normalize = locked["normalize"]
phases = locked["transitions"]["phases"]
namer = runpy.run_path(str(HERE / "name-camera-crops.py"))
prompt = namer["TEMPORAL_CONTEXT_PROMPT"]

PROVISIONAL = {
    "label_status": "provisional_category",
    "provisional": True,
    "validated": False,
}
METRICS = (
    "opportunities",
    "strict_matches",
    "wrong",
    "unbound",
    "missing",
    "abstentions",
    "false_acceptance",
    "provisional_suggestions",
    "validated_enrollments",
)


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse(payload):
    return json.loads(
        payload,
        object_pairs_hook=replay["audit"]["_unique"],
        parse_constant=_invalid_constant,
    )


def _read(path):
    return _parse(path.read_text())


def _same(a, b):
    # JSON types matter: Python considers True == 1 and False == 0.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _key(run):
    fields = (run["clip"], run["id"], run["start"], run["stop"])
    if not isinstance(fields[0], str) or any(type(v) is not int for v in fields[1:]):
        raise ValueError("Invalid caption run identity")
    return fields


def _verify_pixels(directory, runs):
    crops = {view["crop"] for run in runs.values() for view in run["views"]}
    for crop in sorted(crops):
        with Image.open(directory / crop, formats=("PNG",)) as image:
            if (
                image.mode != "RGB"
                or image.size != (224, 224)
                or sha256(image.tobytes()).hexdigest() != crop.removesuffix(".png")
            ):
                raise ValueError(f"Invalid staged temporal pixels: {crop}")


def _verify_fragment_review(data, sidecar, manifest_bytes, expected):
    # Recreate the staged bytes from the source evidence, independently of
    # the reported decisions. The digests bind artifacts, not model execution.
    policy = {
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "withhold": expected,
    }
    payload = sidecar.read_bytes()
    if (
        payload != json.dumps(policy).encode()
        or data.get("fragment_guard_sha256") != sha256(payload).hexdigest()
    ):
        raise ValueError("Fragment guard disagrees with recomputed evidence")
    review = data.get("fragment_review")
    if (
        not isinstance(review, list)
        or len(review) != len(expected)
        or data.get("fragment_review_sha256")
        != sha256(
            json.dumps(review, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    ):
        raise ValueError("Incomplete or altered fragment review")
    for entry, key in zip(review, expected, strict=True):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"clip", "id", "start", "stop", "raw_votes"}
            or _key(entry) != key
            or not isinstance(entry["raw_votes"], list)
            or len(entry["raw_votes"]) != 2
            or any(
                not isinstance(v, str) or namer["normalize_offline"](v) != v
                for v in entry["raw_votes"]
            )
        ):
            raise ValueError("Invalid fragment review evidence")


def _verify_captions(data, runs, *, instruction=prompt, fragment_keys=None):
    if fragment_keys is None and any(
        field in data
        for field in (
            "fragment_guard_sha256",
            "fragment_review",
            "fragment_review_sha256",
        )
    ):
        raise ValueError("Guarded captions require fragment guard verification")
    rows = data["results"]
    if data["instruction_sha256"] != sha256(instruction.encode()).hexdigest():
        raise ValueError("Unexpected temporal caption instruction")
    calls = sum(len(run["views"]) for run in runs.values())
    if (
        not isinstance(data["model_dir"], str)
        or not data["model_dir"].strip()
        or not isinstance(rows, list)
        or len(rows) != len(runs)
        or data["error"] is not None
        or any(
            type(data[field]) is not int or data[field] != expected
            for field, expected in (
                ("count", len(runs)),
                ("errors", 0),
                ("caption_calls", calls),
            )
        )
    ):
        raise ValueError("Incomplete temporal caption report")
    names = {}
    for row in rows:
        key = _key(row)
        run = runs.get(key)
        if run is None or key in names or not _same(row["views"], run["views"]):
            raise ValueError("Missing, duplicate or stale caption run evidence")
        votes, elapsed = row["votes"], row["elapsed_s"]
        if (
            not isinstance(votes, list)
            or len(votes) != len(run["views"])
            or any(not isinstance(v, str) or normalize(v) != v for v in votes)
            or row["error"] is not None
            or type(elapsed) not in (float, int)
            or not isfinite(elapsed)
            or not 0 <= elapsed <= 1e6
        ):
            raise ValueError("Invalid temporal caption result")
        if fragment_keys and key in fragment_keys and votes != ["unknown", "unknown"]:
            raise ValueError("A guarded fragment must abstain on both views")
        agreed = votes[0] if votes and all(v == votes[0] for v in votes) else "unknown"
        fields = {*run, "name", "votes", "elapsed_s", "error"}
        status = PROVISIONAL if agreed != "unknown" else {}
        if (
            row["name"] != agreed
            or set(row) != fields | status.keys()
            or any(not _same(row[k], v) for k, v in status.items())
        ):
            raise ValueError("Caption proposal disagrees with its votes or provenance")
        names[key] = None if agreed == "unknown" else agreed
    return names


def _score(runs, rows, display, objects, names, *, decisions=None):
    counts = Counter(dict.fromkeys(METRICS, 0))
    accepted = {}
    observed = set()
    weak_by_frame = [
        {
            track["id"]
            for track in row["tracks"]
            if any(
                track.get(flag)
                for flag in ("partial", "identity_disputed", "vocabulary_conflict")
            )
        }
        for row in rows
    ]
    for run in sorted(runs, key=lambda r: (r["stop"], r["start"], r["id"])):
        name = names[_key(run)]
        counts["provisional_suggestions"] += name is not None
        slot = locked["_owner"](run, display)
        if slot == 2:
            continue
        phase = next(
            (
                phase
                for phase, window in phases.items()
                if run["start"] in window and run["stop"] - 1 in window
            ),
            None,
        )
        weak = any(
            run["id"] in weak_by_frame[t] for t in range(run["start"], run["stop"])
        )
        corroborated = name is not None and len(run["views"]) == 2
        bound = slot is not None and phase is not None
        if bound:
            observed.add((slot, phase))
        if not bound or weak:
            counts["unbound"] += corroborated
            if decisions is not None:
                decisions["unbound"][_key(run)] = corroborated
        elif corroborated:
            accepted.setdefault((slot, phase), name)
    counts["opportunities"] = 2 * len(phases)
    counts["missing"] = counts["opportunities"] - len(observed)
    counts["abstentions"] = len(observed) - len(accepted)
    scored = {}
    for key, name in accepted.items():
        outcome = "exact" if word(name) == word(objects[key[0]]) else "wrong"
        scored[key] = outcome
        counts["strict_matches" if outcome == "exact" else "wrong"] += 1
    if decisions is not None:
        decisions["bound"] = {
            (slot, phase): scored.get(
                (slot, phase),
                "abstention" if (slot, phase) in observed else "missing",
            )
            for slot in range(2)
            for phase in phases
        }
    counts["false_acceptance"] = counts["wrong"] + counts["unbound"]
    return counts


def _validate_report(report, clip):
    if (
        report["clip"] != clip
        or type(report["start_frame"]) is not int
        or report["start_frame"] != 0
        or report.get("independent_trajectory") is not True
        or report.get("mode") != "live"
        or report.get("continuous") is not True
        or report.get("realtime") is not True
        or len(report["rows"]) != len(replay["ORDER"])
    ):
        raise ValueError("Expected a complete independent live report")


def _ownership(folder, report):
    replay["_check_exposures"](folder, independent=True)
    truth = _read(folder / "truth.json")
    if report["camera"] != truth["camera"]:
        raise ValueError("Mismatched camera")
    rows = report["rows"]
    display = replay["audit"]["_assign"](rows, truth["frames"])
    if any(
        not _same(row.get("matched"), ids)
        for row, ids in zip(rows, display, strict=True)
    ):
        raise ValueError("Displayed assignments disagree with boxes")
    return truth, display


def _grade(
    root,
    reports,
    manifest_path,
    captions,
    require_ten,
    *,
    consistent_pairs,
    guard_fragments,
    instruction,
):
    from pipeline.training.track_views import fragment_vetoes

    sidecar = manifest_path.parent / "fragment-guard.json"
    if guard_fragments and not consistent_pairs:
        raise ValueError("Fragment guard requires --consistent-pairs")
    if not guard_fragments and (sidecar.exists() or sidecar.is_symlink()):
        raise ValueError("Guarded manifest requires fragment guard verification")
    clips = replay["_population"](root, require_ten)
    captures = {path.parent.name for path in root.glob("*/[0-9]*.png")}
    manifest_bytes = manifest_path.read_bytes()
    manifest = _parse(manifest_bytes.decode())
    if (
        not isinstance(manifest, dict)
        or captures != set(clips)
        or sorted(manifest) != clips
        or sorted(path.stem for path in reports.glob("*.json")) != clips
    ):
        raise ValueError("Clip population mismatch")
    cases, all_runs = {}, {}
    expected = []
    for clip in clips:
        folder = root / clip
        report = _read(reports / f"{clip}.json")
        _validate_report(report, clip)
        recomputed = prepare(
            folder,
            report["rows"],
            temporal_context=True,
            consistent_pairs=consistent_pairs,
        )
        if not _same(recomputed, manifest[clip]):
            raise ValueError(
                f"Manifest disagrees with recomputed temporal views: {clip}"
            )
        runs = [{"clip": clip, **run} for run in recomputed]
        if guard_fragments:
            original = prepare(folder, report["rows"], temporal_context=True)
            vetoes = fragment_vetoes(report["rows"], original, recomputed)
            expected.extend(_key(runs[i]) for i in sorted(vetoes))
        all_runs.update((_key(run), run) for run in runs)
        cases[clip] = report, runs

    _verify_pixels(manifest_path.parent / "temporal", all_runs)
    data = _read(captions)
    if not isinstance(data, dict):
        raise TypeError("Expected a temporal caption report")
    if guard_fragments:
        _verify_fragment_review(data, sidecar, manifest_bytes, expected)
    names = _verify_captions(
        data,
        all_runs,
        instruction=instruction,
        fragment_keys=set(expected) if guard_fragments else None,
    )

    totals = defaultdict(Counter)
    for clip, (report, runs) in cases.items():
        truth, display = _ownership(root / clip, report)
        counts = _score(runs, report["rows"], display, truth["objects"], names)
        for key in ("all", truth["camera"]):
            totals[key].update(counts)
    return {
        "offline": True,
        "clips": len(clips),
        "runs": len(all_runs),
        "totals": dict(totals),
    }


def grade(
    root,
    reports,
    manifest,
    captions,
    *,
    require_ten=False,
    consistent_pairs=False,
    guard_fragments=False,
    neutral_prompt=False,
):
    try:
        return _grade(
            root,
            reports,
            manifest,
            captions,
            require_ten,
            consistent_pairs=consistent_pairs,
            guard_fragments=guard_fragments,
            instruction=locked["PROMPT"] if neutral_prompt else prompt,
        )
    except (OSError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid temporal grading evidence: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "reports", "manifest", "captions"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--require-ten", action="store_true")
    parser.add_argument(
        "--neutral-prompt",
        action="store_true",
        help="Require the neutral instruction hash from name-camera-crops --neutral-prompt.",
    )
    parser.add_argument(
        "--consistent-pairs",
        action="store_true",
        help="Recompute the opt-in consistency checks used at staging.",
    )
    parser.add_argument(
        "--guard-fragments",
        action="store_true",
        help="Verify fragment vetoes and original votes. Requires --consistent-pairs.",
    )
    args = parser.parse_args(argv)
    try:
        result = grade(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
