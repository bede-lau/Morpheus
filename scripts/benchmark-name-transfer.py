"""Interleave empty and frozen nomination galleries on held-out cameras.

With --temporal-pairs, both arms use the same empty gallery. Only the
candidate uses additional co-visible pair history for recovery.
Each trial starts from the same frozen bytes and excludes the replay source.
No captions, labels from the evaluator or writes from earlier test clips can
enter its gallery. Run grade-name-transfer.py independently to audit reports.
"""

import argparse
import json
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pipeline.training import mono_rgb, object_proposals
from pipeline.training.fast_embedding import FastEmbedding
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.vocabulary_learning import VocabularyDiscovery

grade = runpy.run_path(str(HERE / "grade-name-transfer.py"))
evaluate = runpy.run_path(str(HERE / "benchmark-identity.py"))["evaluate"]


def replay(
    folder,
    snapshot,
    bank,
    encoder,
    detector,
    source,
    *,
    temporal_pairs=False,
    audit_memory=False,
):
    digest = sha256(snapshot).hexdigest()
    with TemporaryDirectory(prefix="morpheus-clip-") as directory:
        db = Path(directory) / "snapshot.sqlite"
        db.write_bytes(snapshot)
        discovery = VocabularyDiscovery(db, source=source, evaluate_specific=True)
        discovery.scorer(bank)
        encoder.clear_cache()
        object_proposals._generic_scores.cache_clear()
        mono_rgb._frame_features.cache_clear()
        report = evaluate(
            folder,
            "live",
            fps=30,
            continuous=True,
            swap_encoder=encoder,
            live_detector=detector,
            labels=bank,
            discovery=discovery,
            temporal_pairs=temporal_pairs,
            audit_memory=audit_memory,
        )
        if report["camera"] != source:
            raise ValueError("Source ID does not match recording")
        report.update(
            transfer_source=source,
            transfer_db_sha256=digest,
            temporal_pairs=temporal_pairs,
        )
        return report


def compare(
    roots, seed, databases, output, *, temporal_pairs=False, audit_memory=False
):
    if temporal_pairs and databases:
        raise ValueError("Compare tracking or gallery changes separately")
    labels = grade["_seed"](seed)
    output.mkdir(parents=True, exist_ok=False)
    control = output / "empty.sqlite"
    VocabularyDiscovery(control, source="initialization")
    snapshots = {}
    for path in [control, *databases]:
        name = path.stem
        if not name or name in snapshots:
            raise ValueError("Use a distinct filename for each gallery")
        digest, _, _ = grade["_snapshot"](path)
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Gallery changed during initialization")
        snapshots[name] = data
    galleries = {db.stem: db for db in [control, *databases]}
    if temporal_pairs:
        snapshots["temporal"] = snapshots["empty"]
        galleries["temporal"] = control
    targets = []
    for n, root in enumerate(roots):
        for file in sorted(root.glob("*/truth.json")):
            camera, sep, _ = file.parent.name.partition("-")
            if not sep or camera not in grade["pair"]["CAMERAS"]:
                raise ValueError("Expected a camera-prefixed recording folder")
            targets.append((n, file.parent, camera))
    if not targets:
        raise ValueError("Missing recordings")
    detector = object_proposals.compact_detector()
    encoder = FastEmbedding()
    try:
        encoder.warmup()
        bank = OpenVocabulary(encoder, labels)
        names = list(snapshots)
        for i, (n, folder, source) in enumerate(targets):
            # Rotate the starting treatment to distribute warmup and load.
            offset = i % len(names)
            for name in names[offset:] + names[:offset]:
                report = replay(
                    folder,
                    snapshots[name],
                    bank,
                    encoder,
                    detector,
                    source,
                    temporal_pairs=temporal_pairs and name == "temporal",
                    audit_memory=audit_memory,
                )
                dest = output / name / str(n)
                dest.mkdir(exist_ok=True, parents=True)
                (dest / (folder.name + ".json")).write_text(
                    json.dumps(report, allow_nan=False)
                )
            print(i + 1, len(targets), folder.name, flush=True)
    finally:
        encoder.close()
    results = {}
    for name, db in galleries.items():
        pairs = [(r, output / name / str(n)) for n, r in enumerate(roots)]
        results[name] = grade["grade_files"](pairs, seed, db, require_ten=True)
    (output / "scores.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    gates = {
        key: grade["compare_scores"](results["empty"], result)
        for key, result in results.items()
        if key != "empty"
    }
    (output / "gates.json").write_text(json.dumps(gates, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--database", type=Path, action="append")
    mode.add_argument(
        "--temporal-pairs",
        action="store_true",
        help="Compare occupancy-aware pair recovery using the same empty gallery",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-recognition", action="store_true")
    parser.add_argument(
        "--audit-memory",
        action="store_true",
        help="Record current camera memory boxes independently of displayed tracks",
    )
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = compare(
        args.roots,
        args.seed,
        args.database or [],
        args.output,
        temporal_pairs=args.temporal_pairs,
        audit_memory=args.audit_memory,
    )
    print(json.dumps({k: v["all"] for k, v in result.items()}, indent=2))
    if args.require_recognition:
        gates = json.loads((args.output / "gates.json").read_text())
        if not all(entry["passed"] for entry in gates.values()):
            raise SystemExit(1)
