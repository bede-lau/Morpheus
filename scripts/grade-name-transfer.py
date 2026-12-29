"""Score transfer from a frozen camera nomination library, separately from cold start.

Use the same database snapshot for all cameras. Each replay must run with a
VocabularyDiscovery sourced by its camera ID and a private copy of the snapshot.
Record transfer_source and transfer_db_sha256 before inference. These fields
attest to the run inputs. The grader audits eligibility, not model internals.
Seed and room phrases may never include any target. Only cross-camera
nominees can add vocabulary. No acceptance or recognition release gate here.
"""

import argparse
import json
import math
import runpy
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.vocabulary_learning import (
    LIMIT,
    SPECIFIC_REVISION,
    _noun,
    nomination_revision,
)

pair = runpy.run_path(str(HERE / "grade-room-pair.py"))
assign = runpy.run_path(str(HERE / "benchmark-identity.py"))["assign"]
normalize = OpenVocabulary.normalise


def _snapshot(database):
    path = Path(database)
    for suffix in ("-wal", "-journal"):
        extra = Path(str(path) + suffix)
        if extra.exists() and extra.stat().st_size:
            raise ValueError("Expected a closed, checkpointed database snapshot")
    raw = path.read_bytes()
    # Query only the bytes that were hashed, without migrating or writing the DB.
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA query_only=ON")
        if (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'"
            ).fetchone()
            and db.execute("SELECT 1 FROM observations LIMIT 1").fetchone()
        ):
            raise ValueError("Expected only nominations, without prior observations")
        revision = nomination_revision(db)
        rows = db.execute(
            "SELECT source,noun,vector,digest FROM nominations "
            "WHERE revision=? ORDER BY ordinal DESC",
            (revision,),
        ).fetchall()
    seen, origins = set(), []
    for source, noun, blob, digest in rows:
        if (
            source not in pair["CAMERAS"]
            or not noun
            or _noun(noun) != noun
            or not isinstance(blob, bytes)
            or len(blob) != 768 * 4
            or sha256(blob).digest() != digest
            or digest in seen
        ):
            raise ValueError("Invalid camera nomination or duplicate evidence")
        vector = np.frombuffer(blob, dtype="<f4")
        if (
            not np.isfinite(vector).all()
            or abs(float(np.linalg.norm(vector)) - 1) > 0.001
        ):
            raise ValueError("Invalid nomination vector")
        seen.add(digest)
        origins.append((source, noun, vector))
    return sha256(raw).hexdigest(), origins, revision


def _seed(value):
    if isinstance(value, (str, Path)):
        value = Path(value).read_text().splitlines()
    labels = [normalize(s) for s in value]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Expected an explicit, unique seed vocabulary")
    return labels


def _check(report, truth, seed, snapshot):
    digest, origins, revision = snapshot
    camera = truth["camera"]
    if (
        camera not in pair["CAMERAS"]
        or report["camera"] != camera
        or report.get("transfer_source") != camera
        or report.get("transfer_db_sha256") != digest
    ):
        raise ValueError("Unverified camera source or snapshot")
    if (
        not report.get("discovery")
        or report.get("visual_memory") is not False
        or report["mode"] != "live"
        or not report["realtime"]
        or not report["open_vocabulary"]
        or report.get("start_frame", 0)
        or not report["rows"]
        or len(report["rows"]) != len(truth["frames"])
        or not math.isfinite(report["fps"])
        or report["fps"] <= 0
    ):
        raise ValueError("Expected a complete, unconfirmed live transfer replay")
    targets = pair["words"](truth["objects"])
    if targets.intersection(set(seed) | pair["words"](report.get("room_labels", []))):
        raise ValueError("Target leaked into the seed or room vocabulary")
    learned = list(report["learned_phrases"])
    provisional = list(report["provisional_phrases"])
    if revision == SPECIFIC_REVISION and provisional:
        raise ValueError("Specific nominations cannot be provisional")
    labels = seed + learned + provisional
    declared = set(labels)
    if list(report["labels"]) != labels or len(declared) != len(labels):
        raise ValueError("Vocabulary differs from the seed and declared additions")
    support = defaultdict(dict)
    # Same source exclusion precedes the limit, just as in VocabularyDiscovery.
    other = [row for row in origins if row[0] != camera][:LIMIT]
    for source, word, vector in other:
        # Newest first. An older crop cannot rescue a conflicting vote.
        support[word].setdefault(source, vector)
    for term in learned + provisional:
        if len(support[term]) < (2 if term in learned else 1):
            raise ValueError("Missing independent nomination sources")
        if revision == SPECIFIC_REVISION:
            # Necessary even before the independent text-score audit filters
            # the nominations. Match ExpandedSight's unit-vector comparison.
            vectors = np.stack(list(support[term].values()))
            agreement = vectors @ vectors.T
            np.fill_diagonal(agreement, -1)
            if not np.any(agreement >= 0.90):
                raise ValueError("Missing cross-camera visual agreement")
    for row, boxes in zip(report["rows"], truth["frames"], strict=True):
        if (
            len(boxes) != len(truth["objects"])
            or not math.isfinite(row["late_ms"])
            or list(row["matched"]) != assign(boxes, row["tracks"])
        ):
            raise ValueError("Invalid frame or identity association")
        for track in row["tracks"]:
            name = track.get("name")
            if (
                track.get("memory_evidence")
                or (name is not None and name not in declared)
                or not declared.issuperset(track.get("candidates", ()))
            ):
                raise ValueError("Trusted or undeclared name in transfer replay")
            if name is not None and name not in seed:
                field = "second_source" if name in learned else "prior_source"
                minimum = 0.89 if name in learned else 0.90
                score = track.get("vocabulary_evidence", {}).get(field)
                if type(score) not in (float, int) or not minimum <= score <= 1.00001:
                    raise ValueError("Missing vocabulary evidence for transfer")
    return support


def _measure(report, truth, seed, snapshot):
    support = _check(report, truth, seed, snapshot)
    ranks = []
    counts, _ = pair["score"](report, truth, rankings=ranks)
    exact, delays = pair["exact_names"](report, truth)
    counts.update(exact)
    counts["wrong_accepts"] = counts["accepted"] - counts["accepted_correct"]
    counts["wrong_async"] = counts["async_suggestions"] - counts["async_correct"]
    visible = set()
    correct = set()
    for row, boxes in zip(report["rows"], truth["frames"], strict=True):
        tracks = {t["id"]: t for t in row["tracks"]}
        matched = set(row["matched"])
        counts["unmatched_named_frames"] += sum(
            bool(t.get("name")) for i, t in tracks.items() if i not in matched
        )
        for i, (box, track_id) in enumerate(zip(boxes, row["matched"], strict=True)):
            if box is None:
                continue
            visible.add(i)
            name = tracks.get(track_id, {}).get("name")
            if name and name == normalize(truth["objects"][i]):
                correct.add(i)
    learned = set(report["learned_phrases"])
    available = learned | set(report["provisional_phrases"])
    for i in visible:
        word = normalize(truth["objects"][i])
        counts["nominated_targets"] += bool(support.get(word))
        counts["eligible_targets"] += word in available
        if i in correct:
            counts["learned_exact" if word in learned else "provisional_exact"] += 1
    counts["clips"] = 1
    counts["replacement_clips" if truth.get("replacements") else "return_clips"] = 1
    counts["source_count"] = len({s for sources in support.values() for s in sources})
    return counts, ranks, delays


def _summary(counts, ranks, delays):
    fields = (
        "clips return_clips replacement_clips visible_targets nominated_targets "
        "eligible_targets exact_named exact_under_100ms learned_exact provisional_exact "
        "ranked ranked_under_100ms accepted_correct wrong_accepts ever_wrong wrong_async "
        "hits wrong_target_frames replacement_hits false_reuse_frames unmatched_named_frames "
        "retained switches"
    )
    out = {k: int(counts[k]) for k in fields.split()}
    for name, values in (("p95_ms", ranks), ("exact_name_p95_ms", delays)):
        out[name] = float(np.percentile(values, 95)) if values else None
    return out


def grade_clip(report, truth, seed, database):
    """Accept a report and truth dict, original seed list/file, and frozen SQLite path."""
    counts, ranks, delays = _measure(report, truth, _seed(seed), _snapshot(database))
    return {
        **_summary(counts, ranks, delays),
        "source_count": int(counts["source_count"]),
    }


def grade_files(pairs, seed, database, *, require_ten=False, original_boxes=False):
    labels = _seed(seed)
    snapshot = _snapshot(database)
    totals = defaultdict(lambda: (Counter(), [], []))
    seen = set()
    for root, directory in pairs:
        clips = {p.parent.name for p in root.glob("*/truth.json")}
        if not clips or clips != {p.stem for p in directory.glob("*.json")}:
            raise ValueError("Expected a report for each fixture")
        for clip in sorted(clips):
            path = (root / clip / "truth.json").resolve()
            report = json.loads((directory / (clip + ".json")).read_text())
            if path in seen or report["clip"] != clip:
                raise ValueError("Duplicate or mismatched clip")
            seen.add(path)
            truth = json.loads(path.read_text())
            if original_boxes:
                report["rows"] = pair["_raw_rows"](report, truth, candidate=True)
            counts, ranks, delays = _measure(report, truth, labels, snapshot)
            for group in (truth["camera"], "all"):
                aggregate, times, exact = totals[group]
                aggregate.update(counts)
                times.extend(ranks)
                exact.extend(delays)
    if require_ten and (
        set(totals) != pair["CAMERAS"] | {"all"}
        or any(
            not c["return_clips"] or not c["replacement_clips"]
            for c, _, _ in totals.values()
        )
    ):
        raise ValueError(
            "Expected both return and replacement clips on all ten cameras"
        )
    return {group: _summary(*values) for group, values in sorted(totals.items())}


def compare_scores(control, candidate):
    """Do not let pooling, dropping difficult targets or abstaining buy a pass."""
    expected = pair["CAMERAS"] | {"all"}
    if set(control) != expected or set(candidate) != expected:
        raise ValueError("Incomplete ten-camera scores")
    failures = {}
    for rig in sorted(expected):
        old, new = control[rig], candidate[rig]
        reasons = []
        for field in ("return_clips", "replacement_clips", "visible_targets"):
            if old[field] != new[field] or not new[field]:
                raise ValueError("Different or empty test populations")
        for field in (
            "ranked",
            "ranked_under_100ms",
            "hits",
            "replacement_hits",
            "retained",
            "exact_named",
            "exact_under_100ms",
        ):
            if new[field] < old[field]:
                reasons.append(field)
        for field in (
            "wrong_accepts",
            "ever_wrong",
            "unmatched_named_frames",
            "wrong_async",
            "wrong_target_frames",
            "false_reuse_frames",
            "switches",
        ):
            if new[field] > old[field]:
                reasons.append(field)
        a, b = old["p95_ms"], new["p95_ms"]
        if a is None or b is None or not 0 <= b <= a or b >= 100:
            reasons.append("p95_ms")
        if not new["exact_named"]:
            reasons.append("no_exact_names")
        else:
            before, after = old["exact_name_p95_ms"], new["exact_name_p95_ms"]
            if (
                after is None
                or not 0 <= after < 100
                or (before is not None and after > before)
            ):
                reasons.append("exact_name_p95_ms")
        if reasons:
            failures[rig] = reasons
    return {"passed": not failures, "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("FIXTURES", "REPORTS"),
    )
    parser.add_argument("--require-ten", action="store_true")
    parser.add_argument(
        "--original-boxes",
        action="store_true",
        help="Require per-frame mapping_boxes and grade the original tracking regions",
    )
    args = parser.parse_args()
    result = grade_files(
        args.pair,
        args.seed,
        args.database,
        require_ten=args.require_ten,
        original_boxes=args.original_boxes,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
