"""Synthetic geometry exercises the distinct-scan audit without a model or GLB files."""

import json
import runpy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPTS = Path(__file__).parents[1] / "scripts"
api = runpy.run_path(str(SCRIPTS / "distinct_scans.py"))
scene = runpy.run_path(str(SCRIPTS / "benchmark-room-substitutions.py"))
fingerprint = api["fingerprint"]


@given(
    st.integers(1, 100),
    st.tuples(*(st.integers(-500, 500) for _ in range(3))),
    st.permutations((0, 1, 2, 3, 4, 5)),
)
def test_fingerprint_ignores_reindexing_translation_scale_and_repeated_vertices(
    scale, shift, order
):
    points = np.array(
        [[0, 0, 0], [8, 0, 0], [0, 3, 0], [8, 0, 0], [0, 3, 0], [2, 1, 4]]
    )
    moved = points[list(order)] * scale + shift
    assert fingerprint(points) == fingerprint(np.vstack([moved, moved[:3]]))
    points[5, 2] += 1
    assert fingerprint(points) != fingerprint(moved)


@pytest.mark.parametrize(
    "bad", [np.empty((0, 3, 3)), np.ones((1, 3, 3)), [[0, 1, np.nan]], [[0, np.inf, 1]]]
)
def test_no_fingerprint_for_unusable_geometry(bad):
    with pytest.raises(ValueError):
        fingerprint(bad)


@pytest.fixture(scope="module")
def scans():
    meshes = {}
    rows = []
    for i in range(332):
        name = f"sample-{i:03}"
        triangles = np.array(
            [[[0, 0, 0], [1, 0, 0], [0, (i + 1) / 512, 0.25]]], np.float32
        )
        revision = sha256(triangles.tobytes()).hexdigest()
        # Equal colour values, distinct contiguous backing arrays per mesh.
        meshes[name] = SimpleNamespace(
            triangles=triangles, colors=np.zeros((1, 3), np.uint8), revision=revision
        )
        rows.append(
            {
                "alias": name,
                "id": f"source-{i}",
                "origin": "cached" if i % 3 else "new",
                "shape": fingerprint(triangles),
                "sha256": revision,
            }
        )
    return meshes, rows


def audit(tmp_path, meshes, entries):
    path = tmp_path / "scans.json"
    raw = json.dumps({"entries": entries}, indent=2).encode() + b"\n"
    path.write_bytes(raw)
    catalog = api["audit"](path, list(reversed(meshes)), meshes.__getitem__)
    assert catalog[0] == sha256(raw).hexdigest()
    return catalog


@pytest.mark.parametrize(
    "fault",
    [
        "missing_scan",
        "missing_row",
        "id",
        "blank",
        "padded",
        "alias",
        "order",
        "origin",
        "sha256",
        "shape",
        "same_buffer",
        "renamed_copy",
    ],
)
def test_bad_catalog_fails_before_rendering(tmp_path, scans, fault):
    original, rows = scans
    meshes = dict(original)
    entries = [dict(row) for row in rows]
    a, b = entries[:2]
    first, second = meshes[a["alias"]], meshes[b["alias"]]
    if fault == "missing_scan":
        meshes.pop(a["alias"])
    elif fault == "missing_row":
        entries.pop()
    elif fault == "order":
        entries.reverse()
    elif fault in ("blank", "padded"):
        b["id"] = "   " if fault == "blank" else " leading"
    elif fault == "origin":
        b["origin"] = "unknown"
    elif fault == "same_buffer":
        meshes[b["alias"]] = SimpleNamespace(**{**vars(second), "colors": first.colors})
    elif fault == "renamed_copy":
        triangles = first.triangles[:, ::-1] * 4 + 10
        b["sha256"] = sha256(triangles.tobytes()).hexdigest()
        b["shape"] = fingerprint(triangles)
        meshes[b["alias"]] = SimpleNamespace(
            triangles=triangles, colors=second.colors, revision=b["sha256"]
        )
        assert b["sha256"] != a["sha256"] and b["shape"] == a["shape"]
    else:
        b[fault] = a[fault]
    with pytest.raises(ValueError):
        audit(tmp_path, meshes, entries)


def test_real_fixture_proves_320_distinct_slots_and_twelve_unseen_donors(
    scans, tmp_path, monkeypatch
):
    meshes, rows = scans
    catalog = audit(tmp_path, meshes, rows)
    monkeypatch.setattr(scene["clutter"]["local_props"], "load", meshes.__getitem__)
    before, after, changed = scene["make_scene"](list(meshes), 2613, 12)
    origins = api["assignment"](catalog, before, after, changed)
    original = {id(meshes[r["alias"]].colors): r["origin"] for r in rows}
    assert origins == [original[id(piece[0][1])] for piece in before]
    ids = {id(piece[0][1]) for piece in before}
    donors = {id(after[i][0][1]) for i in changed}
    assert len(ids) == 320 and len(donors) == 12 and ids.isdisjoint(donors)
    assert changed <= set(range(80))


def test_shared_split_holds_same_unseen_sources_out_of_every_camera(scans, monkeypatch):
    meshes, _ = scans
    monkeypatch.setattr(scene["clutter"]["local_props"], "load", meshes.__getitem__)
    by_buffer = {id(mesh.colors): name for name, mesh in meshes.items()}
    ordered = sorted(meshes)
    np.random.default_rng(42).shuffle(ordered)
    reserve = set(ordered[:12])
    rosters = []
    for seed in (2613, 2614):
        before, after, changed = scene["make_scene"](
            list(meshes), seed, 12, split_seed=42
        )
        roster = [by_buffer[id(piece[0][1])] for piece in before]
        assert set(roster) == set(meshes) - reserve
        assert {by_buffer[id(after[i][0][1])] for i in changed} == reserve
        rosters.append(roster)
    assert rosters[0] != rosters[1]


@pytest.mark.parametrize(
    "fault",
    [
        "repeat_before",
        "repeat_after",
        "missing",
        "unaudited",
        "false_slots",
        "stationary",
        "recycled",
    ],
)
def test_rendered_roster_must_match_audited_sources_and_holdout(scans, fault):
    meshes, rows = scans
    catalog = (
        "unused",
        {
            id(m.colors): (m.colors, row["origin"])
            for m, row in zip(meshes.values(), rows, strict=True)
        },
    )
    pieces = [((m.triangles, m.colors),) for m in meshes.values()]
    before = pieces[:320]
    after = pieces[320:] + before[12:]
    changed = set(range(12))
    if fault == "repeat_before":
        before[0] = before[1]
    elif fault == "repeat_after":
        after[0] = after[1]
    elif fault == "missing":
        after.pop()
    elif fault == "unaudited":
        after[0] = ((after[0][0][0], after[0][0][1].copy()),)
    elif fault == "false_slots":
        changed = set(range(1, 13))
    elif fault == "stationary":
        after[80], after[0] = after[0], before[0]
        changed.remove(0)
        changed.add(80)
    elif fault == "recycled":
        # Twelve actual changes, no duplicate within either frame, but two
        # original owners traded places in lieu of two unseen donor scans.
        after[:2] = [before[1], before[0]]
    with pytest.raises(ValueError):
        api["assignment"](catalog, before, after, changed)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**32 - 1))
def test_split_counts_exclude_replaced_missing_swapped_and_invalid_owners(seed):
    rng = np.random.default_rng(seed)
    origins = rng.choice(["new", "cached"], 320).tolist()
    changed = set(rng.choice(80, 12, replace=False).tolist())
    first = {i: 1000 + i for i in range(320) if rng.random() < 0.9}
    last = {
        i: 1000 + i + int(rng.random() < 0.2) for i in range(320) if rng.random() < 0.85
    }
    invalid = [k for k in first.values() if rng.random() < 0.15]
    cloud = {k for k in first.values() if rng.random() < 0.7}
    graded = api["counts"](origins, changed, first, last, invalid, cloud)
    missing = api["counts"](origins, changed, first, last, invalid, None)
    assert sum(g["moved_slots"] for g in graded.values()) == 68
    assert sum(g["surviving_slots"] for g in graded.values()) == 308
    for key in ("new", "cached"):
        slots = [i for i, k in enumerate(origins) if k == key]
        eligible = [i for i in slots if i not in changed]
        verified = [
            i
            for i in eligible
            if i in first and first[i] not in invalid and first[i] == last.get(i)
        ]
        assert graded[key] == {
            "initial_slots": len(slots),
            "single_frame": sum(i in first for i in slots),
            "surviving_slots": len(eligible),
            "retained": len(verified),
            "moved_slots": sum(i < 80 for i in eligible),
            "moved": sum(i < 80 for i in verified),
            "reconstructed": sum(first[i] in cloud for i in verified),
        }
        assert missing[key] == {**graded[key], "reconstructed": None}
