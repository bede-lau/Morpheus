"""Source and orientation copies must never enter a new scan holdout."""

import json
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE.parent / "scripts/audit-scan-overlap.py"))
orient = runpy.run_path(str(HERE.parent / "scripts/prepare-gso-orientation.py"))[
    "orient"
]
example = runpy.run_path(str(HERE / "test_prepare_gso_orientation.py"))["example"]


def put(folder, name, key, width=10, *, upright=False):
    folder.mkdir(exist_ok=True)
    data, meta, _ = example(x=width)
    meta["object_id"] = key
    mesh = folder / (name + ".glb")
    mesh.write_bytes(orient(data, meta) if upright else data)
    mesh.with_suffix(".json").write_text(json.dumps(meta))
    return mesh


@pytest.fixture
def scans(tmp_path):
    source, previous = tmp_path / "new", tmp_path / "old"
    put(previous, "old", "Lamp")
    put(source, "new", "Ladle", 11)
    return source, previous


@pytest.mark.parametrize(
    ("key", "width", "fields"),
    [
        ("Lamp", 11, ["object_id"]),
        ("lamp", 11, ["object_id"]),
        ("Different", 10, ["binary_sha256"]),
        ("Lamp", 10, ["object_id", "binary_sha256"]),
    ],
)
def test_alias(scans, key, width, fields):
    source, previous = scans
    mesh = put(source, "new", key, width, upright=True)
    assert mesh.read_bytes() != (previous / "old.glb").read_bytes()
    expected = {"candidate": str(mesh), "matches": {str(previous / "old.glb"): fields}}
    assert api["audit"](source, [previous])["overlaps"] == [expected]


def test_duplicate_candidate(scans):
    source, previous = scans
    put(source, "second", "Another", 11, upright=True)
    overlaps = api["audit"](source, [previous])["overlaps"]
    assert overlaps[0]["matches"] == {str(source / "new.glb"): ["binary_sha256"]}


def test_cli_multiple_folders(scans, capsys):
    source, previous = scans
    assert api["main"]([str(source), str(previous)]) == 0
    assert json.loads(capsys.readouterr().out)["overlaps"] == []
    second = source.parent / "another"
    put(second, "unknown", "Ladle", 13)
    assert api["main"]([str(source), str(previous), str(second)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["previous_scans"] == 2 and len(report["overlaps"]) == 1


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "bad",
    [
        "no_mesh",
        "no_meta",
        "empty",
        "nested",
        "wrong_source",
        "blank",
        "duplicate",
        "truncated",
        "invalid",
    ],
)
def test_invalid_evidence(scans, index, bad):
    folder = scans[index]
    mesh = next(folder.glob("*.glb"))
    meta = mesh.with_suffix(".json")
    if bad == "no_mesh":
        mesh.unlink()
    elif bad == "no_meta":
        meta.unlink()
    elif bad == "empty":
        mesh.unlink()
        meta.unlink()
    elif bad == "nested":
        (folder / "hidden").mkdir()
    elif bad == "wrong_source":
        meta.write_text('{"object_id":"X"}')
    elif bad == "blank":
        meta.write_text('{"source":"Google Scanned Objects","object_id":" "}')
    elif bad == "duplicate":
        meta.write_text(
            '{"source":"Google Scanned Objects","object_id":"A","object_id":"B"}'
        )
    elif bad == "truncated":
        mesh.write_bytes(mesh.read_bytes()[:-1])
    elif bad == "invalid":
        meta.write_text("null")
    with pytest.raises(ValueError):
        api["audit"](scans[0], [scans[1]])


def test_missing_and_duplicate_history(scans):
    source, previous = scans
    for history in [[], [previous, previous]]:
        with pytest.raises(ValueError):
            api["audit"](source, history)
    with pytest.raises(SystemExit) as exc:
        api["main"]([str(source), str(previous / "missing")])
    assert exc.value.code == 2
