"""Check anonymous offline track staging against generated pixels only."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/inspect-track-views.py"))
prepare = api["prepare"]
stage = api["stage"]

LEFT = (235, 32, 5)
RIGHT = (9, 43, 128)
GRAY = (127, 127, 127)


def _frame(path, color):
    metadata = PngInfo()
    metadata.add_text("Description", "private-label")
    Image.new("RGB", (40, 20), color).save(path, pnginfo=metadata)


@pytest.fixture
def sample(tmp_path):
    clip = tmp_path / "root" / "demo"
    clip.mkdir(parents=True)
    report = tmp_path / "reports" / "demo.json"
    report.parent.mkdir()
    rows = []
    for t in range(5):
        x = 0 if t < 4 else 24
        _frame(clip / f"{t}.png", LEFT if t < 4 else RIGHT)
        rows.append({"tracks": [{"id": 5, "box": [x, 2, x + 16, 18]}]})
    report.write_text(json.dumps({"clip": "demo", "rows": rows, "start_frame": 0}))
    return clip, report, tmp_path / "output"


def _read(path, shape):
    with Image.open(path) as image:
        assert image.size == shape
        assert image.mode == "RGB"
        assert not image.info
        assert path.name == sha256(image.tobytes()).hexdigest() + ".png"
        return image.copy()


def test_roundtrip_payload_and_two_pixel_regions(sample):
    clip, report, output = sample
    rows = json.loads(report.read_text())["rows"]
    before = {p: p.read_bytes() for p in (*clip.iterdir(), report)}
    manifest = stage(clip.parent, report.parent, output)
    assert manifest == json.loads((output / "manifest.json").read_text())
    assert manifest == {"demo": prepare(clip, rows)}
    assert before == {p: p.read_bytes() for p in (*clip.iterdir(), report)}
    (run,) = manifest["demo"]
    assert (run["id"], run["start"], run["stop"]) == (5, 0, 5)
    assert [v["frame"] for v in run["views"]] == [0, 4]
    panel = _read(output / "paired" / run["panel"], (456, 224))
    assert panel.crop((224, 0, 232, 224)).getextrema() == ((127, 127),) * 3
    for i, view in enumerate(run["views"]):
        tile = _read(output / "single" / view["crop"], (224, 224))
        assert tile.getpixel((112, 112)) == (LEFT, RIGHT)[i]
        assert panel.crop((i * 232, 0, i * 232 + 224, 224)).tobytes() == tile.tobytes()
    _frame(clip / "4.png", (10, 43, 128))
    (changed,) = prepare(clip, rows)
    assert changed["panel"] != run["panel"]
    assert changed["views"][0] == run["views"][0]
    assert changed["views"][1]["crop"] != run["views"][1]["crop"]


def test_only_track_geometry_can_change_output(sample):
    clip, report, output = sample
    expected = stage(clip.parent, report.parent, output)
    data = json.loads(report.read_text())
    data.update(labels=["private-label"], current_memory={"GT": "private-label"})
    for row in data["rows"]:
        row.update(matched=[999], truth="private-label")
        row["tracks"][0].update(
            name="private-label", candidates=["private-label"], recognition="named"
        )
    report.write_text(json.dumps(data))
    (clip / "truth.json").write_text("malformed private-label")
    other = output.with_name("other")
    assert stage(clip.parent, report.parent, other) == expected
    for path in output.rglob("*"):
        if path.is_file():
            assert (other / path.relative_to(output)).read_bytes() == path.read_bytes()
            assert b"private-label" not in path.read_bytes()


@pytest.mark.parametrize("color", [LEFT, GRAY])
def test_duplicate_or_blank_crop_does_not_create_second_witness(sample, color):
    clip, report, output = sample
    # Equal padding on both sides gives byte-identical normalized crops.
    _frame(clip / "4.png", color)
    (run,) = stage(clip.parent, report.parent, output)["demo"]
    assert len(run["views"]) == 2
    assert run["panel"] is None
    assert not list((output / "paired").iterdir())
    assert len(list((output / "single").iterdir())) == (1 if color == LEFT else 2)


def test_gap_is_never_bridged_by_a_panel(sample):
    clip, report, output = sample
    data = json.loads(report.read_text())
    data["rows"][2] = {"tracks": []}
    report.write_text(json.dumps(data))
    runs = stage(clip.parent, report.parent, output)["demo"]
    assert [(r["start"], r["stop"], r["panel"]) for r in runs] == [
        (0, 2, None),
        (3, 5, None),
    ]


@pytest.mark.parametrize(
    "mutation", ["clip", "offset", "bounds", "duplicate", "empty", "invalid_filename"]
)
def test_bad_report_cannot_publish_partial_output(sample, mutation):
    clip, report, output = sample
    data = json.loads(report.read_text())
    tracks = data["rows"][4]["tracks"]
    if mutation == "clip":
        data["clip"] = "elsewhere"
    elif mutation == "offset":
        data["start_frame"] = 1
    elif mutation == "bounds":
        tracks[0]["box"][2] = 40.1
    elif mutation == "duplicate":
        tracks.append(tracks[0])
    elif mutation == "empty":
        report.unlink()
    else:
        report = report.rename(report.parent / "...json")
        data["clip"] = ".."
    if report.exists():
        report.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        stage(clip.parent, report.parent, output)
    assert not output.exists()


def test_bad_later_clip_leaves_no_staged_artifacts(sample):
    clip, report, output = sample
    data = json.loads(report.read_text())
    data["clip"] = "second"
    (report.parent / "second.json").write_text(json.dumps(data))
    before = set(output.parent.iterdir())
    with pytest.raises(FileNotFoundError):
        stage(clip.parent, report.parent, output)
    assert set(output.parent.iterdir()) == before


def test_existing_output_or_dangling_link_is_untouched(sample):
    clip, report, output = sample
    stage(clip.parent, report.parent, output)
    before = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        stage(clip.parent, report.parent, output)
    assert (output / "manifest.json").read_bytes() == before
    link = output.with_name("link")
    link.symlink_to("missing")
    with pytest.raises(FileExistsError):
        stage(clip.parent, report.parent, link)
    assert link.is_symlink()


def test_crop_is_local_to_padded_prediction_even_with_multiple_tracks(sample):
    clip, report, output = sample
    frame = Image.new("RGB", (40, 20), LEFT)
    frame.paste(RIGHT, (20, 0, 40, 20))
    frame.save(clip / "0.png")
    data = json.loads(report.read_text())
    data["rows"] = [
        {
            "tracks": [
                {"id": 1, "box": [0, 0, 18, 18]},
                {"id": 2, "box": [22, 2, 40, 20]},
            ]
        }
    ]
    report.write_text(json.dumps(data))
    runs = stage(clip.parent, report.parent, output)["demo"]
    assert len(runs) == 2
    for run, color in zip(runs, [LEFT, RIGHT], strict=True):
        image = _read(output / "single" / run["views"][0]["crop"], (224, 224))
        assert image.getextrema() == tuple((v, v) for v in color)
