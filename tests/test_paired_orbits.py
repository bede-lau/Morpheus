"""No simulator or VLM required."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
from PIL import Image

here = Path(__file__).resolve().parent
source = here / "paired-orbits.py"
api = runpy.run_path(
    str(source if source.exists() else here.parent / "scripts" / source.name)
)


def fixture(root):
    folder = root / "images"
    folder.mkdir(parents=True)
    rows = []
    for i in range(20):
        image = Image.new("RGB", (224, 224), (i, 0, int(root.name == "other")))
        name = hashlib.sha256(image.tobytes()).hexdigest() + ".png"
        image.save(folder / name)
        rows.append(
            {
                "clip": f"rig{i // 2}-{i % 2}",
                "run": {"id": i},
                "native_sha256": str(i),
                "seed": i,
                "azimuth_offset_deg": -45 if root.name == "other" else 45,
                "path": name,
            }
        )
    (root / "manifest.json").write_text(json.dumps(rows))
    return rows


def test_disjoint_panels_are_lossless_and_anonymous(tmp_path):
    a, b = tmp_path / "first", tmp_path / "other"
    fixture(a)
    fixture(b)
    out = tmp_path / "anonymous"
    api["stage"](a, b, out, True)
    assert len(list(out.iterdir())) == 40
    for p in out.iterdir():
        with Image.open(p) as im:
            assert im.size == (456, 224)
            assert hashlib.sha256(im.tobytes()).hexdigest() + ".png" == p.name
            assert not im.info
            assert im.crop((224, 0, 232, 224)).getextrema() == ((127, 127),) * 3
            x, _, left = im.getpixel((0, 0))
            y, _, right = im.getpixel((232, 0))
            assert x // 2 == y // 2 and (left, right) == (0, 1)


@pytest.mark.parametrize(
    "fault",
    ["run", "clip", "native_sha256", "seed", "azimuth_offset_deg", "path", "pixels"],
)
def test_last_bad_pair_never_leaves_a_partial_batch(tmp_path, fault):
    a, b = tmp_path / "first", tmp_path / "other"
    fixture(a)
    rows = fixture(b)
    if fault == "pixels":
        Image.new("RGB", (224, 224)).save(b / "images" / rows[-1]["path"])
    else:
        rows[-1][fault] = "different"
        (b / "manifest.json").write_text(json.dumps(rows))
    with pytest.raises((ValueError, FileNotFoundError, KeyError)):
        api["stage"](a, b, tmp_path / "out", True)
    assert not (tmp_path / "out").exists()


def test_exact_overlap_abstention_and_unbound_do_not_mix():
    rows = [
        {"expected": truth, "p": answer}
        for truth, answer in [
            ("abc", "abc"),
            ("a abc", "abc"),
            ("ab", "abc"),
            ("abc", None),
            (None, "abc"),
            (None, None),
        ]
    ]
    assert api["score"](rows, "p") == {
        "named": 4,
        "bound": 3,
        "unbound": 1,
        "strict": 1,
        "partial": 2,
    }


def test_unknown_or_same_class_never_counted_as_verified_negative():
    rows = [
        {"clip": f"rig{i // 2}-{i % 2}", "expected": truth, "negative": answer}
        for i, (truth, answer) in enumerate(
            [
                ("abc", None),
                ("def", "abc"),
                ("ghi", "def"),
                (None, "ghi"),
                ("jkl", "abc"),
                ("jkl", None),
            ]
        )
    ]
    assert api["negative_metrics"](rows) == {
        "pairs": 6,
        "named": 4,
        "confirmed_different": 2,
        "confirmed_different_named": 1,
    }
