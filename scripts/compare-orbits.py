import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_image(path, expected):
    with Image.open(path, formats=("PNG",)) as im:
        digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    require(digest == expected, "Exposure pixels mismatched")


def compare(scripts, root, reports, first, first_names, other, other_names):
    grade = runpy.run_path(str(scripts / "grade-track-views.py"))
    select = runpy.run_path(str(scripts / "render-track-orbits.py"))["select"]
    read = grade["replay"]["_read"]
    owner = grade["_owner"]
    v7 = read(first / "manifest.json")
    v8 = read(other / "manifest.json")
    require(len(v7) == len(v8) == 20, "Expected 20 pairs")
    clips = sorted(p.stem for p in reports.glob("*.json"))
    require(
        len(set(clips)) == 20 and [r["clip"] for r in v7] == clips,
        "Unexpected camera order",
    )
    require(len({r["path"] for r in v7 + v8}) == 40, "Duplicate views")
    captions = []
    durations = []
    require(
        read(first_names)["model_dir"] == read(other_names)["model_dir"],
        "Model mismatch",
    )
    for records, p, base in [(v7, first_names, first), (v8, other_names, other)]:
        item = read(p)
        require(
            item["instruction_sha256"]
            == hashlib.sha256(grade["PROMPT"].encode()).hexdigest(),
            "Prompt mismatch",
        )
        require(
            all(v["pixel_size"] == [224, 224] for v in item["results"]),
            "Unexpected dimensions",
        )
        for r in records:
            require(Path(r["path"]).name == r["path"], "Unexpected exposure path")
            check_image(base / "images" / r["path"], r["path"].removesuffix(".png"))
        names, _ = grade["_captions"](item, {r["path"] for r in records})
        captions.append(names)
        durations.append({r["path"]: r["elapsed_s"] * 1000 for r in item["results"]})
    rows = []
    for index, (a, b) in enumerate(zip(v7, v8, strict=True)):
        require(
            all(a[k] == b[k] for k in ("clip", "run", "seed", "native_sha256")),
            "Mismatched pair",
        )
        require(
            a.get("azimuth_offset_deg", 45) == 45 and b["azimuth_offset_deg"] == -45,
            "Mismatched orbit directions",
        )
        clip = a["clip"]
        truth = read(root / clip / "truth.json")
        report = read(reports / f"{clip}.json")
        run, selected = select(report["rows"], index)
        require(run == a["run"] and report["clip"] == clip, "Selection mismatch")
        check_image(root / clip / f"{selected['frame']}.png", a["native_sha256"])
        display, _ = grade["replay"]["_inputs"](report, truth, independent=True)
        slot = owner(a["run"], display)
        expected = None if slot is None else grade["_word"](truth["objects"][slot])
        first_answer = captions[0][a["path"]]
        second_answer = captions[1][b["path"]]
        rows.append(
            {
                "clip": clip,
                "slot": slot,
                "expected": expected,
                "first": first_answer,
                "second": second_answer,
                "agree": first_answer if first_answer == second_answer else None,
            }
        )
    result = {}
    for method in ("first", "second", "agree"):
        named = [r for r in rows if r[method]]
        bound = [r for r in named if r["expected"]]
        result[method] = {
            "named": len(named),
            "unbound": len(named) - len(bound),
            "bound": len(bound),
            "strict": sum(r[method] == r["expected"] for r in bound),
            "partial": sum(
                bool(set(r[method].split()) & set(r["expected"].split())) for r in bound
            ),
        }
    for i, (method, records) in enumerate([("first", v7), ("second", v8)]):
        ms = [durations[i][r["path"]] for r in records]
        render = [r["render_ms"] for r in records]
        result[method]["p50_p95_ms"] = {
            k: np.percentile(v, [50, 95]).round(2).tolist()
            for k, v in [
                ("model", ms),
                ("optical", render),
                ("combined", np.add(ms, render)),
            ]
        }
    return {"metrics": result, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in (
        "scripts",
        "root",
        "reports",
        "first",
        "first_names",
        "other",
        "other_names",
    ):
        p.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
