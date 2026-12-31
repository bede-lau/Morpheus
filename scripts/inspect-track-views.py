"""Stage anonymous single, paired or quality-selected temporal RGB crops.

No truth files, embeddings, candidate names or simulator state are consulted.
The complete clip is used. Captions are offline proposals only.
"""

import argparse
import hashlib
import json
import sys
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.track_views import (
    extract_context_crop,
    fragment_vetoes,
    select_quality_views,
    select_views,
)


def _tile(frame, box):
    x, y, u, v = box
    if not (0 <= x < u <= frame.width and 0 <= y < v <= frame.height):
        raise ValueError("Track outside RGB frame")
    pad = max(2, round(max(u - x, v - y) * 0.08))
    patch = frame.crop(
        (
            max(0, floor(x) - pad),
            max(0, floor(y) - pad),
            min(frame.width, ceil(u) + pad),
            min(frame.height, ceil(v) + pad),
        )
    )
    return ImageOps.pad(
        patch, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
    )


def _write(folder, image):
    # Rebuild the RGB image to discard camera tags and PNG text chunks.
    data = image.tobytes()
    name = hashlib.sha256(data).hexdigest() + ".png"
    if folder is not None:
        Image.frombytes("RGB", image.size, data).save(folder / name)
    return name


def _read(clip, frame):
    with Image.open(clip / f"{frame}.png", formats=("PNG",)) as source:
        return source.convert("RGB")


def _prepare_temporal(clip, rows, output, *, consistent_pairs):
    frames = (np.asarray(_read(clip, t)) for t in range(len(rows)))
    runs = select_quality_views(rows, frames, consistent_pairs=consistent_pairs)
    for run in runs:
        seen = set()
        for view in run["views"]:
            rgb = np.asarray(_read(clip, view["frame"]))
            view["crop"] = _write(output, extract_context_crop(rgb, view["box"]))
            seen.add(view["crop"])
        if len(seen) != len(run["views"]):
            run["views"] = []
    return runs


def prepare(clip, rows, output=None, *, temporal_context=False, consistent_pairs=False):
    """Produce a manifest or recompute it from pixels for independent grading."""
    if temporal_context:
        return _prepare_temporal(
            clip, list(rows), output, consistent_pairs=consistent_pairs
        )
    if consistent_pairs:
        raise ValueError("Pair consistency requires temporal context")
    runs = select_views(rows)
    requests = {}
    for run in runs:
        for view in run["views"]:
            requests.setdefault(view["frame"], []).append(view)
    for t, views in requests.items():
        rgb = _read(clip, t)
        for view in views:
            view["image"] = _tile(rgb, view["box"])
    for run in runs:
        pair = Image.new("RGB", (456, 224), (127, 127, 127))
        seen = set()
        for i, view in enumerate(run["views"]):
            tile = view.pop("image")
            pair.paste(tile, (232 * i, 0))
            digest = _write(output / "single" if output else None, tile)
            view["crop"] = digest
            if tile.getextrema() != ((127, 127),) * 3:
                seen.add(digest)
        run["panel"] = (
            _write(output / "paired" if output else None, pair)
            if len(seen) == 2
            else None
        )
    return runs


def stage(
    root,
    reports,
    output,
    *,
    temporal_context=False,
    consistent_pairs=False,
    guard_fragments=False,
):
    if guard_fragments and not (temporal_context and consistent_pairs):
        raise ValueError("Fragment guard requires consistent temporal pairs")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "crops"
        for kind in ("temporal",) if temporal_context else ("single", "paired"):
            (target / kind).mkdir(parents=True)
        manifest = {}
        withheld = []
        for path in sorted(reports.glob("*.json")):
            clip = path.stem
            if clip in ("", ".", ".."):
                raise ValueError("Invalid clip filename")
            data = json.loads(path.read_text())
            if data["clip"] != clip or data["start_frame"] != 0:
                raise ValueError("Mismatched track report")
            manifest[clip] = prepare(
                root / clip,
                data["rows"],
                target / "temporal" if temporal_context else target,
                temporal_context=temporal_context,
                consistent_pairs=consistent_pairs,
            )
            if guard_fragments:
                # Reproduce the pre-veto selection, including duplicate suppression.
                # Only the consistent manifest and its pixels reach the captioner.
                original = prepare(root / clip, data["rows"], temporal_context=True)
                runs = manifest[clip]
                for index in sorted(fragment_vetoes(data["rows"], original, runs)):
                    run = runs[index]
                    withheld.append([clip, run["id"], run["start"], run["stop"]])
        if not manifest:
            raise ValueError("No display reports")
        payload = json.dumps(manifest, allow_nan=False).encode()
        (target / "manifest.json").write_bytes(payload)
        if guard_fragments:
            review = {
                "manifest_sha256": hashlib.sha256(payload).hexdigest(),
                "withhold": withheld,
            }
            (target / "fragment-guard.json").write_text(json.dumps(review))
        target.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reports", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--temporal-context",
        action="store_true",
        help="Stage quality-selected wide-context crops and a temporal grouping manifest",
    )
    parser.add_argument(
        "--consistent-pairs",
        action="store_true",
        help="Withhold interrupted temporal pairs. Use the same flag when grading.",
    )
    parser.add_argument(
        "--guard-fragments",
        action="store_true",
        help="Record immediate continuations of vetoed pairs for guarded captioning",
    )
    args = parser.parse_args()
    if args.guard_fragments and not args.consistent_pairs:
        parser.error("--guard-fragments requires --consistent-pairs")
    if args.consistent_pairs and not args.temporal_context:
        parser.error("--consistent-pairs requires --temporal-context")
    result = stage(**vars(args))
    print(json.dumps({"clips": len(result), "runs": sum(map(len, result.values()))}))


if __name__ == "__main__":
    main()
