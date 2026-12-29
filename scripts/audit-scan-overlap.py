"""Reject reused GSO scans before rendering. Supply flat GLB + JSON directories.

Renames leave the GSO object ID intact. Orientation edits leave the embedded
binary buffer intact. Neither key proves novelty outside the supplied history,
or catches a re-encoded scan with a falsified ID. Run mesh validation separately.
"""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.local_props import _chunks


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate metadata key")
    return result


def _invalid_number(value):
    raise ValueError(f"Invalid metadata number {value}")


def _scans(folder):
    files = list(folder.iterdir())
    meshes = sorted(p for p in files if p.suffix.lower() == ".glb")
    sidecars = {p for p in files if p.suffix.lower() == ".json"}
    if (
        not meshes
        or len(sidecars) != len(meshes)
        or sidecars != {p.with_suffix(".json") for p in meshes}
        or any(p.is_dir() for p in files)
    ):
        raise ValueError(f"Expected flat GLB and sidecar pairs in {folder}")
    for mesh in meshes:
        sidecar = mesh.with_suffix(".json")
        for path, limit in ((sidecar, 1024**2), (mesh, 64 * 1024**2)):
            if (
                path.is_symlink()
                or not path.is_file()
                or not 0 < path.stat().st_size <= limit
            ):
                raise ValueError(f"Invalid file {path}")
        metadata = json.loads(
            sidecar.read_bytes(),
            object_pairs_hook=_unique,
            parse_constant=_invalid_number,
        )
        if (
            not isinstance(metadata, dict)
            or metadata.get("source") != "Google Scanned Objects"
        ):
            raise ValueError(f"Expected GSO metadata in {sidecar}")
        key = metadata.get("object_id")
        if (
            not isinstance(key, str)
            or not key.strip()
            or key != key.strip()
            or not key.isprintable()
        ):
            raise ValueError(f"Invalid object_id in {sidecar}")
        try:
            _, payload = _chunks(mesh.read_bytes())
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError(f"Invalid GLB {mesh}") from exc
        yield {
            "path": str(mesh),
            "object_id": key,
            "binary_sha256": sha256(payload).hexdigest(),
        }


def audit(source, previous):
    previous = list(previous)
    if not previous or len({p.resolve() for p in previous}) != len(previous):
        raise ValueError("Supply distinct previous directories")
    fields = ("object_id", "binary_sha256")
    index = {}
    count = 0
    for folder in previous:
        for item in _scans(folder):
            count += 1
            for field in fields:
                index.setdefault((field, item[field].casefold()), []).append(
                    item["path"]
                )
    candidates = list(_scans(source))
    overlaps = []
    for item in candidates:
        matches = {}
        for field in fields:
            key = (field, item[field].casefold())
            for path in index.get(key, ()):
                matches.setdefault(path, []).append(field)
            # Also reject duplicates within the proposed holdout.
            index.setdefault(key, []).append(item["path"])
        if matches:
            overlaps.append({"candidate": item["path"], "matches": matches})
    return {"previous_scans": count, "candidates": candidates, "overlaps": overlaps}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        result = audit(args.source, args.previous)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(bool(result["overlaps"]))


if __name__ == "__main__":
    raise SystemExit(main())
