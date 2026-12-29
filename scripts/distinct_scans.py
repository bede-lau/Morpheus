"""Evaluation-only catalogue identity and counts for non-repeating shelf scenes."""

import json
from hashlib import sha256

import numpy as np


def fingerprint(triangles):
    """Order- and uniform-scale-independent signature, in upright asset coordinates."""
    p = np.asarray(triangles, dtype=float).reshape(-1, 3)
    if not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected a finite scan")
    scale = np.ptp(p, axis=0).max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate scan")
    p = (p - (p.max(axis=0) + p.min(axis=0)) / 2) / scale
    return sha256(
        np.unique(np.rint(p * 1e5).astype("<i4"), axis=0).tobytes()
    ).hexdigest()


def audit(path, names, load):
    raw = path.read_bytes()
    entries = json.loads(raw)["entries"]
    if len(names) != 332 or len(entries) != 332 or len(set(names)) != 332:
        raise ValueError("Expected 320 scans and 12 reserved replacements")
    ids = set()
    shapes = set()
    sources = {}
    for name, row in zip(sorted(names), entries, strict=True):
        obj = row["id"]
        if (
            not isinstance(obj, str)
            or not obj.strip()
            or obj != obj.strip()
            or obj in ids
            or row["alias"] != name
            or row["origin"] not in ("new", "cached")
        ):
            raise ValueError("Missing or repeated scan identifier")
        ids.add(obj)
        mesh = load(name)
        signature = fingerprint(mesh.triangles)
        if (
            mesh.revision != row["sha256"]
            or signature != row["shape"]
            or signature in shapes
        ):
            raise ValueError("Unexpected or repeated scan geometry")
        shapes.add(signature)
        # fixture() deliberately preserves the contiguous colour buffer across
        # rotation and rescaling. Keep the arrays alive to avoid ID recycling.
        if id(mesh.colors) in sources:
            raise ValueError("Repeated colour buffer")
        sources[id(mesh.colors)] = (mesh.colors, row["origin"])
    return sha256(raw).hexdigest(), sources


def assignment(catalog, before, after, changed):
    _, sources = catalog

    def keys(pieces):
        ids = [id(p[0][1]) for p in pieces]
        if len(ids) != 320 or len(set(ids)) != 320 or not set(ids) <= sources.keys():
            raise ValueError("Every rendered slot requires a distinct audited scan")
        return ids

    first, last = keys(before), keys(after)
    different = {i for i, (a, b) in enumerate(zip(first, last, strict=True)) if a != b}
    if (
        different != set(changed)
        or len(different) != 12
        or not different.issubset(range(80))
        or len(set(first) | set(last)) != 332
    ):
        raise ValueError("Unexpected reuse in held-out substitutions")
    return [sources[k][1] for k in first]


def counts(origins, changed, first, last, invalid, verified_cloud):
    """Verified box and measured ray owners, never proposal counts."""
    surviving = {
        s
        for s, k in first.items()
        if s not in changed and k not in invalid and last.get(s) == k
    }

    def group(slots):
        return {
            "initial_slots": len(slots),
            "single_frame": len(slots & first.keys()),
            "surviving_slots": len(slots - changed),
            "retained": len(slots & surviving),
            "moved_slots": sum(s < 80 for s in slots - changed),
            "moved": sum(s < 80 for s in slots & surviving),
            "reconstructed": sum(first[s] in verified_cloud for s in slots & surviving)
            if verified_cloud is not None
            else None,
        }

    return {
        key: group({i for i, origin in enumerate(origins) if origin == key})
        for key in ("new", "cached")
    }
