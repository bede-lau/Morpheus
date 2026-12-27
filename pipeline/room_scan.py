"""Read Gaussian splat files without a graphics library: SPZ 2 and 3, binary PLY, and .splat. Centres stay in the file's own units."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
from hashlib import sha256
from pathlib import Path
import struct
import zlib

import numpy as np

MAX_SPLATS, MAX_EXPANDED = 3_000_000, 256 * 2 ** 20
FORMATS = ("spz", "ply", "splat")
_SH0 = .28209479177387814
_BROKEN = "This scan is damaged or incomplete. Export it again as a Gaussian splat."


@dataclass(frozen=True)
class Scan:
    points: np.ndarray      # raw scan units
    radii: np.ndarray       # largest radius of each splat, raw units
    colours: np.ndarray     # 0 to 1, as stored for display
    opacity: np.ndarray
    sha256: str
    format: str

    @property
    def solid(self):
        return self.opacity >= .3


def _count(n):
    if not 1 <= n <= MAX_SPLATS:
        raise ValueError(_BROKEN if n < 1 else "Reduce the scan to 3 million splats or fewer.")
    return int(n)


def _spz(body):
    if body[:2] == b"\x1f\x8b":
        reader = zlib.decompressobj(31)
        body = reader.decompress(body, MAX_EXPANDED + 1)
        if len(body) > MAX_EXPANDED:
            raise ValueError("The scan expands past 256 MiB.")
    magic, version, count, degree, bits, _, _ = struct.unpack("<IIIBBBB", body[:16])
    if magic != 0x5053474E or version not in (2, 3) or degree > 3:
        raise ValueError(_BROKEN)
    n = _count(count)
    if len(body) < 16 + n * (19 if version == 2 else 20):
        raise ValueError(_BROKEN)
    data = np.frombuffer(body, np.uint8, n * 16, 16)
    packed = data[:9 * n].reshape(n, 3, 3).astype(np.int32)
    fixed = packed[..., 0] | packed[..., 1] << 8 | packed[..., 2] << 16
    points = ((fixed ^ 1 << 23) - (1 << 23)) / float(1 << bits)
    colours = .5 + _SH0 * (data[10 * n:13 * n].reshape(n, 3) / 255. - .5) / .15
    return points, np.exp(data[13 * n:16 * n].reshape(n, 3).max(axis=1) / 16. - 10), colours, data[9 * n:10 * n] / 255.


def _ply(body):
    head, mark, _ = body[:65536].partition(b"end_header")
    start = body.find(b"\n", len(head)) + 1
    if not mark or not start or b"format binary_little_endian 1.0" not in head:
        raise ValueError("Use a binary little-endian Gaussian PLY.")
    kinds = dict(char="i1", int8="i1", uchar="u1", uint8="u1", short="<i2", int16="<i2", ushort="<u2", uint16="<u2", int="<i4", int32="<i4",
                 uint="<u4", uint32="<u4", float="<f4", float32="<f4", double="<f8", float64="<f8")
    fields, count, element = [], 0, None
    for line in head.decode("ascii", "replace").splitlines():
        words = line.split()
        if words[:1] == ["element"]:
            if element is None and words[1] != "vertex":
                raise ValueError("This looks like a compressed PLY. Export a plain Gaussian PLY or an SPZ.")
            element = words[1]
            count = int(words[2]) if element == "vertex" else count
        elif words[:1] == ["property"] and element == "vertex":
            if len(words) != 3 or words[1] not in kinds:
                raise ValueError(_BROKEN)
            fields.append((words[2], kinds[words[1]]))
    kind, n = np.dtype(fields), _count(count)
    if not {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"} <= set(kind.names or ()):
        raise ValueError("This looks like a mesh or point cloud. Choose a Gaussian splat PLY.")
    if len(body) < start + n * kind.itemsize:
        raise ValueError(_BROKEN)
    rows = np.frombuffer(body, kind, n, start)
    stack = lambda names: np.stack([rows[k] for k in names], -1).astype(float)
    colours = .5 + _SH0 * stack(("f_dc_0", "f_dc_1", "f_dc_2")) if "f_dc_0" in kind.names else np.full((n, 3), .6)
    return stack("xyz"), np.exp(np.clip(stack(("scale_0", "scale_1", "scale_2")).max(axis=1), -30, 30)), colours, 1 / (1 + np.exp(-np.clip(rows["opacity"].astype(float), -60, 60)))


def _splat(body):
    if len(body) % 32:
        raise ValueError(_BROKEN)
    rows = np.frombuffer(body, np.dtype([("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)]), _count(len(body) // 32))
    return rows["p"].astype(float), rows["s"].max(axis=1).astype(float), rows["c"][:, :3] / 255., rows["c"][:, 3] / 255.


def parse(body, suffix):
    readers = dict(spz=_spz, ply=_ply, splat=_splat)
    if suffix not in readers:
        raise ValueError("Choose an SPZ, PLY or SPLAT scan.")
    try:
        points, radii, colours, opacity = readers[suffix](body)
    except (struct.error, zlib.error, gzip.BadGzipFile, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(_BROKEN) from exc
    if not (np.isfinite(points).all() and np.isfinite(radii).all() and np.isfinite(opacity).all()):
        raise ValueError(_BROKEN)
    arrays = [np.asarray(points, np.float64), np.asarray(radii, np.float64), np.clip(np.nan_to_num(colours), 0, 1), np.asarray(opacity, np.float64)]
    for array in arrays:
        array.setflags(write=False)
    return Scan(*arrays, sha256=sha256(body).hexdigest(), format=suffix)


def read(path):
    path = Path(path)
    return parse(path.read_bytes(), path.suffix[1:].lower())
