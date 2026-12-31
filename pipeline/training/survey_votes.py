"""Optional dense RGB-D vote reduction. Other inputs keep the NumPy path."""

import ctypes
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def kernel():
    """Build the bundled C loop once per process in a private directory."""
    source = Path(__file__).with_suffix(".c")
    flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    try:
        with tempfile.TemporaryDirectory(prefix="morpheus-survey-") as folder:
            path = Path(folder) / "votes.so"
            subprocess.run(
                [
                    "/usr/bin/cc",
                    "-std=c11",
                    "-O3",
                    "-ffp-contract=off",
                    flag,
                    "-fPIC",
                    str(source),
                    "-lm",
                    "-o",
                    str(path),
                ],
                check=True,
                capture_output=True,
                timeout=15,
            )
            lib = ctypes.CDLL(str(path))
            fn = lib.survey_votes
    except (OSError, subprocess.SubprocessError):
        return None
    pointer = np.ctypeslib.ndpointer
    flags = "C_CONTIGUOUS, ALIGNED"
    real = pointer(dtype=np.float64, ndim=2, flags=flags)
    index = pointer(dtype=np.int32, flags=flags)
    image = pointer(dtype=np.float32, ndim=2, flags=flags)
    fn.argtypes = [ctypes.c_size_t] * 4 + [
        real,
        real,
        index,
        ctypes.c_int32,
        pointer(dtype=np.int16, ndim=2, flags=flags),
        index,
        ctypes.c_int32,
        pointer(dtype=np.uint8, ndim=3, flags=flags),
        image,
        image,
        real,
    ]
    fn.restype = None
    blob = pointer(dtype=np.uint8, flags=flags)
    lib.survey_connected.argtypes = [ctypes.c_size_t] * 4 + [
        image,
        real,
        index,
        blob,
        blob,
    ]
    lib.survey_projected.argtypes = [ctypes.c_size_t] * 5 + [
        real,
        index,
        pointer(dtype=np.int16, ndim=2, flags=flags),
        index,
        blob,
        image,
        image,
        pointer(dtype=np.float64, ndim=1, flags=flags),
        pointer(dtype=np.float64, ndim=1, flags=flags),
        ctypes.c_double,
        index,
        index,
    ]
    lib.survey_extents.argtypes = [ctypes.c_size_t] * 2 + [
        pointer(dtype=np.int64, ndim=1, flags=flags),
        real,
        index,
        real,
        real,
        blob,
    ]
    lib.survey_extents.restype = None
    lib.survey_inside.argtypes = [ctypes.c_size_t] * 3 + [
        real,
        index,
        pointer(dtype=np.int64, flags=flags),
        index,
        blob,
        index,
    ]
    lib.survey_connected.restype = lib.survey_projected.restype = (
        lib.survey_inside.restype
    ) = None
    wide = pointer(dtype=np.int64, ndim=2, flags=flags)
    lib.survey_pixels.argtypes = [ctypes.c_size_t] * 6 + [
        index,
        blob,
        index,
        index,
        wide,
        wide,
    ]
    lib.survey_pixels.restype = ctypes.c_int
    lib.survey_moments.argtypes = [ctypes.c_size_t] * 4 + [
        real,
        index,
        wide,
        pointer(dtype=np.int16, ndim=2, flags=flags),
        index,
        blob,
        image,
        real,
    ]
    lib.survey_moments.restype = None
    vector = pointer(dtype=np.float64, ndim=1, flags=flags)
    lib.survey_raster.argtypes = [ctypes.c_size_t] * 2 + [
        real,
        vector,
        vector,
        index,
        real,
        pointer(dtype=np.int16, ndim=2, flags=flags),
        image,
    ]
    lib.survey_raster.restype = ctypes.c_int
    lib.survey_pool.argtypes = [ctypes.c_size_t] * 2 + [image, image]
    lib.survey_pool.restype = None
    fn.library = lib
    return fn


def reduce_votes(fn, q, offsets, source, i, colors, b, j):
    n, m = len(q), len(offsets)
    h, w = b.labels.shape
    if (
        not n
        or q.shape != (n, 3)
        or offsets.shape != (m, 3)
        or colors.shape != (n, 3)
        or source.shape != (n,)
        or b.rgb.shape != (h, w, 3)
        or b.view.depth.shape != (h, w)
        or b.near.shape != (h, w)
    ):
        raise ValueError("Inconsistent survey buffers")
    out = np.empty((m, 6), dtype=np.float64)
    fn(
        n,
        m,
        h,
        w,
        q,
        offsets,
        np.ascontiguousarray(source),
        i,
        np.ascontiguousarray(colors),
        b.labels,
        j,
        b.rgb,
        b.view.depth,
        b.near,
        out,
    )
    return out


def _buffer(x, dtype, shape):
    return (
        isinstance(x, np.ndarray)
        and x.shape == shape
        and x.dtype == dtype
        and x.flags.c_contiguous
        and x.flags.aligned
    )


def connected(view, patches):
    """Only eliminate the sort if both axes provably have gaps below 10 mm."""
    depth = view.depth
    n = len(patches)
    if not 96 <= n <= 8192 or not isinstance(depth, np.ndarray) or depth.ndim != 2:
        return None
    h, w = depth.shape
    if (
        not _buffer(depth, np.float32, (h, w))
        or not max(h, w) <= 16384
        or not _buffer(view.rays, np.float64, (3, 3))
        or not np.all(np.abs(view.rays[:2]) <= 16)
    ):
        return None
    fn = kernel()
    if fn is None:
        return None
    packed = _masks(patches, h, w)
    if packed is None:
        return None
    boxes, masks = packed
    ok = np.zeros(n, dtype=np.uint8)
    fn.library.survey_connected(h, w, n, len(masks), depth, view.rays, boxes, masks, ok)
    return ok


def projected(a, b, q):
    """Gather projected votes and contradiction counts, using the same NumPy rays."""
    n, m = len(a.rows), len(b.rows)
    if not (
        0 < n <= 512
        and 0 <= m <= 512
        and isinstance(q, np.ndarray)
        and q.ndim == 2
        and b.labels.ndim == 2
    ):
        return None
    k = len(q)
    h, w = b.labels.shape
    if (
        k > 512 * n
        or not _buffer(q, np.float64, (k, 3))
        or not _buffer(a.source, np.int32, (k,))
        or not _buffer(a.colors, np.int16, (k, 3))
        or not _buffer(b.labels, np.int32, (h, w))
        or not _buffer(b.rgb, np.uint8, (h, w, 3))
        or not _buffer(b.view.depth, np.float32, (h, w))
        or not _buffer(b.near, np.float32, (h, w))
        or not _buffer(b.view.rays, np.float64, (3, 3))
        or b.view.origin.shape != (3,)
    ):
        return None
    fn = kernel()
    if fn is None:
        return None
    votes = np.zeros((n, m), np.int32)
    counts = np.zeros((4, n), np.int32)
    levels = np.asarray([row.get("support_z") for row in a.rows], float)
    if levels.shape != (n,):
        return None
    fn.library.survey_projected(
        n,
        m,
        h,
        w,
        k,
        q,
        a.source,
        a.colors,
        b.labels,
        b.rgb,
        b.view.depth,
        b.near,
        levels,
        b.view.rays[2],
        float(b.view.origin[2]),
        votes,
        counts,
    )
    return votes, *counts


def extents(base, lo, hi, valid):
    n = len(base.rows)
    if not 0 < n <= 512 or base.world.ndim != 2:
        return
    size = len(base.world)
    if (
        size > 512 * n
        or not _buffer(base.world, np.float64, (size, 3))
        or not _buffer(base.offsets, np.int64, (n + 1,))
        or not _buffer(base.source, np.int32, (size,))
        or not _buffer(lo, np.float64, (n, 2))
        or not _buffer(hi, np.float64, (n, 2))
        or not _buffer(valid, bool, (n,))
        or not all(x.flags.writeable for x in (lo, hi, valid))
        or base.offsets[0] != 0
        or base.offsets[-1] != size
        or (np.diff(base.offsets) < 0).any()
    ):
        return
    fn = kernel()
    if fn is not None:
        fn.library.survey_extents(
            n, size, base.offsets, base.world, base.source, lo, hi, valid.view(np.uint8)
        )


def inside(q, source, winner, boxes):
    if (
        q.ndim != 2
        or winner.ndim != 1
        or not 0 < len(winner) <= 512
        or len(q) > 512 * len(winner)
        or not _buffer(q, np.float64, (len(q), 3))
        or not _buffer(source, np.int32, (len(q),))
        or not _buffer(winner, np.int64, (len(winner),))
        or boxes.ndim != 2
        or boxes.shape[1] != 4
        or not 0 < len(boxes) <= 512
        or boxes.dtype.kind not in "iu"
        or boxes.min() < 0
        or boxes.max() > np.iinfo(np.int32).max
    ):
        raise ValueError("Inconsistent overlap buffers")
    mask = np.zeros(len(q), np.uint8)
    hits = np.zeros(len(winner), np.int32)
    boxes = np.ascontiguousarray(boxes, np.int32)
    kernel().library.survey_inside(
        len(winner), len(boxes), len(q), q, source, winner, boxes, mask, hits
    )
    return mask.view(bool), hits


def _masks(patches, h, w):
    n = len(patches)
    boxes = np.asarray([r["box"] for r in patches])
    if (
        boxes.shape != (n, 4)
        or boxes.dtype.kind not in "iu"
        or (boxes < 0).any()
        or (boxes > [w, h, w, h]).any()
        or (boxes[:, :2] >= boxes[:, 2:]).any()
    ):
        raise ValueError("Invalid survey boxes")
    boxes = np.ascontiguousarray(boxes, dtype=np.int32)
    parts = []
    size = 0
    for r in patches:
        x, y, u, v = r["box"]
        mask = r["mask"]
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != bool
            or mask.shape != (v - y, u - x)
        ):
            raise ValueError("Inconsistent survey mask")
        size += mask.size
        if size > 4 * h * w:
            return None
        parts.append(mask.ravel())
    masks = np.concatenate(parts).view(np.uint8)
    return boxes, masks


def sample_pixels(patches, shape):
    """Return duplicate-aware labels and the two independent pixel samples."""
    h, w = shape
    n = len(patches)
    if not (
        96 <= n <= 512 and 0 < h <= 16384 and 0 < w <= 16384 and h * w <= 12_000_000
    ):
        return None
    fn = kernel()
    if fn is None or any(r["partial"] for r in patches):
        return None
    packed = _masks(patches, h, w)
    if packed is None:
        return None
    boxes, masks = packed
    lengths = np.asarray([np.count_nonzero(r["mask"]) for r in patches], np.int32)
    if lengths.min() < 25:
        return None
    step = (lengths + 1023) // 1024
    surface_sizes = (lengths + step - 1) // step
    offsets = np.r_[0, np.cumsum(np.minimum(lengths, 512))]
    labels = np.full((h, w), -1, np.int32)
    xy = np.empty((int(offsets[-1]), 2), np.int64)
    anchors = np.empty((int(surface_sizes.sum()), 2), np.int64)
    if not fn.library.survey_pixels(
        h,
        w,
        n,
        len(masks),
        len(xy),
        len(anchors),
        boxes,
        masks,
        lengths,
        labels,
        xy,
        anchors,
    ):
        return None
    return labels, xy, offsets, np.split(anchors, np.cumsum(surface_sizes)[:-1])


def moments(base, current, q, ids, samples, target):
    """Return exact integer colour moments or leave unusual buffers to NumPy."""
    n = len(base.rows)
    h, w = current.labels.shape
    if not 96 <= n <= 512 or not _buffer(samples, np.int64, (len(samples),)):
        return None
    k = len(samples)
    if (
        not 0 < k <= 512 * n
        or not _buffer(q, np.float64, (k, 3))
        or not _buffer(ids, np.int32, (k,))
        or not _buffer(target, np.int64, (n, 4))
        or not _buffer(current.labels, np.int32, (h, w))
        or not _buffer(current.view.depth, np.float32, (h, w))
        or not _buffer(current.rgb, np.uint8, (h, w, 3))
        or base.colors.ndim != 2
        or not _buffer(base.colors, np.int16, (len(base.colors), 3))
    ):
        return None
    fn = kernel()
    if fn is None:
        return None
    colors = base.colors.take(samples, axis=0)
    out = np.zeros((n, 18))
    fn.library.survey_moments(
        h,
        w,
        n,
        k,
        q,
        ids,
        target,
        colors,
        current.labels,
        current.rgb,
        current.view.depth,
        out,
    )
    return out


def rasterize(frame, centers, size, levels):
    # Kernel initialization may release the GIL. Pass the exact arrays checked below.
    source, world, colors = frame.source, frame.world, frame.colors
    n, m = len(centers), len(source)
    if not (
        96 <= n <= 512
        and 0 < m <= n * 512
        and _buffer(centers, np.float64, (n, 3))
        and _buffer(size, np.float64, (n,))
        and _buffer(levels, np.float64, (n,))
        and _buffer(source, np.int32, (m,))
        and _buffer(world, np.float64, (m, 3))
        and _buffer(colors, np.int16, (m, 3))
    ):
        return None
    fn = kernel()
    if fn is None:
        return None
    out = np.zeros((n * 256, 5), np.float32)
    if not fn.library.survey_raster(
        n, m, centers, size, levels, source, world, colors, out
    ):
        return None
    return out


def pooled(vectors, group):
    n = len(vectors)
    if not (
        group in (2, 8) and 96 <= n <= 512 and _buffer(vectors, np.float32, (n, 1280))
    ):
        return None
    fn = kernel()
    if fn is None:
        return None
    out = np.zeros((n, 1280 // (group * group)), np.float32)
    fn.library.survey_pool(n, group, vectors, out)
    return out
