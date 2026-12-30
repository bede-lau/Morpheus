"""Visual descriptions for solid stand-ins in measured work cells."""

import numpy as np

from .carry_monitor import colors_of, palette
from .policy_rig import to_base
from .room_manipulation import GRIP


def description(name):
    words = name.split()
    if len(words) == 1 and words[0] == "sponge":
        return "yellow", "box", True
    if len(words) == 1:
        color, noun = None, words[0]
    elif len(words) == 2 and words[0] in ("red", "yellow", "green", "blue"):
        color, noun = words
    else:
        return None
    shape = {
        "mug": "cylinder",
        "cup": "cylinder",
        "cylinder": "cylinder",
        "box": "box",
        "sponge": "box",
    }.get(noun)
    return (color, shape, noun == "sponge") if shape else None


def color_matches(rgb, color):
    if color is None:
        return True
    r, g, b = np.asarray(rgb, float).T
    margin = 0.16 * np.maximum(np.maximum(r, g), b)
    lead = {
        "red": r - np.maximum(g, b),
        "green": g - np.maximum(r, b),
        "blue": b - np.maximum(r, g),
        "yellow": np.minimum(r, g) - b,
    }[color]
    matches = (lead > margin) & (margin > 5)
    if color == "yellow":
        matches &= np.maximum(r, g) < 1.45 * np.minimum(r, g)
    return bool(len(rgb) and np.mean(matches) >= 0.8)


def select(spec, candidates):
    color, shape, shallow = spec
    matches = []
    for candidate in candidates:
        if (
            candidate.grasp_cloud is None
            or candidate.surface_rgb is None
            or candidate.large
        ):
            continue
        if not color_matches(candidate.surface_rgb, color):
            continue
        points, support = candidate.grasp_cloud
        top = np.quantile(points[:, 2], 0.95)
        face = points[points[:, 2] >= top - 0.004, :2]
        if len(face) < 16:
            continue
        angles = np.linspace(0, np.pi / 2, 18, endpoint=False)
        c, s = np.cos(angles), np.sin(angles)
        spans = np.ptp(
            face
            @ np.stack(
                (np.stack((c, s), axis=-1), np.stack((-s, c), axis=-1)), axis=-1
            ),
            axis=1,
        )
        short, long = np.sort(spans[np.argmin(np.prod(spans, axis=1))])
        if short <= 0.01 or shallow and (short > GRIP or top - support > 0.85 * short):
            continue
        # A solid round top keeps its width when turned; a box has wider diagonal spans.
        ratio = spans.max() / long
        if (
            shape == "cylinder"
            and ratio < 1.12
            and long < 1.24 * short
            or shape == "box"
            and ratio > 1.12
        ):
            matches.append(candidate.grasp_cloud)
    return (
        (matches[0], "seen")
        if len(matches) == 1
        else (None, "ambiguous" if matches else "absent")
    )


def view(points, rgb, depth, camera):
    hist = palette(colors_of(points, rgb, depth, camera)).ravel()
    return (hist / max(np.linalg.norm(hist), 1e-9)).tolist()


def surface(landmark, image, support):
    """Use the visible top of the calibrated box, not a simulated object's pose."""
    _, at, quat, size = landmark
    w, _, _, z = quat
    c, s = 1 - 2 * z * z, 2 * w * z
    local = (image[:, :2] - to_base(at)[:2]) @ np.array(((c, -s), (s, c)))
    high = to_base(at)[2] + size[2] / 2
    visible = image[
        (np.abs(image[:, 2] - high) < 0.006)
        & (np.abs(local) <= np.array(size[:2]) / 2 + 0.004).all(axis=1)
    ]
    if len(visible) < 24:
        return None
    return visible, support
