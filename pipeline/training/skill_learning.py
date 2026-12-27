"""Goal-parameterised pick-and-carry skill for the G1 in the kitchen.

A request becomes one composable goal (a target on a mapped surface plus a
centimetre offset). The policy parameters are searched by the real physics;
nothing here can declare a success that a simulation did not report.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import re

from .kitchen import layout

OBJECT = "bowl"
# Simulation rigs. Exactly one is selected by MORPHEUS_TRANSFER_RIG per process;
# there is no fallback between them because their policies are not interchangeable.
RIGS = {
    "g1": dict(module="g1_transfer", label="Modified G1 (supported base, added gripper)",
               note="Learned on a modified G1 with a supported base and an added gripper in the registered kitchen; not the stock G1."),
    "proxy": dict(module="transfer_rig", label="Proxy rig (simplified G1-sized Cartesian gripper)",
                  note="A stand-in, not a G1 hardware policy. Its parameters do not transfer to the G1."),
}
PROXY_SURFACES = ("oven",)  # the proxy rig places on the oven surface only, for now
# Where that rig can set the bowl down: 18 cm either side in X, 15 cm in Y, on the .85 support.
# ±18 cm in X and ±15 cm in Y around OVEN, re-derived here when the registration changes.
PROXY_OVEN = (2.31, 2.67, 2.76, 3.06)
# Where the visual projection puts the cooktop. Both solvers carry their own copy
# of the landing target; keep them aligned with this before trusting a learned skill.
OVEN = [2.49, 2.91, .85]
MAX_CM = 60.
# Centimetre offsets the G1 can be asked for, as (axis, sign). A carried bowl is
# set down on the surface, so no height offsets are accepted.
DIRECTIONS = {
    "left": (0, -1), "right": (0, 1), "forward": (1, 1), "forwards": (1, 1), "ahead": (1, 1),
    "back": (1, -1), "backward": (1, -1), "backwards": (1, -1),
}
# Approximate usable rectangle of each mapped surface in kitchen metres.
# A target outside it would hang off the edge or leave the support.
EXTENTS = {
    "oven": (2.265, 2.715, 2.69, 3.09), "counter": (.95, 1.25, .1, 2.0), "bowl": (.95, 1.25, .1, 2.0),
    "plate": (.95, 1.25, .1, 2.0), "sink": (.85, 1.15, 1.05, 1.35), "cup": (2.95, 3.3, -.3, .15),
}
HELD_OUT = .02  # metres of XY start jitter for held-out validation runs
UNSUPPORTED = r"push|open|close|pour|wash|wipe|turn|rotate|wait|pause|heat|cook|cut|fill|throw|drop|stack|slide|press|kick|jump|squat|hand|give|mug|cup of|kettle|pan|knife|fridge|table|floor|chair|door|bin|trash|dishwasher|microwave|blender"
_TRANSFER = r"pick|grab|lift|carry|bring|take|move|put|place|hold"

_NUMBER = r"(\d+(?:\.\d+)?)\s*(?:cm|centimetres?|centimeters?)"
_OFFSET = rf"{_NUMBER}\s*(?:to the\s*|towards?\s*|and\s*)?({'|'.join(DIRECTIONS)})"
_OFFSETS = rf"((?:{_OFFSET}\s*(?:,?\s*and\s*)?)+)"
_DEST = r"(?P<dest>[a-z]+(?:\s+[a-z]+)*)"


def surfaces(items):
    """Mapped destinations in kitchen coordinates: name -> [x, y, supportZ]."""
    mapped = {"oven": list(OVEN), "counter": [float(items["bowl"]["position"][0]), float(items["bowl"]["position"][1]), .67]}
    for name, z in (("bowl", None), ("plate", None), ("cup", None), ("sink", .67)):
        point = [float(v) for v in items[name]["position"]]
        mapped[name] = point[:2] + [float(point[2]) if z is None and len(point) > 2 else z]
    return mapped


def looks_like_transfer(text):
    """Pick/carry wording, including an object word that is only a near miss for
    “bowl”, goes to goal extraction. Plain navigation stays with the stop planner."""
    return re.search(rf"\b(?:pick|grab|lift|carry|bring)\b|\b(?:pick\s+up|take|move|put|place)\s+(?:it\b|the\s+[a-z]+)",
                     text.lower()) is not None


def _clean(text):
    cleaned = " ".join(text.lower().replace(",", ", ").split()).rstrip(".!?")
    return re.sub(r"^(please |can you |could you |i want you to |i need you to )+| please$", "", cleaned)


def _offset(text):
    offset = [0., 0.]
    for number, direction in re.findall(_OFFSET, text):
        axis, sign = DIRECTIONS[direction]
        offset[axis] += sign * float(number) / 100.
    if any(abs(v) > MAX_CM / 100. for v in offset):
        raise ValueError(f"Offsets must be at most {MAX_CM:g} cm.")
    return offset


def clarify(text):
    """Name the likely correction when the object word is a typo of “bowl”."""
    for word in re.findall(r"[a-z]+", _clean(text)):
        if len(word) >= 3 and word != OBJECT and difflib.SequenceMatcher(None, word, OBJECT).ratio() >= .6:
            fixed = re.sub(rf"\b{word}\b", OBJECT, text, count=1)
            return f"Did you mean “{OBJECT}”? Try “{fixed}”."
    return None


def rig(name=None):
    """The selected rig, or ValueError for an unknown name. Never substituted."""
    name = (os.getenv("MORPHEUS_TRANSFER_RIG", "") if name is None else name).strip().lower() or "g1"
    if name not in RIGS:
        raise ValueError(f"Unknown transfer rig “{name}”. Choose MORPHEUS_TRANSFER_RIG from " + ", ".join(sorted(RIGS)) + ".")
    return name


def parse(text, mapped=None, allowed=None):
    """Return the single goal in a natural request, or raise ValueError with a correction.

    The goal offset is folded into `target` once. The physics `offset` is XY
    start jitter only and callers never repeat the goal offset there.
    """
    mapped = mapped or surfaces(layout()["items"])
    cleaned = _clean(text)
    if allowed is not None:
        explain = lambda where: ValueError(
            f"{where} The {RIGS['proxy']['label']} can place the bowl on the oven surface only for now. "
            "Ask for the oven, optionally with an X/Y offset in cm such as “10 cm to the left”, "
            "or leave MORPHEUS_TRANSFER_RIG unset to train on the modified G1 with supported base and added gripper.")
    noun = f"(?:the\\s+|a\\s+)?{OBJECT}"
    pick = rf"(?:pick\s+up|pick|grab|take|lift)\s+{noun}"
    goal = r"(?:move|carry|bring|take|put|place)"
    place = r"(?:it|the\s+bowl)"
    link = r"(?P<link>on(?:to)?|over\s+to|at|to|in(?:to|side)?)"
    try_ = r"(Try “Pick up the bowl and move it to the oven”, “Carry the bowl to the sink” or “Pick up the bowl and move it 10 cm to the left”.)"
    if re.search(r"\b(?:float|hover|midair|air)\b|cm\s+(?:higher|lower|up|down|above|below)\b|\b(?:higher|lower|above|below|up|down)\s+\d", cleaned):
        raise ValueError("The bowl is set down on a surface. Floating or raised targets are not supported.")
    patterns = [
        rf"{pick}\s+(?:and|then)\s*{goal}\s+{place}\s*{link}\s*(?:the\s+|a\s+)?{_DEST}[\s,]*(?P<offsets>{_OFFSETS})?",
        rf"{goal}\s+{noun}\s*{link}\s*(?:the\s+|a\s+)?{_DEST}[\s,]*(?P<offsets>{_OFFSETS})?",
        rf"{pick}\s*(?:and|then)\s*{goal}\s+{place}\s*(?P<offsets>{_OFFSETS})",
        rf"{goal}\s+{noun}\s*[\s,]*(?P<offsets>{_OFFSETS})",
        rf"{pick}\s*(?P<offsets>{_OFFSETS})",
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, cleaned)
        if not match:
            continue
        groups = match.groupdict()
        offset = _offset(groups["offsets"] or "")
        destination = groups.get("dest")
        destination = "counter" if destination is None else re.sub(r"\s+top$", "", destination.strip())
        if allowed is not None and destination not in allowed:
            raise explain(f"“{destination}” is not available on this rig.")
        if destination == "counter" and offset == [0., 0.]:
            raise ValueError("Say where to move the bowl: a destination, or an offset such as “10 cm to the left”.")
        if destination not in mapped:
            raise ValueError(f"“{destination}” is not a mapped kitchen surface. Use " + ", ".join(mapped) + ".")
        if destination == "bowl" and offset == [0., 0.]:
            raise ValueError("The bowl is already at the bowl. Choose another destination or an offset.")
        if destination != "sink" and (groups.get("link") or "").startswith("in"):
            raise ValueError(f"The bowl goes on top of the {destination}, not inside it. "
                             f"Try “Pick up the bowl and move it onto the {destination}”.")
        base = mapped[destination]
        target = [base[i] + offset[i] for i in range(2)] + [base[2]]
        x0, x1, y0, y1 = ((PROXY_OVEN if destination == "oven" else EXTENTS.get(destination))
                          if allowed is not None else EXTENTS.get(destination, (-math.inf, math.inf, -math.inf, math.inf)))
        if not (x0 <= target[0] <= x1 and y0 <= target[1] <= y1):
            if allowed is not None and destination == "oven":
                raise ValueError("That target leaves the oven surface. The proxy rig places within 18 cm in X and "
                                 "15 cm in Y of the oven centre, on its .85 m top.")
            raise ValueError(f"That target hangs off the {destination}. Use a smaller offset, toward its middle.")
        return dict(target=target, destination=destination, offset=offset, source=OBJECT, text=text.strip(), mapped=list(mapped))
    correction = clarify(text)
    if correction:
        raise ValueError(correction)
    extra = re.search(rf"\b({UNSUPPORTED})\b", cleaned)
    if extra:
        raise ValueError(f"“{extra.group(1)}” is not supported. The G1 can pick up the bowl and carry it to one place.")
    if allowed is not None and re.search(r"\b(move|shift|slide|nudge)\b.*\d\s*cm", cleaned):
        raise explain("Moving the bowl a distance on its own counter is not available on this rig.")
    raise ValueError(try_)


def modules(rig_name=None):
    """The selected rig's physics and the search module, loaded only when a skill is requested."""
    name = rig(rig_name)
    try:
        physics = importlib.import_module("." + RIGS[name]["module"], __package__)
        if not callable(getattr(physics, "run", None)):
            raise ImportError(f"{RIGS[name]['module']}.run is missing")
        search = importlib.import_module(".skill_search", __package__)
    except (ImportError, SyntaxError) as exc:
        raise ValueError(f"The {RIGS[name]['module']} transfer physics or skill search is not usable yet "
                         f"({type(exc).__name__}: {str(exc)[:120]}). No skill was learned, and no other rig was substituted.") from exc
    return physics, search


def model(name):
    """What the UI should say about the rig behind a learned skill."""
    return dict(id=name, **RIGS[name])


def clean(value, depth=0):
    """Make physics output safe for a strict JSON report."""
    if depth > 12:
        return str(value)
    if isinstance(value, dict):
        return {str(k): clean(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v, depth + 1) for v in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "tolist"):
        return clean(value.tolist(), depth + 1)
    return str(value)


def discover(run, maximize, bounds, initial, goal, cached=None, *, log=lambda _: None, check=lambda: None,
             seed=0, budget=24, validations=3, progress=None):
    """Search real policy parameters for one goal, then confirm on held-out starts.

    `cached` only seeds the search. Every success below comes from a physics
    run made here. `goal["target"]` already holds the requested offset, so the
    physics `offset` is used only as XY start jitter: (0, 0) for nominal runs
    and one new value per held-out run.
    """
    # `progress` is the caller's dict, updated in place so polls stay light but live.
    progress = progress if progress is not None else {}
    evaluations = progress.setdefault("evaluations", [])
    live = progress.setdefault("history", [])  # per-candidate rows as they are measured
    best = {"score": -math.inf, "params": None}

    def numbers(result):
        return clean({k: v for k, v in (result.get("metrics") or {}).items() if isinstance(v, (int, float, str, bool))})

    def evaluate(params):
        check()
        result = run(goal["target"], params, offset=(0., 0.), check=check)
        score = float(result["score"])
        evaluations.append(dict(score=score, success=result["success"] is True, metrics=numbers(result)))
        live.append(dict(params=clean(params), score=score, success=result["success"] is True,
                         metrics=evaluations[-1]["metrics"]))
        if math.isfinite(score) and score > best["score"]:
            best.update(score=score, params=params)
        if len(evaluations) in (1, budget) or len(evaluations) % 4 == 0:
            log(f"Candidate {len(evaluations)} of {budget} · score {score:.3f} · "
                + ("placed" if result["success"] is True else "missed") + f" · best so far {best['score']:.3f}")
        return score

    # The optimiser accepts only names in `bounds`; a stored policy may be older.
    start = initial
    if cached and isinstance(cached.get("params"), dict):
        start = {k: v for k, v in cached["params"].items() if k in bounds}
        log(f"Reusing the policy learned earlier for {cached['destination']}. It will be searched again.")
    log(f"Searching up to {budget} policy candidates in MuJoCo for: {goal['text']}.")
    found, history = maximize(evaluate, bounds, seed=seed, budget=budget, initial=start, check=check)
    check()
    # The optimiser reports scores only. Attach what the physics measured for each
    # candidate, in evaluation order, so the UI can show real successes.
    history = [dict(row, success=evaluations[i]["success"] if i < len(evaluations) else None,
                    metrics=evaluations[i]["metrics"] if i < len(evaluations) else None)
               if isinstance(row, dict) else row for i, row in enumerate(clean(history))]
    progress["history"] = history
    report = dict(target=goal["target"], destination=goal["destination"], offset=goal["offset"], seed=seed, budget=budget,
                  evaluations=evaluations, history=clean(history), reused=bool(cached), frames=[],
                  params=None, metrics=None, success=False, validations=[])
    if not evaluations:
        return dict(report, passed=False, reason="No policy candidate could be evaluated.")
    # The optimiser returns the exact evaluated best. Confirm it, then the best
    # seen here, then the start; none is trusted as a success without a run.
    candidates = []
    for candidate in (found if isinstance(found, dict) else None, best["params"], start):
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        check()
        result = run(goal["target"], candidate, offset=(0., 0.), record=True, check=check)
        if result["success"] is True:
            report.update(params=clean(candidate), metrics=clean(result.get("metrics")), score=float(result["score"]),
                          frames=clean(result.get("frames") or []), success=True)
            break
        report.update(fallback=clean(candidate), failure=clean(result.get("metrics")))
    if not report["success"]:
        return dict(report, passed=False,
                    reason=f"The best of {len(evaluations)} candidates did not place the bowl at the target.")
    log(f"Best candidate placed the bowl (score {report['score']:.3f}). Checking it on held-out starts.")
    rng = random.Random(seed + 7919)
    for i in range(validations):
        check()
        jitter = (round(rng.uniform(-HELD_OUT, HELD_OUT), 4), round(rng.uniform(-HELD_OUT, HELD_OUT), 4))
        result = run(goal["target"], report["params"], offset=jitter, check=check)
        progress["validations"] = report["validations"]
        report["validations"].append(dict(offset=list(jitter), success=result["success"] is True,
                                          score=float(result["score"]), metrics=numbers(result)))
        log(f"Held-out start {i+1} of {validations} · " + ("placed" if result["success"] is True else "missed") + ".")
    missed = [v for v in report["validations"] if not v["success"]]
    report["passed"] = not missed
    if missed:
        report["reason"] = f"The policy missed {len(missed)} of {len(report['validations'])} held-out starts."
    return report


def write_json(path, record):
    """Strict JSON with non-finite numbers removed, replaced atomically."""
    record = clean(record)
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False))
    os.replace(temp, path)


class Store:
    """Learned parameters shared between requests, keyed by destination and offset."""
    def __init__(self, root):
        self.root = Path(root)

    def _digest(self, goal):
        # The absolute target is part of the key: a recalibrated surface never
        # matches a policy stored for where the surface used to be.
        return hashlib.sha256(json.dumps([goal["destination"], [round(v, 3) for v in goal["offset"]],
                                          [round(v, 3) for v in goal["target"]]]).encode()).hexdigest()[:16]

    def load(self, goal):
        folder = self.root / goal["destination"]
        if not folder.is_dir():
            return None
        for path in sorted(folder.glob("*.json")):
            try:
                saved = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if (saved.get("passed") is True and saved.get("params") and math.dist(saved["offset"], goal["offset"]) <= .0101
                    and math.dist(saved["target"], goal["target"]) <= .0101):  # stale registrations are not reused
                return dict(saved)
        return None

    def save(self, goal, report):
        if report.get("passed") is not True or not report.get("params"):
            return None
        folder = self.root / goal["destination"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (self._digest(goal) + ".json")
        temp = path.with_suffix(".tmp")
        record = clean({k: report[k] for k in ("target", "destination", "offset", "params", "metrics", "seed", "budget",
                                                "evaluations", "history", "validations", "reused")} | dict(passed=True))
        temp.write_text(json.dumps(record, allow_nan=False))
        os.replace(temp, path)
        return f"{goal['destination']}/{path.name}"  # a key under the store root, never a local path
