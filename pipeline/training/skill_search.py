"""Adaptive cross-entropy search over bounded skill parameters."""

import math
import operator
import random
from collections.abc import Mapping
from numbers import Number


def _finite(value, label):
    if isinstance(value, Number):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if math.isfinite(number):
                return number
    raise ValueError(f"{label} must be a finite real number")


def _encode(value, lo, hi):
    if lo == hi:
        return .5
    if math.isfinite(hi - lo):
        return (value - lo) / (hi - lo)
    return (value * .5 - lo * .5) / (hi * .5 - lo * .5)


def _decode(unit, lo, hi):
    if lo < 0 < hi:
        return (1 - unit) * lo + unit * hi
    return min(hi, lo + unit * (hi - lo))


def maximize(evaluate, bounds, *, seed=0, budget=24, initial=None, check=None):
    """Return the best evaluated parameters and the history in evaluation order.

    An initial mapping may omit parameters; missing values start at their
    midpoints. Before each evaluation, a check returning exactly False stops
    with the best result so far. Exceptions from callbacks propagate. If no
    trial completed, the best result is None. The earliest best score wins ties.
    """
    try:
        budget = operator.index(budget)
    except TypeError:
        raise ValueError("budget must be a nonnegative integer") from None
    if budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(bounds, Mapping) or any(not isinstance(name, str) for name in bounds):
        raise ValueError("bounds must map string parameter names to (lo, hi) pairs")
    if initial is None:
        initial = {}
    if not isinstance(initial, Mapping) or initial.keys() - bounds.keys():
        raise ValueError("initial must map only parameter names present in bounds")

    ranges = []
    start = {}
    first = []
    for name in sorted(bounds):
        try:
            lo, hi = bounds[name]
        except (TypeError, ValueError):
            raise ValueError(f"bounds for {name!r} must be a (lo, hi) pair") from None
        lo = _finite(lo, f"lower bound for {name!r}")
        hi = _finite(hi, f"upper bound for {name!r}")
        if lo > hi:
            raise ValueError(f"lower bound for {name!r} exceeds upper bound")
        ranges.append((name, lo, hi))
        if name in initial:
            value = _finite(initial[name], f"initial value for {name!r}")
            start[name] = min(hi, max(lo, value))
            first.append(_encode(start[name], lo, hi))
        else:
            start[name] = _decode(.5, lo, hi)
            first.append(.5)

    rng = random.Random(seed)
    dimension = len(ranges)
    batch_size = min(12, max(4, 2 * dimension + 2))
    mean = [.5] * dimension
    spread = [.3] * dimension
    history = []
    best = best_params = None

    for offset in range(0, budget, batch_size):
        batch = []
        for index in range(min(batch_size, budget - offset)):
            if check is not None and check() is False:
                return best_params, history
            if offset == index == 0:
                vector, params = first, start
            else:
                if offset == 0 or index == 1:
                    vector = [rng.random() for _ in ranges]
                elif index == 0:
                    vector = mean
                else:
                    vector = [min(1., max(0., rng.gauss(mu, sigma))) for mu, sigma in zip(mean, spread)]
                params = {name: _decode(unit, lo, hi) for unit, (name, lo, hi) in zip(vector, ranges)}
            score = _finite(evaluate(params.copy()), "evaluation score")
            history.append({"params": params, "score": score})
            sample = (vector, score)
            batch.append(sample)
            if best is None or score > best[1]:
                best, best_params = sample, params.copy()

        if len(history) == budget:
            break
        elite_count = max(2, math.ceil(len(batch) / 3))
        elite = sorted(batch, key=lambda row: row[1], reverse=True)[:elite_count]
        if best not in elite:
            elite[-1] = best
        columns = list(zip(*(vector for vector, _ in elite)))
        centers = [math.fsum(values) / len(elite) for values in columns]
        scales = [math.sqrt(math.fsum((x - center) ** 2 for x in values) / len(elite))
                  for values, center in zip(columns, centers)]
        mean = [.35 * old + .65 * new for old, new in zip(mean, centers)]
        spread = [max(.035, .35 * old + .65 * new) for old, new in zip(spread, scales)]

    return best_params, history
