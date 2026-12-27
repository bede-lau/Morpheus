import numpy as np
import pytest

from pipeline.training.cart_motion import Tracker

DT = 0.06
FORECAST_HORIZON = 0.6


def _drive(tracker, xs, max_calls=200):
    """Feed positions until the tracker reports a result; return (result, steps)."""
    result = None
    for i, x in enumerate(xs[:max_calls], start=1):
        result = tracker.update(x)
        if result is not None:
            return result, i
    return None, min(len(xs), max_calls)


def _positions(velocity, n=100, start=0.0):
    """Lateral positions (m, +left) of a cart moving at constant velocity."""
    return start + velocity * DT * np.arange(n)


def test_steady_velocity_is_tracked_and_forecast():
    tracker = Tracker()
    result, steps = _drive(tracker, _positions(velocity=0.5))

    assert result is not None, "tracker never became reliable"
    assert steps < 100, "tracker took too long to become reliable"
    filtered_x, velocity, forecast_x, uncertainty = result

    t = (steps - 1) * DT
    assert abs(filtered_x - 0.5 * t) < 0.05
    assert abs(velocity - 0.5) < 0.1
    assert abs(forecast_x - (filtered_x + velocity * FORECAST_HORIZON)) < 0.05
    assert 0 <= uncertainty < 0.1


def test_reversal_is_followed():
    tracker = Tracker()
    result, steps = _drive(tracker, _positions(velocity=0.4))
    assert result is not None, "tracker never became reliable"
    assert result[1] > 0.2  # still moving +left before the turn

    # Reverse from wherever the cart got to and hold the new heading.
    turn_x = 0.4 * DT * (steps - 1)
    result = None
    for i in range(100):
        result = tracker.update(turn_x - 0.4 * DT * (i + 1))
    assert result is not None

    filtered_x, velocity, forecast_x, _ = result
    assert velocity < -0.2
    assert forecast_x < filtered_x


def test_none_input_resets_tracker():
    tracker = Tracker()
    result, steps = _drive(tracker, _positions(velocity=0.5))
    assert result is not None, "tracker never became reliable"

    assert tracker.update(None) is None
    assert tracker.update(0.0) is None  # single sample is not reliable again

    # Stale motion must not leak into the new track.
    result = None
    for _ in range(100):
        result = tracker.update(0.0)
    assert result is not None
    filtered_x, velocity, forecast_x, _ = result
    assert abs(filtered_x) < 0.01
    assert abs(velocity) < 0.05
    assert abs(forecast_x - filtered_x) < 0.03


def test_noisy_stationary_input_stays_close():
    rng = np.random.default_rng(0)
    tracker = Tracker()
    noise = rng.normal(0.0, 0.01, size=200)

    result, _ = _drive(tracker, noise)
    assert result is not None, "tracker never became reliable on noisy input"
    filtered_x, velocity, forecast_x, uncertainty = result

    # Keep sampling after the first reliable report.
    for x in noise[100:]:
        last = tracker.update(x)
        if last is not None:
            result = last
    filtered_x, velocity, forecast_x, uncertainty = result

    assert np.isfinite([filtered_x, velocity, forecast_x, uncertainty]).all()
    assert abs(filtered_x) < 0.03
    assert abs(velocity) < 0.05
    assert abs(forecast_x - filtered_x) < 0.03
    assert uncertainty >= 0.0
