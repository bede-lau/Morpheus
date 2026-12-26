"""Track ego-compensated lateral cart motion using only the standard library."""

from math import isfinite, sqrt


class Tracker:
    """Estimate cart position and velocity from one sample per tick.

    Call update(x) every dt seconds (default 0.06), including on missing
    frames. x is lateral position in metres, positive left, or None.
    Non-finite readings are treated as missing.

    The result is None until reliable, or a tuple of filtered position (m),
    lateral velocity (m/s), predicted position 0.6 seconds after this tick
    (m), and the forecast's model-based one-sigma uncertainty (m), including
    process noise. The forecast assumes constant velocity on average;
    uncertainty is not a bound, especially if the cart changes direction.

    Five accepted samples establish a track. Missing data resets the
    filter immediately. One rejected outlier can use the prediction.
    Three consistent rejected measurements can start a new trajectory.
    """

    _HORIZON = 0.6
    _R = 0.01**2
    _Q = 0.04  # Continuous white-acceleration spectral density, m²/s³.
    _MIN_HITS = 5
    _LOSS = 0.30
    _MAX_SIGMA = 0.30

    def __init__(self, dt=0.06):
        self._dt = float(dt)
        if not isfinite(self._dt) or self._dt <= 0:
            raise ValueError("dt must be finite and positive")
        self._reset()

    def _reset(self):
        self._state = None
        self._hits = self._misses = 0
        self._candidate = []

    def _predict(self):
        x, v, pxx, pxv, pvv = self._state
        dt, q = self._dt, self._Q
        self._state = (
            x + dt * v,
            v,
            pxx + dt * (2 * pxv + dt * (pvv + q * dt / 3)),
            pxv + dt * (pvv + q * dt / 2),
            pvv + q * dt,
        )

    def _acquire(self, z):
        self._candidate.append(z)
        if len(self._candidate) < 3:
            return
        first, middle, last = self._candidate
        dt, r, q = self._dt, self._R, self._Q
        # Three nearly collinear readings reject isolated spikes before lock.
        second_diff_sigma = sqrt(6 * r + (2 / 3) * q * dt**3)
        if abs((last - middle) - (middle - first)) > 3.5 * second_diff_sigma:
            del self._candidate[0]
            return
        self._state = (
            last,
            ((last - first) / 2) / dt,
            r,
            r / (2 * dt),
            r / (2 * dt**2) + q * (2 * dt) / 3,
        )
        self._hits, self._misses = 3, 0
        self._candidate.clear()

    def _estimate(self):
        if self._hits < self._MIN_HITS:
            return None
        x, v, pxx, pxv, pvv = self._state
        h = self._HORIZON
        sigma = sqrt(pxx + h * (2 * pxv + h * (pvv + self._Q * h / 3)))
        if sigma > self._MAX_SIGMA:
            return None
        return x, v, x + h * v, sigma

    def update(self, x):
        """Consume one lateral measurement and return the estimate for this tick."""
        z = None if x is None else float(x)
        if z is None or not isfinite(z):
            self._reset()
            return None

        if self._state is None:
            self._acquire(z)
            return None

        self._predict()
        x, v, pxx, pxv, pvv = self._state
        innovation = z - x
        s = pxx + self._R
        if abs(innovation) <= 4.5 * sqrt(s):
            kx, kv = pxx / s, pxv / s
            self._state = (
                x + kx * innovation,
                v + kv * innovation,
                kx * self._R,
                kv * self._R,
                pvv - kv * pxv,
            )
            self._misses = 0
            self._hits = min(self._hits + 1, self._MIN_HITS)
            self._candidate.clear()
            return self._estimate()

        self._misses += 1
        if self._hits < self._MIN_HITS:
            self._hits = 0
        self._acquire(z)
        if self._misses == 0:
            return None

        if self._misses * self._dt >= self._LOSS:
            self._reset()
        elif self._misses == 1:
            return self._estimate()
