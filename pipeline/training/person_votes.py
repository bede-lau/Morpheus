"""Short-lived per-track evidence for a person classifier."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Number


_STRONG = 0.85
_LOW = 0.3
_CONFIRM = 2
_REVOKE = 2
_FORGET = 8


def _score(value):
    if isinstance(value, bool) or not isinstance(value, Number):
        return None
    try:
        if 0 <= value <= 1:
            return float(value)
    except (TypeError, ValueError, ArithmeticError):
        pass
    return None


@dataclass
class _Vote:
    person: bool = False
    positives: int = 0
    lows: int = 0
    missing: int = 0

    def observe(self, score):
        if score is None or score < _STRONG:
            self.positives = 0
        if score is None:
            self.missing = min(self.missing + 1, _FORGET)
            if self.missing == _FORGET:
                self.person = False
                self.positives = self.lows = 0
            return

        self.missing = 0
        if score >= _STRONG:
            self.lows = 0
            self.positives = min(self.positives + 1, _CONFIRM)
            if self.positives == _CONFIRM:
                self.person = True
        elif score <= _LOW:
            self.positives = 0
            self.lows = min(self.lows + 1, _REVOKE)
            if self.lows == _REVOKE:
                self.person = False


class Votes:
    """Accumulate scores one frame at a time, independently for each track ID.

    update accepts a mapping from all retained IDs to scores in [0, 1] or
    None. It returns a new dict with exactly those IDs and bool values.
    An ID omitted from the mapping loses its state immediately.

    Two consecutive strong scores (>= 0.85) confirm a
    person. Two low scores (<= 0.3) with no strong score in between revoke
    confirmation. A single low clears any pending strong vote, but does not
    revoke a confirmed person. A partial crop with ambiguous evidence
    cannot accumulate separated spikes into a new person label.

    None and invalid scores are missing evidence. They preserve an
    existing confirmation until the eighth consecutive missing frame,
    which clears all evidence. Any valid score breaks the missing streak.
    """

    def __init__(self):
        self._votes = {}

    def update(self, scores):
        """Consume a frame and return the current per-ID person flags."""
        if not isinstance(scores, Mapping):
            raise TypeError("scores must be a mapping from retained IDs to scores")
        retained = {}
        result = {}
        for track_id, score in scores.items():
            vote = self._votes.get(track_id)
            if vote is None:
                vote = _Vote()
            vote.observe(_score(score))
            retained[track_id] = vote
            result[track_id] = vote.person
        self._votes = retained
        return result
