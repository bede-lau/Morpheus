"""Single-flight, opt-in naming for an unknown camera track.

The camera owns the track state. The worker sees only a private crop, a frozen
vocabulary snapshot and an image vector. A discarded reply cannot write memory.
"""

import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from time import monotonic

import cv2
import numpy as np

from .track_views import (
    provisional_category,
    score_crop_quality,
    unique_tracks,
    weak_evidence,
)
from .vocabulary_learning import VocabularyDiscovery, _noun


def thumbnail(crop):
    size = tuple(max(32, int(224 * n / max(crop.shape))) for n in crop.shape[1::-1])
    rgb = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Cannot encode RGB thumbnail")
    return data.tobytes()


def verify(word, feature, text, competitors, nominations=()):
    """Require a strong independent SigLIP match even for plausible captions."""
    score = float(text @ feature)
    margin = score - float((competitors @ feature).max())
    if not (score >= 0.15 and margin >= 0.03):
        return None
    # A single strong view may enter the unverified library. To show the
    # word now, require a matching caption and visual vote on another rig.
    support = 0.0
    unit = feature / np.linalg.norm(feature)
    for _, label, vector in nominations:
        if label != word:
            continue
        similarity = float(unit @ vector)
        if similarity < 0.85:
            continue
        previous = float(text @ vector)
        if previous >= 0.15 and previous - float((competitors @ vector).max()) >= 0.02:
            support = max(support, similarity)
    return {"word": word, "score": score, "margin": margin, "other_source": support}


class CaptionPreflight:
    """Freeze independent votes before playback. Never predict a noun by lookup.

    A caption can be displayed only if an independently observed noun passes
    verify(). Perform the word-only work once before the camera starts, then
    let the captioner and original verifier decide on qualifying views.
    """

    def __init__(self, bank, nominations):
        self.bank = bank
        self.labels = bank.labels
        self.text = {}
        self.competitors = bank.text
        size = self.competitors.shape[1]
        groups = {}
        for origin, word, vector in nominations:
            row = np.asarray(vector)
            if (
                row.shape != (size,)
                or row.dtype.kind != "f"
                or not np.isfinite(row).all()
                or abs(np.linalg.norm(row) - 1) > 0.001
            ):
                raise ValueError("Expected a finite unit nomination vector")
            if word in self.labels or _noun(word) != word or word is None:
                continue
            groups.setdefault(word, []).append((origin, word, row.copy()))
        if groups and not bank._camera_prompts(len(self.labels)):
            self.competitors = bank._embed(self.labels, camera=True)
        self.support = {}
        for word, rows in groups.items():
            # Use the same single-phrase encoder call as the live verifier.
            text = bank.camera_phrase(word)
            for row in rows:
                previous = float(text @ row[2])
                if (
                    previous >= 0.15
                    and previous - float((self.competitors @ row[2]).max()) >= 0.02
                ):
                    self.text[word] = text
                    self.support.setdefault(word, []).append(row)
        if bank.labels is not self.labels:
            raise ValueError("Vocabulary changed during caption preparation")

    def _valid(self, feature):
        return (
            self.bank.labels is self.labels
            and feature.shape == (self.competitors.shape[1],)
            and feature.dtype.kind == "f"
            and np.isfinite(feature).all()
            and 1e-6 <= np.linalg.norm(feature) <= 1.001
        )

    def check(self, word, feature):
        feature = np.asarray(feature)
        if word not in self.support or not self._valid(feature):
            return None
        reply = verify(
            word, feature, self.text[word], self.competitors, self.support[word]
        )
        return reply if reply and reply["other_source"] else None

    def eligible(self, feature, bank):
        if not self.support or bank is not self.bank or bank.labels is not self.labels:
            return False
        feature = np.asarray(feature)
        if not self._valid(feature):
            return False
        # The most expensive projection is shared across candidate nouns.
        rival = float((self.competitors @ feature).max())
        unit = feature / np.linalg.norm(feature)
        for word, rows in self.support.items():
            score = float(self.text[word] @ feature)
            if (
                score >= 0.15
                and score - rival >= 0.03
                and any(float(unit @ row[2]) >= 0.85 for row in rows)
            ):
                return True
        return False


class AsyncNamer:
    """Share across successive cameras inside a with block. Never queue images."""

    admission_attempts = 1

    def __init__(
        self,
        captioner,
        *,
        max_age=2.0,
        early_stable=False,
        preflight=False,
        context_pad=0.08,
        min_sharpness=None,
        min_contrast=None,
        max_submissions=None,
        max_crop_pixels=2048 * 2048,
    ):
        if not callable(captioner) or not 0 < max_age <= 10:
            raise ValueError("Expected a captioner and a positive bounded lifetime")
        if not isfinite(context_pad) or not 0 <= context_pad <= 1:
            raise ValueError("Expected context_pad in [0, 1]")
        if any(
            value is not None and (not isfinite(value) or value < 0)
            for value in (min_sharpness, min_contrast)
        ):
            raise ValueError("Expected nonnegative quality thresholds")
        if max_submissions is not None and (
            type(max_submissions) is not int or max_submissions < 1
        ):
            raise ValueError("Expected a positive max_submissions")
        if type(max_crop_pixels) is not int or max_crop_pixels < 1:
            raise ValueError("Expected a positive max_crop_pixels")
        self.early_stable = early_stable
        self.preflight = preflight
        self.captioner = captioner
        self.max_age = max_age
        self.context_pad = context_pad
        self.min_sharpness = min_sharpness
        self.min_contrast = min_contrast
        self.max_submissions = max_submissions
        self.max_crop_pixels = max_crop_pixels
        self.stats = Counter()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-name")
        self._pool.submit(lambda: None).result()
        self._available = threading.BoundedSemaphore(1)
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def drain_for_report(self):
        """Offline boundary only. Never feed a late result back into a camera."""
        if self.closed:
            raise RuntimeError("Cannot drain a closed caption worker")
        # This barrier carries no image. The replay producer must already be stopped.
        self._pool.submit(lambda: None).result()
        return self.stats.copy()

    def close(self):
        if not self.closed:
            self.closed = True
            self._pool.shutdown(wait=True, cancel_futures=True)
            close = getattr(self.captioner, "close", None)
            if close:
                close()

    def can_admit(self):
        if self.closed or not self._available.acquire(blocking=False):
            return False
        self._available.release()
        return True

    def _score(self, crop, feature, bank, snapshot, nominations, inspection=None):
        started = monotonic()
        try:
            if inspection is not None:
                crop = inspection.image()
                self.stats["inspections"] += 1
                self.stats["multiframe"] += int(len(inspection.views) > 1)
                if crop.shape[0] * crop.shape[1] > self.max_crop_pixels:
                    self.stats["budget_exhausted"] += 1
                    return None
            png = thumbnail(crop)
            prepared = monotonic()
            word = _noun(self.captioner(png))
            self.stats["caption_us"] += round((monotonic() - prepared) * 1e6)
            self.stats["captioned"] += 1
            labels, competitors = snapshot[:2]
            if word is None or word in labels:
                self.stats["no_phrase" if word is None else "existing_phrase"] += 1
                return None
            if isinstance(nominations, CaptionPreflight):
                reply = nominations.check(word, feature)
            else:
                if not bank._camera_prompts(len(labels)):
                    competitors = bank._embed(labels, camera=True)
                text = bank._embed([word], camera=True)[0]
                reply = verify(word, feature, text, competitors, nominations)
            self.stats["visual_pass" if reply else "visual_veto"] += 1
            return reply
        except Exception:  # noqa: BLE001 - isolate arbitrary caption providers
            # Network failures, bad captions and encoder errors cannot interrupt tracking.
            self.stats["errors"] += 1
            return None
        finally:
            self.stats["service_us"] += round((monotonic() - started) * 1e6)
            self.stats["completed"] += 1
            self._available.release()

    def submit(self, rgb, box, feature, bank, nominations=(), *, inspection=None):
        if self.preflight and (
            not isinstance(nominations, CaptionPreflight)
            or not nominations.eligible(feature, bank)
        ):
            return None
        if self.closed:
            return None
        if (
            self.max_submissions is not None
            and self.stats["submitted"] >= self.max_submissions
        ):
            self.stats["budget_exhausted"] += 1
            return None
        if not self._available.acquire(blocking=False):
            return None
        queued = False
        try:
            if (
                self.max_submissions is not None
                and self.stats["submitted"] >= self.max_submissions
            ):
                self.stats["budget_exhausted"] += 1
                return None
            x, y, u, v = map(int, box)
            h, w = rgb.shape[:2]
            if min(w, u) <= max(0, x) or min(h, v) <= max(0, y):
                self.stats["quality_rejected"] += 1
                return None
            # A wider native crop preserves context that an inspection may omit.
            if self.context_pad != 0.08:
                inspection = None
            pad = max(2, int(self.context_pad * max(u - x, v - y)))
            crop = rgb[max(0, y - pad) : v + pad, max(0, x - pad) : u + pad]
            pixels = (
                crop.shape[0] * crop.shape[1]
                if inspection is None
                else sum(view.shape[0] * view.shape[1] for view in inspection.views)
            )
            if (
                pixels > self.max_crop_pixels
                or (min(w, u) - max(0, x)) * (min(h, v) - max(0, y))
                > self.max_crop_pixels
            ):
                self.stats["budget_exhausted"] += 1
                return None
            if self.min_sharpness is not None or self.min_contrast is not None:
                quality = score_crop_quality(rgb, (x, y, u, v))
                if quality["sharpness"] < (self.min_sharpness or 0) or quality[
                    "contrast"
                ] < (self.min_contrast or 0):
                    self.stats["quality_rejected"] += 1
                    return None
            self.stats["submitted"] += 1
            try:
                future = self._pool.submit(
                    self._score,
                    crop.copy() if inspection is None else None,
                    feature.copy(),
                    bank,
                    bank._state,
                    nominations,
                    inspection,
                )
            except Exception:
                self.stats["submitted"] -= 1
                raise
            queued = True
            return future
        finally:
            if not queued:
                self._available.release()


@dataclass
class _Request:
    state: object
    labels: tuple
    stamp: float
    started: float
    future: object
    reply: dict | None = None


class LiveNames:
    def __init__(self, worker, discovery, bank, *, max_requests=64):
        if (
            not isinstance(discovery, VocabularyDiscovery)
            or not bank.labels
            or not bank._calibrate
            or (
                bank.min_score,
                bank.min_margin,
                bank.neutral_floor,
                bank.neutral_gap,
                bank.raw_lead,
            )
            != (0.115, 0.02, 0.125, 0.02, 0.02)
        ):
            raise ValueError(
                "Async naming needs VocabularyDiscovery and calibrated open phrases"
            )
        if discovery.batch is not None:
            raise ValueError("Choose live naming or batch captioning")
        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("Expected a positive max_requests")
        self.worker = worker
        self.discovery = discovery
        self.preflight = (
            CaptionPreflight(bank, discovery.nominations)
            if getattr(worker, "preflight", False)
            else None
        )
        self.requests = {}
        self.max_requests = max_requests
        self.ready_at = {}
        self.handled = {}
        self.cursor = None

    def _discard(self, request, reason):
        if request.future is None:
            return
        stats = self.worker.stats
        stats["discarded"] += 1
        stats["discard_" + reason] += 1
        stats["discard_ready" if request.future.done() else "discard_pending"] += 1
        stats["discard_age_us"] += round((monotonic() - request.started) * 1e6)

    def clear(self):
        for request in self.requests.values():
            self._discard(request, "reset")
        self.requests.clear()
        self.ready_at.clear()
        self.handled.clear()
        self.cursor = None

    def update(self, rgb, stamp, tracks, temporal, bank, active_view=None):
        visible = unique_tracks(tracks)
        self.ready_at = {key: self.ready_at.get(key, stamp + 0.20) for key in visible}
        early = active_view is not None and getattr(self.worker, "early_stable", False)
        eligible = {}
        interrupted = set()
        for key, track in visible.items():
            looks = temporal.confirmable.get(key)
            if (
                not looks
                or track.get("recognition") != "unknown"
                or weak_evidence(track)
                or not looks[0].recorded
            ):
                continue
            inspection = active_view.request(key) if early else None
            if early and (
                inspection is None
                or inspection.stamp != stamp
                or len(inspection.views) < 2
            ):
                interrupted.add(key)
                continue
            eligible[key] = looks, inspection

        # Remember terminal outcomes for this evidence without holding a job slot.
        # Keep no such record once the track, state or vocabulary changes.
        self.handled = {
            key: (state, labels, requested_at)
            for key, (state, labels, requested_at) in self.handled.items()
            if key in eligible
            and state is eligible[key][0][0]
            and labels is bank.labels
            and stamp >= requested_at
        }
        active = {}
        rewound = set()
        stats = self.worker.stats
        for key, req in self.requests.items():
            if key not in eligible:
                if key in interrupted:
                    reason = "interrupted"
                else:
                    reason = "ineligible" if key in visible else "left"
                self._discard(req, reason)
                continue
            looks, _ = eligible[key]
            state = looks[0]
            if req.state is not state or req.labels is not bank.labels:
                self._discard(req, "state" if req.state is not state else "vocabulary")
                continue
            if stamp < req.stamp:
                rewound.add(key)
                if req.future is not None:
                    stats["expired"] += 1
                if req.reply is not None:
                    stats["retired"] += 1
                continue
            elapsed = monotonic() - req.started
            stale = max(elapsed, stamp - req.stamp) > self.worker.max_age
            stable = None
            if req.future is not None:
                if stale:
                    req.future = None
                    stats["expired"] += 1
                elif req.future.done():
                    stats["collected"] += 1
                    stats["collected_age_us"] += round(elapsed * 1e6)
                    reply = req.future.result()
                    req.future = None
                    stable = bool(reply) and temporal._stable(*looks)
                    if stable:
                        if reply["other_source"]:
                            req.reply = dict(reply, delay_ms=elapsed * 1000)
                            stats["suggested"] += 1
                        else:
                            stats["unconfirmed"] += 1
                    else:
                        stats["abstained"] += 1
                elif not temporal._stable(*looks):
                    # A cached feature can survive a brief appearance change.
                    # Never let a pending caption bridge that interruption.
                    self._discard(req, "unstable")
                    continue
            if req.reply:
                if stale:
                    req.reply = None
                    stats["retired"] += 1
                elif stable or temporal._stable(*looks):
                    track = visible[key]
                    track["suggested_name"] = req.reply["word"]
                    track["async_evidence"] = req.reply.copy()
                    track.update(provisional_category())
                else:
                    req.reply = None
            if req.future is not None or req.reply is not None:
                active[key] = req
            else:
                self.handled[key] = state, req.labels, req.stamp

        self.requests = active
        if len(active) >= self.max_requests:
            return
        can_admit = getattr(self.worker, "can_admit", None)
        if can_admit is not None and not can_admit():
            return
        candidates = sorted(
            eligible.keys() - active.keys() - self.handled.keys() - rewound,
            key=lambda key: (self.cursor is not None and key <= self.cursor, key),
        )
        attempt_limit = min(
            self.max_requests,
            getattr(self.worker, "admission_attempts", self.max_requests),
        )
        attempts = 0
        for key in candidates:
            waiting = stamp < self.ready_at[key]
            if waiting and not early:
                continue
            looks, inspection = eligible[key]
            track = visible[key]
            x, y, u, v = track["box"]
            if min(u - x, v - y) < 8 or not temporal._stable(*looks):
                continue
            options = {}
            if active_view is not None:
                if not early:
                    inspection = active_view.request(key)
                if inspection is None or len(inspection.views) < 2:
                    continue
                options["inspection"] = inspection
            state = looks[0]
            self.cursor = key
            attempts += 1
            if self.preflight is not None and not self.preflight.eligible(
                state.feature, bank
            ):
                self.handled[key] = state, bank.labels, stamp
                stats["preflight_skipped"] += 1
            else:
                started = monotonic()
                job = self.worker.submit(
                    rgb,
                    track["box"],
                    state.feature,
                    bank,
                    self.preflight or self.discovery.nominations,
                    **options,
                )
                if job is not None:
                    active[key] = _Request(state, bank.labels, stamp, started, job)
                    if waiting:
                        stats["early"] += 1
            if len(active) == self.max_requests or attempts == attempt_limit:
                break
