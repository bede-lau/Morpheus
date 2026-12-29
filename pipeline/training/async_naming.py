"""Single-flight, opt-in naming for an unknown camera track.

The camera owns the track state. The worker sees only a private crop, a frozen
vocabulary snapshot and an image vector. A discarded reply cannot write memory.
"""

import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np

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

    def __init__(self, captioner, *, max_age=2.0, early_stable=False, preflight=False):
        if not callable(captioner) or not 0 < max_age <= 10:
            raise ValueError("Expected a captioner and a positive bounded lifetime")
        self.early_stable = early_stable
        self.preflight = preflight
        self.captioner = captioner
        self.max_age = max_age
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

    def _score(self, crop, feature, bank, snapshot, nominations, inspection=None):
        started = monotonic()
        try:
            if inspection is not None:
                crop = inspection.image()
                self.stats["inspections"] += 1
                self.stats["multiframe"] += int(len(inspection.views) > 1)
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
        if self.closed or not self._available.acquire(blocking=False):
            return None
        try:
            x, y, u, v = map(int, box)
            pad = max(2, int(0.08 * max(u - x, v - y)))
            crop = rgb[max(0, y - pad) : v + pad, max(0, x - pad) : u + pad].copy()
            future = self._pool.submit(
                self._score,
                crop,
                feature.copy(),
                bank,
                bank._state,
                nominations,
                inspection,
            )
        except Exception:
            self._available.release()
            raise
        self.stats["submitted"] += 1
        return future


@dataclass
class _Request:
    state: object
    labels: tuple
    stamp: float
    started: float
    future: object
    reply: dict | None = None


class LiveNames:
    def __init__(self, worker, discovery, bank):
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
        self.worker = worker
        self.discovery = discovery
        self.preflight = (
            CaptionPreflight(bank, discovery.nominations)
            if getattr(worker, "preflight", False)
            else None
        )
        self.requests = {}
        self.visible = set()
        self.ready_at = 0.0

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
        self.visible.clear()

    def update(self, rgb, stamp, tracks, temporal, bank, active_view=None):
        active = {}
        # Default to leaving the GPU to the camera during arrival bursts.
        # A local worker may instead use consecutive evidence on its own track.
        early = active_view is not None and getattr(self.worker, "early_stable", False)
        rejected = {}
        visible = {t["id"] for t in tracks}
        if visible != self.visible:
            self.ready_at = stamp + 0.20
            self.visible = visible
        for track in tracks:
            key = track["id"]
            looks = temporal.confirmable.get(key)
            inspection = active_view.request(key) if early else None
            if early and (
                inspection is None
                or inspection.stamp != stamp
                or len(inspection.views) < 2
            ):
                rejected[key] = "interrupted"
                continue
            if (
                not looks
                or track.get("recognition") != "unknown"
                or track.get("vocabulary_conflict")
                or track.get("partial")
                or track.get("identity_disputed")
            ):
                continue
            state, previous, current = looks
            if not state.recorded:
                continue
            req = self.requests.get(key)
            if req is not None and (
                req.state is not state or req.labels is not bank.labels
            ):
                rejected[key] = "state" if req.state is not state else "vocabulary"
                req = None
            if req is None:
                if not early and stamp < self.ready_at:
                    continue
                x, y, u, v = track["box"]
                if min(u - x, v - y) < 8 or not temporal._stable(
                    state, previous, current
                ):
                    continue
                started = monotonic()
                options = {}
                if active_view is not None:
                    if not early:
                        inspection = active_view.request(key)
                    if inspection is None or len(inspection.views) < 2:
                        continue
                    options["inspection"] = inspection
                if self.preflight is not None and not self.preflight.eligible(
                    state.feature, bank
                ):
                    # Cache a rejection only for this exact feature and
                    # vocabulary lifetime. Never cache a busy worker.
                    active[key] = _Request(state, bank.labels, stamp, started, None)
                    self.worker.stats["preflight_skipped"] += 1
                    continue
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
                    if stamp < self.ready_at:
                        self.worker.stats["early"] += 1
                continue
            active[key] = req
            if req.future is not None:
                elapsed = monotonic() - req.started
                if max(elapsed, stamp - req.stamp) > self.worker.max_age:
                    req.future = None
                    self.worker.stats["expired"] += 1
                elif req.future.done():
                    self.worker.stats["collected"] += 1
                    self.worker.stats["collected_age_us"] += round(elapsed * 1e6)
                    reply = req.future.result()
                    req.future = None
                    if reply and temporal._stable(state, previous, current):
                        # Online guesses cannot train the next session. Even a
                        # rejected candidate can change a future ranking.
                        if reply["other_source"]:
                            req.reply = dict(reply, delay_ms=elapsed * 1000)
                            self.worker.stats["suggested"] += 1
                        else:
                            self.worker.stats["unconfirmed"] += 1
                    else:
                        self.worker.stats["abstained"] += 1
            if req.reply:
                # A collected suggestion also has a bounded lifetime. Never
                # count its retirement as a second outcome of the same job.
                if (
                    max(monotonic() - req.started, stamp - req.stamp)
                    > self.worker.max_age
                ):
                    req.reply = None
                    self.worker.stats["retired"] += 1
                elif temporal._stable(state, previous, current):
                    track["suggested_name"] = req.reply["word"]
                    track["async_evidence"] = req.reply.copy()
                else:
                    req.reply = None
        for key, old in self.requests.items():
            if active.get(key) is not old:
                reason = rejected.get(key, "ineligible" if key in visible else "left")
                self._discard(old, reason)
        self.requests = active
