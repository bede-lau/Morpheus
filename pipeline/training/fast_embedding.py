"""Batch SigLIP 2 re-identification with a private MPS vision tower and bounded cache."""

import threading
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256

import cv2
import numpy as np

from . import semantic_model
from .instance_memory import appearance, distance
from .track_views import unique_tracks, weak_evidence

WARMUP_BATCH = 3
SURVEY_BATCH = 24
DEFAULT_CACHE = 48


def _recognition_crop(rgb, box):
    """Preserve aspect and nearby edges when a small motion box clips a tool."""
    x, y, u, v = map(int, box)
    height, width = rgb.shape[:2]
    if max(u - x, v - y) <= 32 and min(height, width) >= 48:
        # Use a square context for a square encoder. Leave the association
        # box and its appearance history untouched.
        x = max(0, min(width - 48, (x + u - 48) // 2))
        y = max(0, min(height - 48, (y + v - 48) // 2))
        return rgb[y : y + 48, x : x + 48]
    return rgb[y:v, x:u]


def _naming_crops(rgb, boxes):
    """The crops that name each box: spare batch slots for small, rotated views."""
    crops = [_recognition_crop(rgb, box) for box in boxes]
    owners = list(range(len(crops)))
    h, w = rgb.shape[:2]
    for i, box in enumerate(boxes):
        x, y, u, v = map(int, box)
        extent = max(u - x, v - y)
        # Once the object fills half the context window, preserve the
        # unrotated silhouette rather than magnifying its fragments.
        if extent > 24 or min(h, w) < 48 or len(crops) >= WARMUP_BATCH:
            continue
        # An overhead camera can see an upright tool sideways. Keep the
        # original context as one vote and centre narrower crops on the box.
        side = max(24, int(1.35 * extent))
        left = max(0, min(w - side, (x + u - side) // 2))
        top = max(0, min(h - side, (y + v - side) // 2))
        patch = rgb[top : top + side, left : left + side]
        for turn in (-1, 1):
            if len(crops) == WARMUP_BATCH:
                break
            crops.append(np.rot90(patch, turn))
            owners.append(i)
    return crops, owners


def _score_crops(encoder, text, crops, owners):
    """Embed the crops and score them. Never vote on identity."""
    features = encoder(crops)
    # Open queries can change between frames. Retain the mean image feature
    # so that re-ranking visible tracks never has to re-run the vision tower.
    scores = features if text is None else features @ text.T
    if len(set(owners)) == len(owners):
        return scores
    owners = np.asarray(owners)
    return np.stack([scores[owners == i].mean(axis=0) for i in range(owners.max() + 1)])


def _naming_scores(encoder, text, rgb, boxes):
    """Name each box in one batch, on the calling thread."""
    crops, owners = _naming_crops(rgb, boxes)
    return _score_crops(encoder, text, crops, owners)


def _prepare_names(encoder, crops, owners, memory, scorer):
    """Read the immutable gallery in the same job as the tentative crops."""
    features = _score_crops(encoder, None, crops, owners)
    matches = None if memory is None else [memory.match(row) for row in features]
    votes = None if scorer is None else [scorer.assess(row) for row in features]
    return features, matches, scorer, votes


class CropRanking:
    """Rank a vocabulary once per stable appearance. No identity votes."""

    def __init__(self, encoder, labels, *, visual_memory=None, discovery=None):
        from .open_vocabulary import OpenVocabulary

        self.encoder = encoder
        self.visible = {}
        self.anchors = {}
        self.prefetched = set()
        self._tentative = None  # one future and its ordered identity-to-appearance map
        self.vocabulary = labels if isinstance(labels, OpenVocabulary) else None
        self.decisions = {}
        self.visual_memory = visual_memory
        self.discovery = discovery
        self.memory_matches = {}
        if self.vocabulary is not None:
            if self.vocabulary.encoder is not encoder:
                raise ValueError("Vocabulary and camera must share an encoder")
            if discovery is not None:
                discovery.scorer(self.vocabulary)
            self.text = None
            self._revision = None
            return
        if isinstance(labels, str):
            raise TypeError("Expected a sequence of object names")
        self.labels = tuple(labels)
        if not 1 <= len(self.labels) <= 256 or any(
            not isinstance(s, str) or not s.strip() or len(s) > 96 for s in self.labels
        ):
            raise ValueError("Expected 1 to 256 short object names")
        names = tuple(label.replace("-", " ").strip() for label in self.labels)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate object names")
        prompts = encoder.source.text(names).float().cpu().numpy()
        self.text = prompts.reshape(len(names), -1, prompts.shape[-1]).mean(axis=1)

    def _take(self, future, *, discard):
        """Wait for a naming batch in the pool. Its failure is raised unless discarded."""
        try:
            return future.result()
        except Exception as exc:
            if discard:
                return None
            raise RuntimeError("Tentative naming failed") from exc

    def clear(self, *, discard=False):
        """Forget every name. A naming batch still in the pool is waited for and dropped."""
        pending, self._tentative = self._tentative, None
        self.visible.clear()
        self.anchors.clear()
        self.prefetched.clear()
        self.decisions.clear()
        self.memory_matches.clear()
        if pending is not None:
            self._take(pending[0], discard=discard)

    def _collect(self):
        """Take the previous naming batch out of the pool, before anything is published.

        Keep the appearance from submission, even before the track was displayed.
        """
        pending, self._tentative = self._tentative, None
        if pending is not None:
            future, anchors = pending
            features, matches, scorer, votes = self._take(future, discard=False)
            self.anchors.update(anchors)
            if scorer is not None and scorer.labels is self.vocabulary.labels:
                self.decisions.update(zip(anchors, votes, strict=True))
            self.visible.update(zip(anchors, features, strict=True))
            if matches is not None:
                self.memory_matches.update(zip(anchors, matches, strict=True))

    def _names(self, row):
        if self.vocabulary is not None:
            return row
        return tuple(self.labels[i] for i in np.argsort(-row)[:3])

    def annotate(
        self,
        rgb,
        tracks,
        tentative=(),
        *,
        defer=False,
        group=False,
        pool=None,
        observations=None,
    ):
        """Spend at most one batch per frame. Publish only confirmed observations.

        With a `pool`, a batch that holds nothing but tentative tracks is handed
        to it as copied crops and waited for by the very next call, so its image
        pass overlaps the tracking of the next frame. Confirmed tracks, legacy
        labels and encoders without an internal lock are named on the spot.
        """
        unique = unique_tracks(tracks)
        blocked = {t["id"] for t in tracks if t["id"] not in unique or weak_evidence(t)}
        instances = {i: t["box"] for i, t in unique.items() if i not in blocked}
        confirmed = set(instances)
        for item in tentative:
            if item.identity not in blocked:
                instances.setdefault(item.identity, item.box)
        # Compare the target region inside the exposure actually encoded, not
        # its padded context (which can be dominated by the static background).
        current = {}
        for i, box in instances.items():
            observed = observations.get(i) if observations is not None else None
            if observed is not None and tuple(observed.box) == tuple(box):
                current[i] = observed.views[-1]
            else:
                current[i] = appearance(rgb, box)
        instances = {i: box for i, box in instances.items() if current[i] is not None}
        scorer = None
        if self.vocabulary is not None:
            revision = self.vocabulary.labels
            if revision is not self._revision:
                self.decisions.clear()
                self._revision = revision
            if self.discovery is not None:
                scorer = self.discovery.scorer(self.vocabulary)
        self._collect()
        # Invalidate all votes before any same-frame re-encoding. Adjacent
        # views may look similar even after drifting far from the source.
        for i, anchor in list(self.anchors.items()):
            if i not in instances or not distance(anchor, current[i]) <= 0.12:
                del self.anchors[i]
                self.visible.pop(i, None)
                self.decisions.pop(i, None)
                self.memory_matches.pop(i, None)
        # The identity pass just encoded these exact RGB regions. Reuse
        # only their image features. The old ID and name carry no votes.
        reused = set()
        if group and isinstance(self.encoder, FastEmbedding):
            for i, box in instances.items():
                if i in self.visible:
                    continue
                x, y, u, v = map(int, box)
                embedding = self.encoder.cached(rgb[y:v, x:u])
                if embedding is not None:
                    self.anchors[i] = current[i]
                    self.visible[i] = (
                        embedding
                        if self.text is None
                        else self._names(embedding @ self.text.T)
                    )
                    reused.add(i)

        def priority(i):
            x, y, u, v = map(int, instances[i])
            # A high contrast straight edge can have very few distinct
            # tones. Rank detail independently of the area in a busy frame.
            if len(instances) > WARMUP_BATCH:
                stride = max(1, max(u - x, v - y) // 96)
                gray = cv2.cvtColor(rgb[y:v:stride, x:u:stride], cv2.COLOR_RGB2GRAY)
                # Give sub-patch details at most a twofold boost. Unbounded
                # density lets a thin background strip outrank a whole object.
                tones = np.count_nonzero(np.bincount(gray.ravel()))
                boost = min(2.0, max(1.0, 16.0 / gray.size**0.5))
                return i in confirmed, tones * boost
            return i in confirmed, (u - x) * (v - y)

        pending = sorted(
            (i for i in instances if i not in self.visible), key=priority, reverse=True
        )[:WARMUP_BATCH]
        # Deliver the just-confirmed batch immediately. Queue smaller regions
        # for the next image instead of stalling every result for a second pass.
        if defer or confirmed & self.prefetched or len(reused) >= WARMUP_BATCH:
            pending = []
        self.prefetched = (set(pending) | reused) - confirmed
        if (
            pending
            and pool is not None
            and self.vocabulary is not None
            and isinstance(self.encoder, FastEmbedding)
            and self._tentative is None
            and not confirmed.intersection(pending)
        ):
            # Only private copies of the crops leave this thread; the frame does not.
            crops, owners = _naming_crops(rgb, [instances[i] for i in pending])
            future = pool.submit(
                _prepare_names,
                self.encoder,
                [crop.copy() for crop in crops],
                owners,
                self.visual_memory,
                scorer,
            )
            self._tentative = (future, {i: current[i] for i in pending})
            pending = []
        if pending:
            scores = _naming_scores(
                self.encoder, self.text, rgb, [instances[i] for i in pending]
            )
            for identity, row in zip(pending, scores, strict=True):
                self.anchors[identity] = current[identity]
                self.visible[identity] = self._names(row)
        if self.vocabulary is not None:
            # Forget abstentions as well as names on exit or vocabulary change.
            self.decisions = {
                i: d for i, d in self.decisions.items() if i in self.visible
            }
            # Finish text scoring in the same batch as the image embedding.
            # Tentative decisions stay private until the track is confirmed.
            for i, feature in self.visible.items():
                if i not in self.decisions:
                    self.decisions[i] = (scorer or self.vocabulary).assess(feature)
            for track in tracks:
                i = track["id"]
                # A caller may recycle display rows. Only this exposure's
                # temporal and async passes may add validation or suggestions.
                for field in (
                    "memory_evidence",
                    "suggested_name",
                    "async_evidence",
                    "label_status",
                    "validated",
                    "provisional",
                ):
                    track.pop(field, None)
                if i not in self.visible:
                    track.update(candidates=[], name=None, recognition="pending")
                    continue
                decision = self.decisions[i]
                track.update(decision, candidates=list(decision["candidates"]))
            return
        for track in tracks:
            track["candidates"] = list(self.visible.get(track["id"], ()))


def _mps(torch):
    backends = getattr(torch.backends, "mps", None)
    return bool(backends is not None and backends.is_available())


class FastEmbedding:
    def __init__(
        self, model=None, *, device=None, dtype=None, cache=DEFAULT_CACHE, survey=False
    ):
        self.survey = survey
        self.source = semantic_model.load() if model is None else model
        for attribute in ("model", "processor", "image", "torch", "device"):
            if not hasattr(self.source, attribute):
                raise TypeError(
                    "model must be the SigLIP 2 wrapper from semantic_model."
                )
        self.torch = self.source.torch
        self.device = self.source.device if device is None else str(device)
        if self.device not in ("cpu", "mps"):
            raise ValueError("device must be 'cpu' or 'mps'.")
        if self.device == "mps" and not _mps(self.torch):
            raise RuntimeError("MPS is not available on this machine.")
        parameters = list(self.source.model.parameters())
        shared = parameters[0] if parameters else None
        shared_dtype = self.torch.float32 if shared is None else shared.dtype
        # Half precision is the default on the GPU only; on the CPU the shared model's own
        # precision is kept so a CPU wrapper shares the network instead of copying it.
        self.dtype = (
            (shared_dtype if self.device == "cpu" else self.torch.float16)
            if dtype is None
            else dtype
        )
        if self.dtype not in (self.torch.float16, self.torch.float32):
            raise ValueError("Expected float16 or float32.")
        if cache < 0:
            raise ValueError("cache must be zero or a positive number of crops.")
        self.cache_size = int(cache)
        self._private = self.device != self.source.device or self.dtype != shared_dtype
        self._network, self._vectors = None, OrderedDict()
        self._lock = threading.Lock()
        self._reference_lock = threading.Lock()
        self._reference = None
        self.network_calls, self.warmed = 0, False
        self._reader = None
        self._camera_first = False
        self.borrowed = 0

    def background_reader(self, *, survey=False, camera_first=False):
        """Share immutable weights and read exact hits from the live cache.

        Create after warmup and before starting the capture loop. The two
        caches and their locks stay separate. A reader never evicts live
        entries. With camera_first the background thread gives an in-flight
        camera batch up to one 30 Hz interval to publish its exact hits.
        The camera never waits for a background cache or its inference.
        Device contention still needs an explicit latency comparison.
        """
        if not self.warmed or self._network is None or self._reader is not None:
            raise RuntimeError("A warmed primary encoder is required")
        reader = FastEmbedding(
            self.source,
            device=self.device,
            dtype=self.dtype,
            cache=self.cache_size,
            survey=survey,
        )
        reader._network = self._network
        reader._reader = self
        reader._camera_first = camera_first
        reader.warmed = True
        return reader

    def _prepare(self):
        """The network to run: the shared one, or an unshared half-precision copy on the GPU."""
        if self._network is None:
            network = self.source.model
            if self._private:
                # The text encoder is large and unused during re-identification.
                network = (
                    deepcopy(getattr(network, "vision_model", network))
                    .to(device=self.device, dtype=self.dtype)
                    .eval()
                )
            self._network = network
        return self._network

    def warmup(self):
        """Warm each possible MPS shape so single observations need no padding."""
        batch = [np.full((2, 2, 3), i + 1, np.uint8) for i in range(WARMUP_BATCH)]
        sizes = range(1, WARMUP_BATCH + 1) if self.device == "mps" else [WARMUP_BATCH]
        for size in sizes:
            for _ in range(2):
                self.embed(batch[:size], use_cache=False)
        self.warmed = True

    def embed(self, images, *, use_cache=True):
        """Unit float32 vectors, one per uint8 HxWx3 crop, in the order given."""
        images = list(images)
        if not images:
            return np.zeros((0, 0), np.float32)
        keys = []
        for image in images:
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[2] != 3
                or min(image.shape[:2]) < 1
            ):
                raise TypeError("each crop must be a uint8 HxWx3 array.")
            keys.append((image.shape, sha256(image.tobytes()).digest()))
        with self._lock:
            cache = self._vectors if use_cache else OrderedDict()
            missing = {
                k: im for k, im in zip(keys, images, strict=True) if k not in cache
            }
            primary = self._reader
            if (
                primary is not None
                and use_cache
                and missing
                and primary._lock.acquire(timeout=1 / 30 if self._camera_first else 0)
            ):
                try:
                    for key in tuple(missing):
                        vector = primary._vectors.get(key)
                        if vector is not None:
                            cache[key] = vector.copy()
                            del missing[key]
                            self.borrowed += 1
                finally:
                    primary._lock.release()
            if missing:
                cache.update(
                    zip(missing, self._run(list(missing.values())), strict=True)
                )
            vectors = np.stack([cache[key] for key in keys])
            for key in keys:
                cache.move_to_end(key)
            while len(cache) > self.cache_size:
                cache.popitem(last=False)
        vectors.setflags(write=False)
        return vectors

    __call__ = embed

    def vocabulary_reference(self):
        """Estimate generic shape affinity once per encoder, outside the live loop."""
        with self._reference_lock:
            if self._reference is None:
                images = []
                for i in range(12):
                    gray = (42, 127, 201)[i % 3]
                    image = np.full((64, 64, 3), gray, dtype=np.uint8)
                    ink = 202 if gray == 42 else 48
                    cv2.ellipse(
                        image, (32, 32), (12 + i, 22), i * 33, 0, 360, (ink,) * 3, -1
                    )
                    images.append(image)
                # The mean preserves the scale of an average cosine similarity.
                reference = self.embed(images, use_cache=False).mean(axis=0)
                reference.setflags(write=False)
                self._reference = reference
            return self._reference

    def cached(self, image):
        """Nonblocking exact crop lookup. A miss never schedules inference."""
        key = (image.shape, sha256(image.tobytes()).digest())
        if not self._lock.acquire(blocking=False):
            return None
        try:
            vector = self._vectors.get(key)
            return None if vector is None else vector.copy()
        finally:
            self._lock.release()

    def _run(self, images):
        if self.survey:
            # Throughput mode for a dedicated survey worker. Keep every
            # crop at native resolution, isolated on the batch dimension.
            return np.concatenate(
                [
                    self._batch(images[i : i + SURVEY_BATCH])
                    for i in range(0, len(images), SURVEY_BATCH)
                ]
            )
        # Reuse the warmed shapes without re-encoding duplicate images.
        if self.device != "mps":
            return self._batch(images)
        # Stage a whole swap group together, bounding temporary pixel storage.
        # Custom processors keep their original batching contract.
        width = WARMUP_BATCH
        if isinstance(self.source, semantic_model.Siglip):
            width *= 2
        if len(images) <= width:
            return self._batch(images)
        return np.concatenate(
            [self._batch(images[i : i + width]) for i in range(0, len(images), width)]
        )

    def _forward(self, network, pixels):
        self.network_calls += 1
        if hasattr(network, "get_image_features"):
            return network.get_image_features(pixel_values=pixels)
        return network(pixel_values=pixels).pooler_output

    def _vision_features(self, network, pixels):
        if self.survey or self.device != "mps" or len(pixels) <= WARMUP_BATCH:
            return self._forward(network, pixels)
        # Keep the original image batches and their numerical behavior. Only
        # synchronize with the CPU once, after both GPU passes have been queued.
        return self.torch.cat(
            [self._forward(network, part) for part in pixels.split(WARMUP_BATCH)]
        )

    def _batch(self, images):
        source = self.source
        pictures = [
            source.image.frombytes(
                "RGB", (image.shape[1], image.shape[0]), image.tobytes()
            )
            for image in images
        ]
        network = self._prepare()
        torch = self.torch
        with torch.inference_mode():
            if self.device == "mps" and isinstance(source, semantic_model.Siglip):
                # The pinned SigLIP 2 processor uses PIL bilinear resizing
                # and equal channel means/stds of 0.5. Process the batch once.
                pixels = _siglip_pixels(source, pictures)
            else:
                pixels = source.processor(pictures, return_tensors="pt").pixel_values
            pixels = pixels.to(device=self.device, dtype=self.dtype)
            features = self._vision_features(network, pixels)
            features = torch.nn.functional.normalize(features.float(), dim=-1).cpu()
        if not bool(torch.isfinite(features).all()) or bool(
            (features.norm(dim=-1) < 1e-6).any()
        ):
            raise RuntimeError("SigLIP 2 returned unusable vectors; try dtype=float32.")
        return np.asarray(features, dtype=np.float32)

    def clear_cache(self):
        """Discard crop vectors between independent camera sessions."""
        with self._lock:
            self._vectors.clear()

    def close(self):
        """Release a private network copy; the shared model is untouched."""
        with self._lock:
            self._reader = None
            self._network = None
            self._vectors.clear()
            self.warmed = False


def _siglip_pixels(source, pictures):
    processor = source.processor
    # Custom checkpoints may use different rescaling or normalization.
    if (
        not processor.do_resize
        or not processor.do_normalize
        or not processor.do_rescale
        or not all(k in processor.size for k in ("width", "height"))
        or not np.all(np.asarray(processor.image_mean) == 0.5)
        or not np.all(np.asarray(processor.image_std) == 0.5)
    ):
        return processor(pictures, return_tensors="pt").pixel_values
    size = (processor.size["width"], processor.size["height"])
    arrays = np.stack(
        [np.asarray(image.resize(size, processor.resample)) for image in pictures]
    )
    pixels = source.torch.from_numpy(arrays).permute(0, 3, 1, 2).float()
    return pixels.mul_(processor.rescale_factor).sub_(0.5).mul_(2).contiguous()
