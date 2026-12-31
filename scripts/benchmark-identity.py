"""Compare consecutive-box matching, sparse propagation and wall-clock live identity."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.multi_tracks import _assign
from pipeline.training.object_proposals import propose
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.persistent_perception import PersistentPerception
from pipeline.training.temporal_rgb import _iou


def assign(boxes, tracks, threshold=0.5):
    costs = []
    for box in boxes:
        overlaps = [_iou(box, t["box"]) if box else 0 for t in tracks]
        costs.append([1 - iou if iou >= threshold else None for iou in overlaps])
    return [tracks[i]["id"] if i is not None else None for i in _assign(costs)]


def grade(rows, truth):
    """No target IDs or boxes are read until the entire stream has finished."""
    hits = switches = retained = returns = visible = ghosts = hidden = swapped = (
        total
    ) = 0
    n = len(truth[0])
    previous = [None] * n
    visible_ids = []
    for i, (row, boxes) in enumerate(zip(rows, truth, strict=True)):
        tracks = row["tracks"]
        ids = {t["id"] for t in tracks}
        if len(ids) != len(tracks) or None in ids:
            raise ValueError("Invalid identity output")
        matched = assign(boxes, tracks)
        visible_ids.append(matched)
        for j, (box, now) in enumerate(zip(boxes, matched, strict=True)):
            if box is None:
                hidden += 1
                ghosts += previous[j] in ids
                continue
            visible += 1
            if i and truth[i - 1][j] is None:
                last = i - 1
                while last >= 0 and truth[last][j] is None:
                    last -= 1
                if last >= 0:
                    returns += 1
                    same = now is not None and now == visible_ids[last][j]
                    retained += same
                    if sum(b is None for b in truth[i - 1]) > 1:
                        total += 1
                        swapped += same
            if now is not None:
                hits += 1
                switches += previous[j] is not None and previous[j] != now
                previous[j] = now
        row["matched"] = matched
    return {
        "hits": hits,
        "visible": visible,
        "switches": switches,
        "retained": retained,
        "returns": returns,
        "swap_retained": swapped,
        "swaps": total,
        "ghosts": ghosts,
        "hidden": hidden,
        "reported": sum(len(r["tracks"]) for r in rows),
    }


def evaluate(
    folder,
    mode,
    cache=None,
    fps=10.0,
    start_frame=0,
    continuous=False,
    swap_encoder=None,
    live_detector=None,
    labels=None,
    visual_memory=None,
    discovery=None,
    namer=None,
    active_view=None,
    room_mapper=None,
    room_rgbd=False,
    audit_memory=False,
    temporal_pairs=False,
    split_returns=False,
    localize_entries=False,
):
    files = sorted(folder.glob("[0-9]*.png"), key=lambda f: int(f.stem))
    if not files or [int(f.stem) for f in files] != list(range(len(files))):
        raise ValueError("Missing frames")
    if start_frame and (mode != "live" or not 0 < start_frame < len(files)):
        raise ValueError("Start frame must be within a live clip")
    frames = []
    for f in files[start_frame:]:
        with Image.open(f) as im:
            frames.append(np.array(im.convert("RGB")))
    registered = {}
    if room_rgbd:
        if room_mapper is None or mode != "live":
            raise ValueError("Registered keyframes require a live room mapper")
        for k, image in enumerate(frames):
            path = files[k + start_frame].with_suffix(".npz")
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as frame:
                if not np.array_equal(frame["rgb"], image):
                    raise ValueError("RGB-D capture does not match the live frame")
                registered[k] = {
                    name: frame[name]
                    for name in ("depth", "intrinsics", "world_from_camera")
                }
        if not registered:
            raise ValueError("No registered RGB-D keyframes found")
    calls = []
    if mode == "record":
        records = []
        for image in frames:
            start = perf_counter()
            proposals = propose(image)
            elapsed = perf_counter() - start
            records.append(
                {
                    "sha": sha256(image.tobytes()).hexdigest(),
                    "boxes": proposals,
                    "seconds": elapsed,
                }
            )
        return records
    if mode == "live":

        def detect(image):
            start = perf_counter()
            result = (live_detector or propose)(image)
            calls.append(perf_counter() - start)
            return result
    elif mode == "motion":
        # Isolate new arrivals and visual memory without any model calls.
        def detect(image):
            return []
    else:
        records = json.loads((cache / (folder.name + ".json")).read_text())
        if len(records) != len(frames):
            raise ValueError("Missing detector records")
        if any(
            sha256(img.tobytes()).hexdigest() != rec["sha"]
            for img, rec in zip(frames, records, strict=True)
        ):
            raise ValueError("Frame digest mismatch")

        def detect(image):
            entry = records[len(calls)]
            calls.append(entry["seconds"])
            return entry["boxes"]

    rows = []
    last = []
    serial = 0
    camera = PersistentPerception(
        detect,
        refresh=1.0 if mode == "live" else None,
        continuous=continuous,
        swap_encoder=swap_encoder,
        small_objects=live_detector is not None,
        labels=labels,
        visual_memory=visual_memory,
        discovery=discovery,
        namer=namer,
        active_view=active_view,
        temporal_pairs=temporal_pairs,
        split_returns=split_returns,
        localize_entries=localize_entries,
    )
    start = epoch = perf_counter()
    jobs = []
    attempted = 0
    current_memory = {}
    try:
        for k, image in enumerate(frames):
            if k and mode == "live":
                sleep(max(0, epoch + k / fps - perf_counter()))
            tick = perf_counter()
            if mode == "iou":
                # Spatial reference, with a fresh detector on every frame.
                proposals = detect(image)
                current = [t["box"] for t in proposals]
                ids = assign(current, last, 0.3)
                last = []
                for box, identity in zip(current, ids, strict=True):
                    if identity is None:
                        serial += 1
                        identity = serial
                    last.append({"id": identity, "box": box})
                answer = {"tracks": last, "refresh": "every"}
            else:
                answer = camera.update(image, k / fps)
                if audit_memory:
                    current_memory[str(k)] = {
                        "tracks": [
                            {"id": v.identity, "box": list(v.box)}
                            for v in camera.memory.instances
                            if v.seen == k / fps
                        ]
                    }
                if room_mapper is not None and (
                    k in registered if room_rgbd else k % max(1, round(fps / 2)) == 0
                ):
                    attempted += 1
                    windows = answer.get("mapping_boxes")
                    if windows is None:
                        windows = (t["box"] for t in answer["tracks"])
                    job = room_mapper.submit(
                        image,
                        stamp=k + start_frame,
                        boxes=[tuple(map(int, box)) for box in windows],
                        **registered.get(k, {}),
                    )
                    if job is not None:
                        jobs.append(job)
            end = perf_counter()
            if not k:
                epoch = end
            rows.append(
                {
                    "tracks": answer["tracks"],
                    **(
                        {"mapping_boxes": answer["mapping_boxes"]}
                        if "mapping_boxes" in answer
                        else {}
                    ),
                    "refresh": answer["refresh"],
                    "ms": (end - tick) * 1000,
                    "late_ms": (end - epoch - k / fps) * 1000
                    if mode == "live"
                    else None,
                }
            )
    finally:
        camera.close()
    wall = perf_counter() - start
    # Only drain after the live latency measurement has ended.
    room = {}
    if room_mapper is not None:
        # Only the producer can supersede jobs, and all offers have ended.
        superseded = sum(job.cancelled() for job in jobs)
        previews = [job.preview for job in jobs if hasattr(job, "preview")]
        jobs = [job for job in jobs if not job.cancelled()]
        for job in jobs:
            if hasattr(job, "mapped"):
                job.mapped.result()
        mapped_at = perf_counter()
        keyframes = [job.result() for job in jobs]
        room = {
            "keyframes": keyframes,
            "room_rgbd": room_rgbd,
            "room_dropped": attempted - len(jobs),
            "room_superseded": superseded,
            "room_drain_seconds": perf_counter() - start - wall,
            "survey_drain_seconds": perf_counter() - mapped_at
            if any(hasattr(job, "mapped") for job in jobs)
            else 0.0,
        }
        if previews:
            room["geometry_previews"] = [
                p.result() for p in previews if not p.cancelled()
            ]
            room["preview_dropped"] = attempted - len(room["geometry_previews"])
    if (folder / "truth.json").exists():
        truth = json.loads((folder / "truth.json").read_text())
    else:
        # The earlier moving-camera suite labels one target per clip.
        metadata = json.loads((folder / "manifest.json").read_text())
        for k, fr in enumerate(metadata["frames"]):
            if fr["image"] != files[k].name or not np.isclose(fr["timestamp"], k / fps):
                raise ValueError("Inconsistent moving-camera capture")
        truth = {
            "camera": metadata["source"],
            "frames": [[r["box"]] for r in metadata["frames"]],
        }
    scores = grade(rows, truth["frames"][start_frame:])
    if "relocated" in truth:
        # Simultaneous disappearances alone are not evidence of a swap.
        scores["swaps"] = scores["returns"] if truth["relocated"] else 0
        scores["swap_retained"] = scores["retained"] if truth["relocated"] else 0
    return {
        **room,
        **({"current_memory": current_memory} if audit_memory else {}),
        "camera": truth["camera"],
        "mode": mode,
        "realtime": live_detector is not None,
        "visual_memory": visual_memory is not None,
        "discovery": discovery is not None,
        "labels": labels.labels
        + getattr(discovery, "added", ())
        + getattr(discovery, "provisional", ())
        if isinstance(labels, OpenVocabulary)
        else labels,
        "learned_phrases": getattr(discovery, "added", ()),
        "provisional_phrases": getattr(discovery, "provisional", ()),
        "open_vocabulary": (
            {
                "min_score": labels.min_score,
                "min_margin": labels.min_margin,
                "calibration": getattr(labels, "calibration", None),
            }
            if isinstance(labels, OpenVocabulary)
            else None
        ),
        "continuous": continuous,
        "swap_encoder": swap_encoder is not None,
        "clip": folder.name,
        "fps": fps,
        "wall_seconds": wall,
        "detector_seconds": calls,
        "rows": rows,
        "start_frame": start_frame,
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--mode", choices=("live", "iou", "initial", "record", "motion"), required=True
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Start a fresh live stream midway through a clip",
    )
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument(
        "--swap-encoder",
        action="store_true",
        help="Enable local SigLIP 2 for simultaneous returns",
    )
    parser.add_argument(
        "--fps", type=float, help="Default 30 Hz for realtime, 10 Hz otherwise"
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Warm compact OWLv2 and batched SigLIP 2, enable small-object proposals",
    )
    parser.add_argument(
        "--labels", nargs="+", help="Also time closed-set name ranking on new tracks"
    )
    parser.add_argument(
        "--phrase",
        action="append",
        default=[],
        help="Open query, repeat for more phrases",
    )
    parser.add_argument(
        "--vocabulary",
        type=Path,
        help="UTF-8 phrases, one per line. Can include discovered names.",
    )
    parser.add_argument(
        "--raw-vocabulary",
        action="store_true",
        help="Use the original unadjusted phrase scores and thresholds",
    )
    parser.add_argument(
        "--visual-memory", type=Path, help="Confirmed camera examples in SQLite"
    )
    parser.add_argument(
        "--memory-source", help="Recording or rig to exclude from memory"
    )
    parser.add_argument(
        "--discover", type=Path, help="Learn unlabeled observations in SQLite"
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Use other sources' verified camera nominations",
    )
    parser.add_argument(
        "--caption-model",
        type=Path,
        help="Learn after replay with a local MLX-VLM model",
    )
    parser.add_argument(
        "--caption-python", type=Path, help="Python with MLX-VLM installed"
    )
    parser.add_argument(
        "--async-local", action="store_true", help="Use a warm MLX model during replay"
    )
    parser.add_argument(
        "--async-openai",
        choices=["gpt-5.4-nano", "gpt-5.4-mini"],
        help="Send unknown RGB crops to the OpenAI API",
    )
    parser.add_argument("--max-openai-calls", type=int)
    parser.add_argument(
        "--localize-entries",
        action="store_true",
        help="Exclude one-sided shadow margins from reported arrival boxes",
    )
    parser.add_argument(
        "--temporal-pairs",
        action="store_true",
        help="Check paired returns against an earlier view while a third object remains visible",
    )
    parser.add_argument(
        "--split-returns",
        action="store_true",
        help="Experimentally separate two objects joined by a weak shadow on return",
    )
    parser.add_argument(
        "--active-view",
        action="store_true",
        help="Reconstruct a stable RGB crop before background naming",
    )
    parser.add_argument(
        "--early-stable",
        action="store_true",
        help="Allow two stable local crops to bypass the global arrival delay",
    )
    parser.add_argument(
        "--seed-conflict",
        action="store_true",
        help="Abstain on an accepted seed name contested by two other cameras",
    )
    parser.add_argument(
        "--caption-preflight",
        action="store_true",
        help="Skip local captions that cannot pass independent-source verification",
    )
    parser.add_argument(
        "--name-diagnostics",
        action="store_true",
        help="After each clip, drain the local caption worker and record counts",
    )
    parser.add_argument(
        "--replay-detail",
        action="store_true",
        help="Inspect current and prior registered detail PNGs on the local caption worker",
    )
    parser.add_argument(
        "--room-vocabulary",
        type=Path,
        help="Recheck live track boxes in CPU room memory up to twice per second",
    )
    parser.add_argument(
        "--room-rgbd",
        action="store_true",
        help="Use registered NPZ frames instead of fixed-rate image samples and verify old surfaces",
    )
    parser.add_argument("--room-multiview", action="store_true")
    parser.add_argument("--room-relocate", action="store_true")
    parser.add_argument("--room-follow-moves", action="store_true")
    parser.add_argument(
        "--room-isolated-preview",
        action="store_true",
        help="Run the registered geometry preview in a dedicated CPU process",
    )
    parser.add_argument(
        "--room-geometry-preview",
        action="store_true",
        help="Track provisional surfaces independently of persistent visual memory",
    )
    parser.add_argument(
        "--room-latest",
        action="store_true",
        help="Replace a queued camera keyframe with the newest registered view",
    )
    parser.add_argument(
        "--room-camera-first",
        action="store_true",
        help="Buffer one registered frame and let live crop inference finish first",
    )
    parser.add_argument(
        "--room-match-height",
        action="store_true",
        help="Compare precise simulated heights during registered room relocation",
    )
    parser.add_argument(
        "--room-support-levels",
        action="store_true",
        help="Search for objects on multiple horizontal surfaces in a calibrated Z-up room",
    )
    parser.add_argument(
        "--room-expand-depth",
        action="store_true",
        help="Search calibrated keyframes beyond the live track list",
    )
    parser.add_argument(
        "--room-steady",
        action="store_true",
        help="Batch isolated room crops and reuse verified stationary RGB-D regions",
    )
    parser.add_argument(
        "--room-share-encoder",
        action="store_true",
        help="Share live model weights and exact crop hits with a separate room cache",
    )
    args = parser.parse_args()
    if (args.room_multiview or args.room_share_encoder) and not args.room_vocabulary:
        parser.error("Room encoder options require --room-vocabulary")
    if args.room_rgbd and not args.room_vocabulary:
        parser.error("--room-rgbd requires --room-vocabulary")
    if args.room_steady and not args.room_rgbd:
        parser.error("--room-steady requires --room-rgbd")
    if args.room_expand_depth and not args.room_rgbd:
        parser.error("--room-expand-depth requires --room-rgbd")
    if args.room_support_levels and not args.room_rgbd:
        parser.error("--room-support-levels requires --room-rgbd")
    if args.room_relocate and not args.room_support_levels:
        parser.error("--room-relocate requires --room-support-levels")
    if args.room_match_height and not args.room_relocate:
        parser.error("--room-match-height requires --room-relocate")
    if args.room_follow_moves and not args.room_relocate:
        parser.error("--room-follow-moves requires --room-relocate")
    if args.room_latest and not args.room_camera_first:
        parser.error("--room-latest requires --room-camera-first")
    if args.room_isolated_preview and not args.room_geometry_preview:
        parser.error("--room-isolated-preview requires --room-geometry-preview")
    if args.room_geometry_preview and not (args.room_latest and args.room_follow_moves):
        parser.error(
            "--room-geometry-preview requires --room-latest and --room-follow-moves"
        )
    if args.room_camera_first and not (args.room_rgbd and args.room_share_encoder):
        parser.error(
            "--room-camera-first requires --room-rgbd and --room-share-encoder"
        )
    if args.room_vocabulary and not args.realtime:
        parser.error("--room-vocabulary requires --realtime")
    if args.temporal_pairs and not args.realtime:
        parser.error("--temporal-pairs requires --realtime")
    if args.split_returns and not args.realtime:
        parser.error("--split-returns requires --realtime")
    if args.localize_entries and not args.realtime:
        parser.error("--localize-entries requires --realtime")
    if args.active_view and not (args.async_local or args.async_openai):
        parser.error("--active-view requires asynchronous naming")
    if args.early_stable and not (args.active_view and args.async_local):
        parser.error("--early-stable requires --active-view and --async-local")
    if args.seed_conflict and not args.expand:
        parser.error("--seed-conflict requires --expand")
    if args.caption_preflight and not args.async_local:
        parser.error("--caption-preflight requires --async-local")
    if args.name_diagnostics and not args.async_local:
        parser.error("--name-diagnostics requires --async-local")
    if args.replay_detail and not (
        args.active_view and args.async_local and args.mode == "live"
    ):
        parser.error(
            "--replay-detail requires --active-view, --async-local and live mode"
        )
    if args.async_openai:
        if (
            args.async_local
            or args.caption_model
            or args.caption_python
            or not args.expand
            or not args.max_openai_calls
        ):
            parser.error(
                "Cloud naming requires --expand, --max-openai-calls and no local model"
            )
    elif args.max_openai_calls is not None:
        parser.error("--max-openai-calls requires --async-openai")
    if args.async_local and not (args.caption_python and args.caption_model):
        parser.error("--async-local requires a local caption Python and model")
    batch = None
    if args.expand and (not args.discover or args.raw_vocabulary):
        parser.error("--expand requires --discover and calibrated queries")
    if args.caption_model or args.caption_python:
        if not (args.expand and args.caption_model and args.caption_python):
            parser.error(
                "Supply --expand, --caption-model and --caption-python together"
            )
        from pipeline.training.vocabulary_learning import CaptionBatch

        if not args.async_local:
            batch = CaptionBatch(
                args.discover, python=args.caption_python, model=args.caption_model
            )
    if args.vocabulary is not None:
        with args.vocabulary.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    args.phrase.append(line.strip())
                if len(args.phrase) > 4096:
                    parser.error("Too many input phrases")
        if not args.phrase:
            parser.error("No phrases to match")
    if args.labels and args.phrase:
        parser.error("Choose open queries or fixed labels")
    memory = None
    discovery = None
    if args.discover is not None:
        if not (
            args.memory_source
            and args.phrase
            and args.realtime
            and args.continuous
            and args.mode == "live"
        ):
            parser.error(
                "Use --discover with --memory-source, --realtime --mode live --continuous and open queries"
            )
        from pipeline.training.first_sight import DiscoveryMemory

        if args.expand:
            from pipeline.training.vocabulary_learning import VocabularyDiscovery

            discovery = VocabularyDiscovery(
                args.discover,
                source=args.memory_source,
                batch=batch,
                seed_conflict=args.seed_conflict,
            )
        else:
            discovery = DiscoveryMemory(args.discover, source=args.memory_source)
    if args.visual_memory is not None or (
        args.memory_source is not None and discovery is None
    ):
        if not (
            args.visual_memory and args.memory_source and args.phrase and args.realtime
        ):
            parser.error(
                "Use --visual-memory with --memory-source, --realtime and open queries"
            )
        if not args.visual_memory.is_file():
            parser.error("Missing visual memory database")
        from pipeline.training.temporal_names import VisualMemory

        memory = VisualMemory(args.visual_memory, source=args.memory_source)
    if args.raw_vocabulary and not args.phrase:
        parser.error("--raw-vocabulary requires --phrase or --vocabulary")
    if (args.labels or args.phrase) and not args.realtime:
        parser.error("Naming requires --realtime")
    if args.fps is None:
        args.fps = 30.0 if args.realtime else 10.0
    encoder = None
    detector = None
    if args.realtime:
        if args.mode != "live" or not args.continuous:
            parser.error("--realtime requires --mode live --continuous")
        from pipeline.training.fast_embedding import FastEmbedding
        from pipeline.training.object_proposals import compact_detector

        now = perf_counter()
        detector = compact_detector()
        encoder = FastEmbedding()
        encoder.warmup()
        if args.phrase:
            args.labels = OpenVocabulary(
                encoder, args.phrase, calibrate=not args.raw_vocabulary
            )
        print("model load and warmup seconds", perf_counter() - now, flush=True)
    elif args.swap_encoder:
        if not args.continuous:
            parser.error("--swap-encoder requires --continuous")
        from pipeline.training.semantic_model import load

        encoder = load().embed
    if not 0 < args.fps <= 120 or args.continuous and args.mode in ("record", "iou"):
        parser.error("Invalid FPS or tracking mode")
    if args.mode in ("iou", "initial") and args.cache is None:
        parser.error("Offline modes require --cache")
    dirs = sorted(
        f.parent
        for f in args.root.glob(
            "*/truth.json" if any(args.root.glob("*/truth.json")) else "*/manifest.json"
        )
        if not args.clips or f.parent.name in args.clips
    )
    if not dirs or (args.clips and len(dirs) != len(set(args.clips))):
        parser.error("Missing requested clips")
    args.output.mkdir(exist_ok=True, parents=True)
    from contextlib import nullcontext

    namer = None
    if args.async_local or args.async_openai:
        from pipeline.training.async_naming import AsyncNamer
        from pipeline.training.caption_backends import LocalCaptioner, OpenAICaptioner

        provider = (
            LocalCaptioner(args.caption_python, args.caption_model)
            if args.async_local
            else OpenAICaptioner(args.async_openai, max_calls=args.max_openai_calls)
        )
        namer = AsyncNamer(
            provider, early_stable=args.early_stable, preflight=args.caption_preflight
        )
    with batch or nullcontext(), namer or nullcontext():
        worker = None
        scan = None
        try:
            if args.room_vocabulary:
                if args.room_share_encoder:
                    worker = encoder.background_reader(
                        survey=args.room_steady, camera_first=args.room_camera_first
                    )
                else:
                    worker = FastEmbedding(device="cpu", survey=args.room_steady)
                    worker.warmup()
                scan = OpenVocabulary(
                    worker, args.room_vocabulary.read_text().splitlines()
                )
            replay_folders(
                dirs, args, encoder, detector, memory, discovery, namer, scan
            )
        finally:
            if worker is not None:
                worker.close()
    if namer:
        print("Async naming", dict(namer.stats))
    if batch:
        print("Stored camera nominations", batch.saved)


def replay_folders(
    dirs, args, encoder, detector, memory, discovery, namer=None, scan=None
):
    from contextlib import nullcontext

    from pipeline.training.active_view import ActiveView
    from pipeline.training.room_mapper import RoomMapper

    temporal_pairs = getattr(args, "temporal_pairs", False)
    for folder in dirs:
        inspect_jobs = namer is not None and getattr(args, "name_diagnostics", False)
        preflight = getattr(namer, "preflight", False)
        if preflight:
            skipped_before = namer.stats["preflight_skipped"]
        if inspect_jobs:
            before = namer.stats.copy()
        view = ActiveView() if args.active_view else None
        if getattr(args, "replay_detail", False):
            from pipeline.training.replay_detail import make_replay_view

            with Image.open(folder / f"{args.start_frame}.png") as frame:
                view = make_replay_view(
                    folder,
                    start_frame=args.start_frame,
                    fps=args.fps,
                    shape=frame.size[::-1],
                )
        if args.realtime:
            from pipeline.training import mono_rgb, object_proposals

            # Paired replacement clips repeat the opening RGB frames.
            # Each clip must pay for its own detector and crop inference.
            object_proposals._generic_scores.cache_clear()
            mono_rgb._frame_features.cache_clear()
            encoder.clear_cache()
        if scan is not None:
            scan.encoder.clear_cache()
            borrowed = scan.encoder.borrowed
            calls = scan.encoder.network_calls
        with (
            RoomMapper(
                ":memory:",
                folder.name,
                vocabulary=scan,
                visual_memory=True,
                reproject=args.room_rgbd,
                multiview=args.room_multiview,
                steady=args.room_steady,
                expand_depth=args.room_expand_depth,
                support_levels=args.room_support_levels,
                relocate=args.room_relocate,
                match_height=args.room_match_height,
                follow_moves=args.room_follow_moves,
                buffer_keyframe=args.room_camera_first,
                latest_keyframe=args.room_latest,
                geometry_preview=args.room_geometry_preview,
                isolated_preview=args.room_isolated_preview,
            )
            if scan is not None
            else nullcontext()
        ) as survey:
            report = evaluate(
                folder,
                args.mode,
                args.cache,
                start_frame=args.start_frame,
                fps=args.fps,
                continuous=args.continuous,
                swap_encoder=encoder,
                live_detector=detector,
                labels=args.labels,
                visual_memory=memory,
                discovery=discovery,
                namer=namer,
                active_view=view,
                room_mapper=survey,
                room_rgbd=args.room_rgbd,
                temporal_pairs=temporal_pairs,
                split_returns=args.split_returns,
                localize_entries=args.localize_entries,
            )
        if inspect_jobs:
            report["live_name_at_close"] = dict(namer.stats - before)
            report["prior_nomination_count"] = len(discovery.nominations)
            report["detail_at_close"] = dict(getattr(view, "detail_stats", None) or {})
            drain_started = perf_counter()
            report["worker_at_close"] = dict(namer.drain_for_report() - before)
            report["name_drain_seconds"] = perf_counter() - drain_started
            report["detail_drained"] = dict(getattr(view, "detail_stats", None) or {})
        report["temporal_pairs"] = temporal_pairs
        report["split_enabled"] = args.split_returns
        report["localize_entries"] = args.localize_entries
        if scan is not None:
            report["room_labels"] = scan.labels
            report["room_multiview"] = args.room_multiview
            report["room_steady"] = args.room_steady
            report["room_expand_depth"] = (
                args.room_expand_depth or args.room_support_levels
            )
            report["room_support_levels"] = args.room_support_levels
            report["room_relocate"] = args.room_relocate
            report["room_match_height"] = args.room_match_height
            report["room_follow_moves"] = args.room_follow_moves
            report["room_shared_encoder"] = args.room_share_encoder
            report["room_camera_first"] = args.room_camera_first
            report["room_latest"] = args.room_latest
            report["room_isolated_preview"] = args.room_isolated_preview
            report["room_borrowed"] = scan.encoder.borrowed - borrowed
            report["room_encoder_calls"] = scan.encoder.network_calls - calls
        if getattr(args, "seed_conflict", False):
            report["seed_conflict"] = True
        if namer is not None:
            report["active_view"] = args.active_view
            report["early_stable"] = args.early_stable
            report["caption_preflight"] = preflight
            report["preflight_skipped"] = (
                namer.stats["preflight_skipped"] - skipped_before if preflight else 0
            )
            if getattr(view, "detail_stats", None) is not None:
                report["replay_detail_at_close"] = (
                    report["detail_at_close"]
                    if inspect_jobs
                    else dict(view.detail_stats)
                )
            report["async_model"] = (
                args.async_openai or args.caption_model.resolve().name
            )
        with (args.output / (folder.name + ".json")).open("x") as f:
            json.dump(report, f, allow_nan=False)
        if args.mode == "record":
            print(folder.name, len(report), "recorded", flush=True)
        else:
            print(
                folder.name,
                report["scores"],
                len(report["detector_seconds"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
