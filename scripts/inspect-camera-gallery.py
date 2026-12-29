"""Collect vocabulary nominations from camera tracking reports, offline.

Use only original stream reports. No evaluation boxes, names, replacements,
segmentation masks or model-side object attributes enter the gallery.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.training.inspection_gallery import InspectionGallery, nominate
from pipeline.training.vocabulary_learning import CaptionBatch, VocabularyDiscovery


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable exposure {path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def collect(folder, report, *, detail=True, paired=False):
    fps = report["fps"]
    if (
        not (0 < fps <= 1000)
        or report.get("start_frame", 0)
        or report["clip"] != folder.name
        or report.get("mode") != "live"
        or not report.get("realtime")
        or not report.get("continuous")
        or report.get("visual_memory") is not False
        or report.get("room_labels")
        or report.get("learned_phrases")
        or report.get("provisional_phrases")
        or not report["rows"]
        or {p.name for p in folder.glob("[0-9]*.png")}
        != {f"{i}.png" for i in range(len(report["rows"]))}
    ):
        raise ValueError("Expected a complete live recording without prior names")
    gallery = InspectionGallery(paired=paired)
    for index, row in enumerate(report["rows"]):
        sidecar = folder / f"detail-{index}.png"
        high = read(sidecar) if detail and sidecar.is_file() else None
        gallery.observe(
            index / fps, read(folder / f"{index}.png"), row["tracks"], detail=high
        )
    return gallery.take(), gallery.stats


def enroll(root, reports, batch, encoder, *, detail=True, paired=False):
    summary = []
    for file in sorted(reports.glob("*.json")):
        folder = root / file.stem
        report = json.loads(file.read_text())
        source = report["camera"]
        if not folder.name.startswith(source + "-"):
            raise ValueError("Mismatched enrollment source")
        evidence, stats = collect(folder, report, detail=detail, paired=paired)
        before = len(batch.views)
        nominate(evidence, source, encoder, batch)
        staged = len(batch.views) - before
        summary.append(
            dict(
                clip=file.stem,
                selected=len(evidence),
                staged=staged,
                skipped=len(evidence) - staged,
                detail_selected=sum(r.detail for r in evidence.values()),
                **stats,
            )
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--label-reader",
        type=Path,
        help="Local OCR executable for paired exposures only",
    )
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Require two consistent detail exposures per nomination",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--independent-views",
        action="store_true",
        help="Require the same name from two independent local VLM calls per pair",
    )
    mode.add_argument(
        "--specific-type",
        action="store_true",
        help="Nominate the depicted subject or functional subtype from paired views",
    )
    args = parser.parse_args()
    if args.label_reader:
        if (
            not args.paired
            or args.independent_views
            or args.specific_type
            or args.python
            or args.model
        ):
            parser.error("Use --label-reader only with --paired and no VLM options")
        from pipeline.training.printed_labels import PrintedLabelBatch

        session = PrintedLabelBatch(args.database, reader=args.label_reader)
    else:
        if args.specific_type and not args.paired:
            parser.error("--specific-type requires --paired")
        if not args.python or not args.model:
            parser.error("Supply --python and --model for local captioning")
        if args.independent_views and not args.paired:
            parser.error("--independent-views requires --paired")
        session = CaptionBatch(
            args.database,
            python=args.python,
            model=args.model,
            paired=args.paired,
            independent_views=args.independent_views,
            specific_type=args.specific_type,
        )
    if args.paired and args.native_only:
        parser.error("--paired requires detail exposures")
    if args.database.exists():
        parser.error(
            "Use a new output file to keep enrollment separate from evaluation"
        )
    if not args.frames.is_dir() or not any(args.reports.glob("*.json")):
        parser.error("Expected recordings and tracking reports")
    from pipeline.training.fast_embedding import FastEmbedding

    cv2.setNumThreads(1)
    # Create an empty snapshot even if all of the views abstain.
    VocabularyDiscovery(args.database, source="initialization")
    encoder = FastEmbedding()
    try:
        with session as batch:
            summary = enroll(
                args.frames,
                args.reports,
                batch,
                encoder,
                detail=not args.native_only,
                paired=args.paired,
            )
            print(json.dumps(summary), flush=True)
        print(json.dumps({"nominations": batch.saved}))
    finally:
        encoder.close()
