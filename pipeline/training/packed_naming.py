"""Shared SigLIP 2 screening for crowded keyframes, followed by isolated checks."""

import cv2
import numpy as np


def _pack(crops):
    """Arrange quadrants in reading order. Neutral padding never creates a vote."""
    pixels = np.full(((len(crops) + 3) // 4, 224, 224, 3), 128, np.uint8)
    for i, crop in enumerate(crops):
        x, y = (i % 2) * 112, ((i // 2) % 2) * 112
        pixels[i // 4, y : y + 112, x : x + 112] = cv2.resize(crop, (112, 112))
    return pixels


def _regions(encoder, crops):
    """Pool each quadrant's 7x7 patch tokens through the frozen attention head.

    Context crosses quadrant borders inside the transformer. Only use these
    scores to schedule individual reads, never to publish names directly.
    """
    torch = encoder.torch
    pixels = _pack(crops)
    with encoder._lock, torch.inference_mode():
        model = encoder._prepare()
        vision = getattr(model, "vision_model", model)
        if vision.config.image_size != 224 or vision.config.patch_size != 16:
            raise ValueError("Expected the local 224 px SigLIP 2 B/16 vision tower")
        inputs = (
            torch.from_numpy(pixels)
            .permute(0, 3, 1, 2)
            .float()
            .div_(127.5)
            .sub_(1.0)
            .contiguous()
        )
        outputs = []
        for batch in inputs.split(8):
            encoder.network_calls += 1
            grid = vision(
                batch.to(device=encoder.device, dtype=encoder.dtype)
            ).last_hidden_state
            tiles = (
                grid.reshape(len(batch), 2, 7, 2, 7, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(len(batch) * 4, 49, -1)
            )
            outputs.append(vision.head(tiles))
        vectors = (
            torch.nn.functional.normalize(torch.cat(outputs).float(), dim=-1)
            .cpu()
            .numpy()
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid pooled region features")
    return vectors[: len(crops)]


def shortlist(bank, rgb, rows, pending):
    """Prioritize full reads. A packed score can never count as a naming vote."""
    verify = [r for r in rows if r["id"] in pending]
    fresh = [r for r in rows if r["id"] not in pending]
    for start in range(0, len(fresh), 32):
        group = fresh[start : start + 32]
        crops = [rgb[y:v, x:u] for x, y, u, v in (r["box"] for r in group)]
        vectors = _regions(bank.encoder, crops)
        for row, feature in zip(group, vectors, strict=True):
            row["scored"] = True
            vote = bank.assess(feature)
            if vote["similarity"] >= 0.11 and vote["margin"] >= 0.01:
                verify.append(row)
    return verify
