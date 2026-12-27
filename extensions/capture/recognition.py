"""Local multi-view guesses. Labels never determine physical size or clearance."""

import numpy as np

from pipeline.training.prepare import ASSETS

NAMES = [
    "chair",
    "sofa",
    "countertop",
    "table",
    "cabinet",
    "refrigerator",
    "sink",
    "bed",
    "door",
    "wall",
    "box",
    "shelf",
    "plant",
    "stool",
    "fruit bowl",
    "bowl",
    "mug",
    "plate",
    "fruit",
    "bottle",
    "kettle",
    "jar",
    "pan",
    "vase",
    "faucet",
    "kitchen utensil",
    "fruit basket",
    "orange",
    "ceramic dish",
    "kitchen sponge",
    "cooking pot",
]


def crops(points, colors):
    from scipy.ndimage import gaussian_filter

    for angle, elevation in ((0.58, 0.55), (2.15, 0.85), (3.72, 1.25)):
        c, s = np.cos(angle), np.sin(angle)
        a, b = np.sin(elevation), np.cos(elevation)
        p = points @ np.array([[c, -a * s, b * s], [s, a * c, -b * c], [0, -b, -a]])
        uv = np.rint(
            (p[:, :2] - p[:, :2].mean(0)) * 165 / max(0.001, np.ptp(p[:, :2], axis=0).max()) + 112
        ).astype(int)
        i, j = uv.clip(0, 223).T
        # Soft visibility and normalised colour interpolation reduce holes in
        # sparse crops. These views are for recognition only.
        depth = p[:, 2]
        weight = np.exp((depth.max() - depth) * 4 / max(0.001, np.ptp(depth)))
        channels = np.zeros((224, 224, 4))
        np.add.at(channels, (j, i), np.column_stack((colors, np.ones(len(colors)))) * weight[:, None])
        smooth = gaussian_filter(channels, (4, 4, 0))
        density = smooth[:, :, 3:]
        image = np.where(density > 0.006, smooth[:, :, :3] / np.maximum(density, 1e-7), 205.0)
        yield np.clip(image, 0, 255).astype("uint8")


def annotate(objects, points, rgb):
    model = ASSETS / "siglip2"
    if not (model / "model.safetensors").exists():
        return "geometry only • install SigLIP 2 to suggest labels"
    import torch

    from pipeline.training.vision_match import CropMatcher

    torch.set_num_threads(3)
    matcher = CropMatcher(model, "cpu")
    tokens = matcher.tok(
        ["a photo of a " + n + "." for n in NAMES],
        padding="max_length",
        max_length=64,
        return_tensors="pt",
    )
    with torch.inference_mode():
        text = torch.nn.functional.normalize(matcher.model.get_text_features(**tokens), dim=-1)
        for o in objects[1:17]:
            local = points - o["position"]
            mask = (abs(local) <= np.array(o["size"]) * 0.54).all(1)
            if mask.sum() < 100:
                continue
            views = np.stack(list(crops(local[mask], rgb[mask])))
            pixels = torch.tensor(views, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
            features = torch.nn.functional.normalize(
                matcher.model.get_image_features(pixel_values=pixels), dim=-1
            )
            scores = features @ text.T
            if o["role"] == "surface-item":
                scores[:, :14] = -1
            idx = int(scores.mean(0).argmax())
            votes = int((scores.argmax(1) == idx).sum())
            o.update(suggestion=NAMES[idx], votes=votes)
            margin = float(scores.mean(0).topk(2).values.diff().abs().item())
            o["similarityMargin"] = round(margin, 5)
            if votes >= 2 and margin > 0.008:
                o["label"] = NAMES[idx].capitalize() + "?"
    return "SigLIP 2 · up to 16 regions · ? means a suggested label"
