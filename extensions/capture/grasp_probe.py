"""Offline GG-CNN diagnostic. No code or serialized model objects loaded from the archive."""

import hashlib
import io
import sys
import zipfile

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F


def probe(archive):
    with open(archive, "rb") as file:
        raw = file.read()
    if (
        hashlib.sha256(raw).hexdigest()
        != "465ef506f1fad68cf1ce461fbda3bbe0686ab9ed221e25db8e87b803c9527514"
    ):
        raise ValueError("Unexpected Cornell release archive.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        params = torch.load(
            io.BytesIO(z.read("ggcnn_weights_cornell/ggcnn_epoch_23_cornell_statedict.pt")),
            weights_only=True,
            map_location="cpu",
        )

    # Layer sequence from dougsm/ggcnn models/ggcnn.py, Cornell v0.1 weights.
    def predict(depth):
        x = torch.tensor(depth - depth.mean(), dtype=torch.float32)[None, None]
        for i, (stride, pad) in enumerate([(3, 3), (2, 2), (2, 1), (2, 1), (2, 2), (3, 3)]):
            name = "conv" + str(i + 1) if i < 3 else "convt" + str(i - 2)
            op = F.conv2d if i < 3 else F.conv_transpose2d
            x = F.relu(
                op(
                    x,
                    params[name + ".weight"],
                    params[name + ".bias"],
                    stride,
                    pad,
                    **({} if i < 3 else {"output_padding": 1}),
                )
            )
        score = F.conv2d(x, params["pos_output.weight"], params["pos_output.bias"])[0, 0].numpy()
        return np.unravel_index(gaussian_filter(score, 2).argmax(), score.shape)

    y, x = np.indices((300, 300))
    rng = np.random.default_rng(19)
    torch.set_num_threads(2)
    starts = rng.integers(65, 235, (20, 2))
    for noise in (0, 0.005, 0.02):
        errors = []
        for u, v in starts:
            depth = (
                0.6 - 0.036 * ((abs(x - u) < 18) & (abs(y - v) < 18)) + rng.normal(0, noise, x.shape)
            )
            j, i = predict(depth)
            errors.append(np.hypot(i - u, j - v))
        print(
            f"Noise {noise * 1000:.0f} mm, peak within 18 mm of centre {sum(e < 18 for e in errors)}/20, median {np.median(errors):.1f} mm"
        )


if __name__ == "__main__":
    probe(sys.argv[1])
