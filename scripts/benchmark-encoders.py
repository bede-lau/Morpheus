"""Offline visual example retrieval on the kitchen RGB-D archives. No network calls."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.training.vision import decode_color, foreground, layout, locate_box
from pipeline.training.vision_match import Appearance, Example, EXAMPLE_LABEL, foreground_colors

ASSETS = ROOT / ".morpheus/assets"
VIEWS = ROOT / ".morpheus/training/browser/vision"
SIGLINO_HASH = "a9b6964dafac0c321a1e7799cb2f02fc64c65dc2a5fa02118b2b14b60589cde7"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def regions(path):
    """Require exactly one detected surface. Fail visibly rather than skip difficult images."""
    plane = layout()["plane"]
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        for i, ((robot, name, view, pose), depth) in enumerate(zip(meta["views"], data["depth"], strict=True)):
            color = decode_color(data[f"jpeg{i}"].tobytes())
            parts = foreground(pose, plane, depth).components()
            if len(parts) != 1 or not parts[0].bounds() or locate_box(parts[0].bounds(), parts[0]) is None:
                raise ValueError(f"Expected one localized object in {path}, frame {i}")
            part = parts[0]
            yield (robot, name, view), (color, part.bounds(), part.rows, part.cols, len(depth))


def crops(image, box, rows, cols, side):
    """Replicate CropMatcher.encode framing and project the foreground onto patch cells."""
    x, y, w, h = box
    u, v = (x+w/2)*image.width, (y+h/2)*image.height
    mask = np.zeros((side, side), np.uint8)
    mask[rows, cols] = 255
    mask = Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)
    views, masks = [], []
    for factor in (1.25, 1.75, 2.5):
        width = int(np.ceil(max(w, h)*image.width*factor))
        l, t = round(u-width/2), round(v-width/2)
        bounds = l, t, l+width, t+width
        crop = image.crop(bounds).resize((224,224), Image.Resampling.BILINEAR)
        views.append(np.asarray(crop, np.float32)/127.5-1)
        cover = np.asarray(mask.crop(bounds).resize((14,14), Image.Resampling.BOX))
        masks.append((cover >= 64).ravel())
    if not all(m.any() for m in masks):
        raise ValueError("Missing foreground patches")
    return torch.from_numpy(np.stack(views)).permute(0,3,1,2), masks


class SigLino70:
    """Fixed 224px still-image inference for one pinned dense checkpoint.

    No dynamically imported model code. All 196 patches are valid. Time is zero
    so only spatial RoPE rotates. One extra softmax entry per head implements
    the learned attention sink without FlexAttention or a CUDA dependency.
    """
    def __init__(self, path):
        from safetensors.torch import load_file
        if digest(path) != SIGLINO_HASH:
            raise ValueError("Unexpected SigLino-70M checkpoint")
        self.weights = load_file(str(path))
        axis = torch.linspace(-1, 1, 14)
        positions = torch.cartesian_prod(axis, axis)
        theta = torch.einsum("sp,hfp->shf", positions, self.weights["freqs_cis_golden"])
        self.rotation = torch.polar(torch.ones_like(theta), theta)

    def rotate(self, x):
        x = F.rms_norm(x, (64,))
        spatial = torch.view_as_complex(x[:,5:,:,32:].reshape(len(x),196,8,16,2))
        x[:,5:,:,32:] = torch.view_as_real(spatial*self.rotation).flatten(-2)
        return x.transpose(1,2)

    def __call__(self, images):
        weights = self.weights
        patches = images.permute(0,2,3,1).reshape(-1,14,16,14,16,3)
        tokens = patches.permute(0,1,3,2,4,5).reshape(-1,196,768)
        prefix = torch.cat((weights["cls_token"], weights["storage_tokens"]), dim=1)
        x = torch.cat((prefix.expand(len(images),-1,-1), F.linear(tokens, weights["img_projector.weight"])), dim=1)
        for layer in range(12):
            base = f"layers.{layer}."
            attn = base+"attention."
            norm = F.rms_norm(x, (512,))
            q, k, v = (F.linear(norm, weights[attn+"w"+name+".weight"]).reshape(len(x),201,8,64)
                       for name in "qkv")
            scores = (self.rotate(q) @ self.rotate(k).transpose(-2,-1)) / 8
            sink = weights[attn+"sinks"].view(1,8,1,1).expand(len(x),8,201,1)
            probs = torch.cat((scores,sink), dim=-1).softmax(-1)[...,:-1]
            out = (probs @ v.transpose(1,2)).transpose(1,2).reshape_as(x)
            x = x + F.linear(out, weights[attn+"wo.weight"])
            norm = F.rms_norm(x, (512,))
            w1, w2, w3 = (weights[base+f"feed_forward.w{i}.weight"] for i in (1,2,3))
            x = x + F.linear(F.silu(F.linear(norm,w1))*F.linear(norm,w3),w2)
        return F.rms_norm(x[:,5:], (512,), weights["norm.weight"], eps=1e-5)


def encoder(name, path):
    if name == "siglino70":
        return SigLino70(path)
    if name == "dinov3s":
        from transformers import DINOv3ViTModel
        model = DINOv3ViTModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
        mean = torch.tensor([.485,.456,.406]).view(1,3,1,1)
        std = torch.tensor([.229,.224,.225]).view(1,3,1,1)
        return lambda images: model(((images+1)/2-mean)/std).last_hidden_state[:,-196:]
    from transformers import SiglipVisionModel
    model = SiglipVisionModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
    if name == "siglip-pooled":
        return lambda images: model(images).pooler_output[:,None]
    return lambda images: model(images).last_hidden_state


def embeddings(forward, sample, pooled):
    pixels, masks = crops(*sample)
    features = F.normalize(forward(pixels).float(), dim=-1).numpy()
    if not np.isfinite(features).all() or features.shape[:2] != (3, 1 if pooled else 196):
        raise ValueError("Invalid feature tensor")
    return tuple(v if pooled else v[mask] for v, mask in zip(features, masks, strict=True))


def similarity(a, b):
    """Median of symmetric mean best-match cosine across zoom levels."""
    scores = []
    for x, y in zip(a,b,strict=True):
        if not len(x) or not len(y):
            raise ValueError("Empty descriptor set")
        matrix = x @ y.T
        scores.append(.5*(matrix.max(axis=0).mean()+matrix.max(axis=1).mean()))
    if not scores or not np.isfinite(scores).all():
        raise ValueError("Invalid match scores")
    return float(np.median(scores))


def rank(scores):
    if len(scores) < 2 or not np.isfinite(list(scores.values())).all():
        raise ValueError("Need at least two finite scores")
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    margin = scores[first]-scores[second]
    return (first if margin > 1e-6 else None), margin


@torch.inference_mode()
def evaluate(name, forward, samples):
    pooled = name == "siglip-pooled"
    refs = defaultdict(dict)
    examples = {}
    for (robot,label,view), sample in samples:
        if view != "reference":
            continue
        if label in refs[robot]:
            raise ValueError("Duplicate example")
        refs[robot][label] = feats = embeddings(forward,sample,pooled)
        if pooled:
            image,_,rows,cols,side = sample
            examples[robot,label] = Example(Appearance(np.vstack(feats), *foreground_colors(image,rows,cols,side)))
    results = []
    for (robot,label,view), sample in samples:
        if view == "reference":
            continue
        if label not in refs[robot]:
            raise ValueError("Missing example")
        start = perf_counter()
        query = embeddings(forward, sample, pooled)
        scores = {k:similarity(query,v) for k,v in refs[robot].items()}
        prediction, margin = rank(scores)
        ms = 1000*(perf_counter()-start)
        row = dict(robot=robot, label=label, view=view, prediction=prediction, margin=margin, ms=ms)
        if pooled:
            image,_,rows,cols,side = sample
            obs = Appearance(np.vstack(query), *foreground_colors(image,rows,cols,side))
            row["accepted"] = [k for k in scores if examples[robot,k].identify(obs)[0] == EXAMPLE_LABEL]
        results.append(row)
    if not results:
        raise ValueError("No test images")
    summary = dict(queries=len(results), correct=sum(r["label"] == r["prediction"] for r in results),
                   p95Ms=float(np.percentile([r["ms"] for r in results],95)),
                   above1s=sum(r["ms"]>1000 for r in results))
    if pooled:
        summary.update(acceptedTrue=sum(r["label"] in r["accepted"] for r in results),
                       acceptedFalse=sum(len(set(r["accepted"])-{r["label"]}) for r in results))
    return dict(summary=summary, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, nargs="+", default=[VIEWS/"sweep.npz", VIEWS/"sweep-variants.npz"])
    parser.add_argument("--out", type=Path, default=VIEWS/"encoder-benchmark.json")
    parser.add_argument("--siglino", type=Path, default=ASSETS/"siglino-70M.safetensors")
    parser.add_argument("--dinov3", type=Path, default=ASSETS/"dinov3s")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = dict(torch=torch.__version__, device="cpu", threads=2, archives={}, skipped=[])
    sets = {}
    for path in args.archives:
        if path.name in sets:
            parser.error("Archive basenames must differ")
        sets[path.name] = list(regions(path))
        report["archives"][path.name] = dict(sha256=digest(path), models={})
    for name, path in (("siglip-pooled", ASSETS/"siglip2"),("siglip-patch", ASSETS/"siglip2"),
                       ("siglino70",args.siglino),("dinov3s",args.dinov3)):
        if name in ("siglino70","dinov3s") and not path.exists():
            report["skipped"].append(name)
            print("Missing local weights",name,flush=True)
            continue
        forward = encoder(name, path)
        for archive, samples in sets.items():
            run = evaluate(name,forward,samples)
            print(name,archive,run["summary"],flush=True)
            report["archives"][archive]["models"][name] = run
        del forward
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
