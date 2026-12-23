"""Classify anonymous depth proposals using only the registered front image."""
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np

from .vision_match import CropMatcher


PEOPLE = ("a person walking.", "a pair of legs wearing shoes and trousers.",
          "a standing human.", "a person seen from below.")
OTHER = ("a piece of furniture.", "a box on wheels.", "an inanimate object.",
         "a container.", "a suitcase.", "a basket.", "a cabinet.", "an empty room.")
ASSET = Path(__file__).resolve().parents[2] / ".morpheus/assets/siglip2"
log = logging.getLogger(__name__)


def proposals(rgb, front, reference, detections):
    """Return visible RGB crops and unpadded display boxes keyed by measurement."""
    from PIL import Image

    _, forward, left, height, raised = front
    distance, offset = reference
    xs, ys = left-offset, distance-forward
    rows, cols = np.where(raised & (height < 2.1))
    # Assign every front pixel at most once, including overlapping projections.
    best = np.full(rows.size, np.inf)
    owner = np.full(rows.size, -1)
    for i, (x, y, r, _) in enumerate(detections):
        dx, dy = xs[rows,cols]-x, ys[rows,cols]-y
        cost = dx*dx + dy*dy
        use = (abs(dx)<max(.25,r+.05)) & (abs(dy)<.32) & (cost<best)
        owner[use], best[use] = i, cost[use]
    for i, detection in enumerate(detections):
        rr, cc = rows[owner==i], cols[owner==i]
        if len(rr)<60:
            continue
        x, y = int(cc.min()), int(rr.min())
        w, h = int(np.ptp(cc))+1, int(np.ptp(rr))+1
        if min(w,h)<6:
            continue
        box = [x,y,w,h]
        # Desaturate the surroundings so a nearby walker cannot supply
        # evidence for another object. Keep the crop's partial-body context.
        masked = np.full_like(rgb,128)
        masked[rr,cc] = rgb[rr,cc]
        u, v = x+w/2, y+h/2
        a, b = max((w-1)*1.18,(h-1)*.63)/2, (h-1)*.56
        crop = Image.fromarray(masked).crop((int(u-a),int(v-b),int(u+a+1),int(v+b+1)))
        yield detection, box, crop.resize((224,224), Image.Resampling.BILINEAR)


class PersonDetector:
    def __init__(self, path):
        import torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        matcher = CropMatcher(path, self.device)
        tokens = matcher.tok(PEOPLE+OTHER, padding="max_length", max_length=64, return_tensors="pt")
        self.model = matcher.model
        with torch.inference_mode():
            features = self.model.get_text_features(**tokens.to(self.device))
            self.text = torch.nn.functional.normalize(features, dim=-1)
        # Compile the hot path before issuing the first timed sensor ticket.
        self.scores([np.zeros((224,224,3), dtype=np.uint8)]*2)

    def scores(self, crops):
        import torch
        # Fixed batch shape avoids compiling again when one object is occluded.
        batch = np.stack([*crops, *([crops[0]]*(2-len(crops)))]).astype(np.float32)
        pixels = torch.from_numpy(batch/127.5-1).permute(0,3,1,2)
        with torch.inference_mode():
            features = self.model.get_image_features(pixel_values=pixels.to(self.device,self.text.dtype))
            sims = (torch.nn.functional.normalize(features,dim=-1) @ self.text.T).float().cpu().numpy()
        gap = sims[:,:len(PEOPLE)].max(1)-sims[:,len(PEOPLE):].max(1)
        # Evidence scale for hysteresis, not a calibrated probability.
        return (1/(1+np.exp(-np.clip(50*gap,-30,30))))[:len(crops)].tolist()

    def detect(self, rgb, front, reference, detections):
        items = list(proposals(rgb,front,reference,detections))
        results = {}
        for i in range(0,len(items),2):
            batch = items[i:i+2]
            scores = self.scores([item[2] for item in batch])
            for (key,box,_), score in zip(batch,scores,strict=True):
                results[key] = (box,round(score,4) if np.isfinite(score) else None)
        return results


@lru_cache(maxsize=1)
def local_detector():
    try:
        if (ASSET/"model.safetensors").is_file():
            return PersonDetector(ASSET)
    except (ImportError, OSError, RuntimeError, ValueError):
        log.exception("Local person recognition unavailable. Using depth avoidance only.")
    return None
