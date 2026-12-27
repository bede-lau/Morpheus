"""Independent local OWLv2 detection on RGB crops from depth proposals."""
from hashlib import sha256
import os

import numpy as np

from .semantic_model import DEFAULT_PATH, GENERIC, ModelUnavailable, _InferenceCache, _cached_model, _image_key

MODEL = "google/owlv2-base-patch16-ensemble"
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
PATH = DEFAULT_PATH.with_name("owlv2")
SIZE = 384
TEXT_TOKENS = 16
MIN_SCORE = .003
MIN_MARGIN = .001
MIN_SUPPORT_SCORE = .001
MIN_SUPPORT_MARGIN = .0002
STRONG_SCORE = .02
STRONG_MARGIN = .003


class Owlv2:
    def __init__(self):
        self._cache = _InferenceCache()
        if not (PATH / "model.safetensors").is_file():
            raise ModelUnavailable(f"OWLv2 confirmer weights are missing from {PATH}. Run prepare_vision.py.")
        try:
            import torch
            from PIL import Image
            from transformers import AutoTokenizer, Owlv2ForObjectDetection, Owlv2ImageProcessor
            self.device = os.environ.get("MORPHEUS_SIGLIP_DEVICE", "cpu")
            if self.device not in ("cpu", "mps"):
                raise ValueError("Expected CPU or MPS")
            torch.set_num_threads(min(torch.get_num_threads(),2))
            self.torch,self.image = torch,Image
            self.model = Owlv2ForObjectDetection.from_pretrained(
                PATH,local_files_only=True,use_safetensors=True).to(self.device).eval()
            self.processor = Owlv2ImageProcessor.from_pretrained(PATH,local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(PATH,local_files_only=True)
        except (ImportError,OSError,RuntimeError,ValueError) as exc:
            raise ModelUnavailable(f"Could not load local OWLv2 confirmer from {PATH}.") from exc

    def text(self, phrases):
        phrases = tuple(phrases)
        return self._cache.get(("text",sha256(repr(phrases).encode("utf-8","surrogatepass")).digest()),
                               lambda:self._text(phrases))

    def _text(self, phrases):
        inputs = self.tokenizer(phrases,padding="max_length",max_length=TEXT_TOKENS,truncation=True,
                                return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            return self.model.owlv2.get_text_features(**inputs)

    def fits_phrase(self, phrase):
        prompts = (phrase,f"a photo of the {phrase}")
        return all(len(ids)<=TEXT_TOKENS for ids in self.tokenizer(prompts,truncation=False)["input_ids"])

    def images(self, batch):
        return self._cache.get(("images",_image_key(batch)),lambda:self._images(batch))

    def _images(self, batch):
        images = [np.asarray(self.image.frombytes("RGB",shape,pixels).resize(
            (SIZE,SIZE),self.image.Resampling.BICUBIC)) for shape,pixels in batch]
        data = np.asarray(images,dtype=np.float32)*self.processor.rescale_factor
        data -= np.asarray(self.processor.image_mean,dtype=np.float32)
        data /= np.asarray(self.processor.image_std,dtype=np.float32)
        data = self.torch.from_numpy(data).permute(0,3,1,2).to(self.device)
        with self.torch.inference_mode():
            features,_ = self.model.image_embedder(data,interpolate_pos_encoding=True)
            patches = features.flatten(1,2)
            boxes = self.model.box_predictor(patches,features,interpolate_pos_encoding=True)
            # Exclude detections confined to the edges of the padded crop.
            centered = ((boxes[...,:2]-.5).abs()<.28).all(dim=-1)
            return patches,centered

    def evidence(self, crops, query):
        batch = tuple(((rgb.shape[1],rgb.shape[0]),rgb.tobytes()) for rgb in crops)
        key = ("evidence",_image_key(batch),tuple((rgb.shape,rgb.dtype.str) for rgb in crops),
               sha256(query.encode("utf-8","surrogatepass")).digest())
        return self._cache.get(key,lambda:self._evidence(batch,query))

    def _evidence(self, batch, query):
        patches,centered = self.images(batch)
        with self.torch.inference_mode():
            vectors = self.text((query, f"a photo of the {query}"))
            generic = self.text(GENERIC)
            logits,_ = self.model.class_predictor(patches,vectors)
            negatives,_ = self.model.class_predictor(patches,generic)
            target = logits.mean(dim=-1)
            contrast = target-negatives.amax(dim=-1)
            return tuple(np.asarray(v.masked_fill(~centered,-self.torch.inf).amax(dim=-1).float().cpu(),dtype=float)
                         for v in (target,target+.5*contrast))

    def score(self,crops,query):
        _,logits = self.evidence(crops,query)
        scores = np.exp(-np.logaddexp(0.,-logits))
        scores.setflags(write=False)
        return scores

    def scores_for_queries(self,crop,queries):
        batch = (((crop.shape[1],crop.shape[0]),crop.tobytes()),)
        queries = tuple(queries)
        key = ("paired",_image_key(batch),crop.shape,crop.dtype.str,
               sha256(repr(queries).encode("utf-8","surrogatepass")).digest())
        values = self._cache.get(key,lambda:self._paired_logits(batch,queries))
        scores = np.exp(-np.logaddexp(0.,-values))
        scores.setflags(write=False)
        return scores

    def _paired_logits(self,batch,queries):
        patches,centered = self.images(batch)
        with self.torch.inference_mode():
            vectors = self.text(tuple(p for q in queries for p in (q,f"a photo of the {q}")))
            logits,_ = self.model.class_predictor(patches,vectors)
            negatives,_ = self.model.class_predictor(patches,self.text(GENERIC))
            target = logits.reshape(*logits.shape[:-1],len(queries),2).mean(dim=-1)
            contrast = target-negatives.amax(dim=-1,keepdim=True)
            pooled = (target+.5*contrast).masked_fill(~centered[...,None],-self.torch.inf)
            values = np.asarray(pooled.amax(dim=1)[0].float().cpu(),dtype=float)
        return values

    def clear(self):
        self._cache.clear()


@_cached_model
def _load(device):
    return Owlv2()


def load():
    return _load(os.environ.get("MORPHEUS_SIGLIP_DEVICE", "cpu"))
