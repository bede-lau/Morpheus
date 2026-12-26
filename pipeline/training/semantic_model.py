"""Offline SigLIP2 scoring for RGB crops; no simulator inputs."""
from collections import OrderedDict
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import re
from threading import RLock

import numpy as np

REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MODEL = "google/siglip2-base-patch16-224"
EMBEDDING_SIZE = 768
TEXT_TOKENS = 64
MAX_SOFT_COMPETITION_PENALTY = 2.
DEFAULT_PATH = Path(__file__).resolve().parents[2] / ".morpheus/assets/siglip2"
TEMPLATES = ("a photo of a {}.","a close-up photo of a {}.",
             "the {} on a kitchen counter.","a small {} on a tabletop.")
GENERIC = ("object","unrecognizable item","piece of food","household item","container",
           "toy","tool","piece of material","countertop","part of a robot")
ALTERNATIVES = (
    "bag","basket","book","bottle","bowl","box","brush","cable","calculator","camera",
    "can","candle","carton","cloth","comb","cup","dish","figurine","food packet",
    "fork","fruit","glass","glove","hat","jar","key","knife","lid","mug","notebook",
    "pan","paper","pen","phone","plant","plate","pot","remote control","rock",
    "shoe","soap","spoon","stapler","towel","tray","tube","utensil","vegetable","wallet",
)
INFERENCE_CACHE_ENTRIES = 256
INFERENCE_CACHE_BYTES = 64 * 1024 * 1024


def _copy_output(value):
    if isinstance(value,tuple):
        return tuple(_copy_output(item) for item in value)
    if isinstance(value,np.ndarray):
        copy = value.copy()
        copy.setflags(write=False)
        return copy
    return value.detach().clone()


def _output_bytes(value):
    if isinstance(value,tuple):
        return sum(map(_output_bytes,value))
    return value.nbytes if isinstance(value,np.ndarray) else value.numel()*value.element_size()


def _image_key(batch):
    return tuple((shape,sha256(raw).digest()) for shape,raw in batch)


class _InferenceCache:
    def __init__(self, max_entries=INFERENCE_CACHE_ENTRIES, max_bytes=INFERENCE_CACHE_BYTES):
        self.max_entries,self.max_bytes = max_entries,max_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = RLock()

    def get(self,key,compute):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return _copy_output(self.entries[key][0])
            value = compute()
            size = _output_bytes(value)
            if size<=self.max_bytes and self.max_entries>0:
                while (len(self.entries)>=self.max_entries or self.bytes+size>self.max_bytes):
                    _,(_,old_size) = self.entries.popitem(last=False)
                    self.bytes -= old_size
                self.entries[key] = _copy_output(value),size
                self.bytes += size
            return _copy_output(value)

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.bytes = 0


def _cached_model(factory):
    lock = RLock()
    current = None

    def clear():
        nonlocal current
        with lock:
            if current is not None:
                current[1].clear()
                current = None

    @wraps(factory)
    def load(*key):
        nonlocal current
        with lock:
            if current is None or current[0]!=key:
                model = factory(*key)
                clear()
                current = key,model
            return current[1]

    load.cache_clear = clear
    return load


class ModelUnavailable(RuntimeError):
    pass


class Siglip:
    def __init__(self, path):
        self._cache = _InferenceCache()
        if not (path / "model.safetensors").is_file():
            raise ModelUnavailable("SigLIP2 weights are missing from "+str(path))
        try:
            import torch
            from PIL import Image
            from transformers import AutoTokenizer, SiglipImageProcessor, SiglipModel
            device = os.environ.get("MORPHEUS_SIGLIP_DEVICE", "cpu")
            if device not in ("cpu", "mps"):
                raise ValueError("Expected CPU or MPS")
            torch.set_num_threads(min(torch.get_num_threads(), 2))
            self.model = SiglipModel.from_pretrained(
                path, local_files_only=True, use_safetensors=True).to(device).eval()
            self.processor = SiglipImageProcessor.from_pretrained(path, local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.device, self.torch, self.image = device, torch, Image
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ModelUnavailable("Could not load local SigLIP2 from "+str(path)) from exc

    def text(self, labels):
        labels = tuple(labels)
        return self._cache.get(("text",sha256(repr(labels).encode("utf-8","surrogatepass")).digest()),
                               lambda:self._text(labels))

    def _text(self, labels):
        words = [template.format(label) for label in labels for template in TEMPLATES]
        inputs = self.tokenizer(list(words), padding="max_length", max_length=TEXT_TOKENS,
                                truncation=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_text_features(**inputs)
            return self.torch.nn.functional.normalize(features, dim=-1)

    def describe(self, label, templates):
        """One text vector for a name: the mean over the given prompts."""
        return self._cache.get(("describe",label,templates),lambda:self._describe((label,),templates)[0])

    def _describe(self, labels, templates):
        words = [template.format(label) for label in labels for template in templates]
        inputs = self.tokenizer(words, padding="max_length", max_length=TEXT_TOKENS,
                                truncation=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            features = self.torch.nn.functional.normalize(self.model.get_text_features(**inputs), dim=-1)
        pooled = features.reshape(len(labels),len(templates),-1).mean(dim=1)
        return np.asarray(pooled.float().cpu(),dtype=float)

    def fits_phrase(self, phrase):
        prompts = [template.format(phrase) for template in TEMPLATES]
        return all(len(ids)<=TEXT_TOKENS for ids in self.tokenizer(prompts,truncation=False)["input_ids"])

    def images(self, batch):
        return self._cache.get(("images",_image_key(batch)),lambda:self._images(batch))

    def _images(self, batch):
        images = [self.image.frombytes("RGB",size,raw) for size,raw in batch]
        pixels = self.processor(images, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_image_features(pixel_values=pixels)
            return self.torch.nn.functional.normalize(features, dim=-1)

    def evidence(self, crops, query):
        words = set(re.findall(r"\w+",query.casefold()))
        labels = (*GENERIC,*ALTERNATIVES)
        active = [i for i,label in enumerate(labels) if not set(label.split())<=words]
        features = self.images(tuple(((rgb.shape[1],rgb.shape[0]),rgb.tobytes()) for rgb in crops))
        text = self.torch.cat((self.text((query,)),self.text(labels)))
        with self.torch.inference_mode():
            logits = features @ text.T * self.model.logit_scale.exp() + self.model.logit_bias
            pooled = logits.reshape(len(crops),1+len(labels),len(TEMPLATES)).mean(dim=-1)
            target = pooled[:,0]
            background = [i+1 for i in active if i<len(GENERIC)]
            alternatives = [i+1 for i in active if i>=len(GENERIC)]
            contrast = target-pooled[:,background].amax(dim=-1) if background else target
            margin = target-pooled[:,alternatives].amax(dim=-1) if alternatives else target
            return tuple(np.asarray(v.float().cpu(),dtype=float) for v in (target+.35*contrast,margin))

    def score(self, crops, query):
        baseline,margin = self.evidence(crops,query)
        logits = baseline+np.clip(margin,-MAX_SOFT_COMPETITION_PENALTY,0.)+2.*np.minimum(margin+3.75,0.)
        return np.exp(-np.logaddexp(0.,-logits))

    def embed(self,crops):
        features = self.images(tuple(((rgb.shape[1],rgb.shape[0]),rgb.tobytes()) for rgb in crops))
        return _copy_output(np.asarray(features.float().cpu(),dtype=float))

    def clear(self):
        self._cache.clear()


@_cached_model
def _load(path, device):
    return Siglip(path)


def load():
    path = Path(os.environ.get("MORPHEUS_SIGLIP_DIR", DEFAULT_PATH)).expanduser().resolve()
    return _load(path, os.environ.get("MORPHEUS_SIGLIP_DEVICE", "cpu"))
