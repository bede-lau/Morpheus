"""Open-vocabulary matching of a compact RGB-D proposal using local SigLIP 2."""
from dataclasses import dataclass
import numpy as np

# Contrastive alternatives help reject requests for an absent item. The first
# prompt is always supplied by the user. Never read a prop file or scene name.
ALTERNATIVES = (
    "water bottle", "avocado", "lantern", "shoe", "ball", "cup", "cardboard box",
    "apple", "lamp post", "wallet", "remote control", "book", "phone", "bowl",
    "hat", "bag", "pillow", "backpack", "slipper", "chair", "banana", "teddy bear",
    "glass", "camera", "toy truck", "truck", "car", "toy boat", "toy train", "toy bus",
)


@dataclass
class Match:
    label: str
    logit: float
    gap: float
    votes: int
    feature: np.ndarray


def strong_match(logit, gap, votes):
    return votes >= 2 and logit >= -4.0 and gap >= .60


def consensus(labels, logits, features):
    """Abstain on close alternatives, inconsistent scales, or weak absolute evidence."""
    if not np.isfinite(logits).all() or not np.isfinite(features).all():
        return None
    means = logits.mean(axis=0)
    best, second = np.argsort(-means)[:2]
    votes = int((logits.argmax(axis=1)==best).sum())
    gap = float(means[best]-means[second])
    # Retain marginal evidence only for continuity checks on an already
    # locked track. It cannot initialize a track or move its destination.
    if votes < 2 or means[best] < -5.25 or gap < .15:
        return None
    feature = features.mean(axis=0)
    norm = np.linalg.norm(feature)
    if norm < 1e-6:
        return None
    return Match(labels[best],float(means[best]),gap,votes,feature/norm)


EXAMPLE_LABEL = "Selected object"
SECOND_EXAMPLE_LABEL = "Second selected object"
EXAMPLE_LABELS = (EXAMPLE_LABEL, SECOND_EXAMPLE_LABEL)
AMBIGUOUS_EXAMPLE = "Matches both selected objects"
OTHER_LABEL = "Other object"
EXAMPLE_SHAPE_MIN = .78
EXAMPLE_STRONG_SHAPE = .85
TEACHING_SIMILAR_SHAPE = .83
# 80th, 90th and 98th percentiles of measured height above the floor, in metres.
TEACHING_HEIGHT_TOLERANCE = (.025, .020, .010)


def appearance_matches(scores):
    similarity, color, chroma = scores
    return (similarity >= EXAMPLE_SHAPE_MIN and color >= .55) or (
        similarity >= EXAMPLE_STRONG_SHAPE and chroma >= .65)


@dataclass(frozen=True)
class Appearance:
    views: np.ndarray
    colors: np.ndarray
    chroma: np.ndarray | None = None
    usable: bool = True
    depth_heights: tuple[float,float,float] | None = None

    @property
    def feature(self):
        pooled=self.views.mean(axis=0)
        return pooled/max(float(np.linalg.norm(pooled)),1e-8)

    def compare(self,other):
        # Agreement at multiple zoom levels guards against a shared background.
        similarity=float(np.median(np.sum(self.views*other.views,axis=1)))
        color=float(self.colors@other.colors)
        chroma=(float(self.chroma@other.chroma)
                if self.chroma is not None and other.chroma is not None else 0.)
        return similarity,color,chroma


@dataclass(frozen=True)
class Example:
    reference: Appearance | None = None
    alternate: Appearance | None = None
    recovery: Appearance | None = None

    def accepts_angle(self, sample):
        return (self.reference is not None and self.alternate is None and self.reference.usable
                and sample.usable and self.reference.compare(sample)[0] >= .78)

    def with_angle(self, sample):
        """Only a confirmed image of a visually related object can extend a run."""
        if not self.accepts_angle(sample):
            raise ValueError("Choose another clear angle of the same object.")
        return Example(self.reference, sample)

    def supports_recovery(self, last, sample):
        """A review candidate needs both enrollment and recent-track evidence."""
        if last is None or not last.usable or not sample.usable:
            return False
        if not appearance_matches(last.compare(sample)) or last.feature@sample.feature < .80:
            return False
        for reference in (self.reference,self.alternate):
            if reference is not None and reference.usable:
                shape,color,chroma = reference.compare(sample)
                if shape >= .74 and (color >= .55 or chroma >= .65):
                    return True
        return False

    def with_recovery(self, sample):
        return Example(self.reference,self.alternate,sample)

    def may_be_same_object(self, sample, recent):
        """Reserve an earlier lesson on strong shape or joint RGB and depth evidence."""
        if not sample.usable or self.identify(sample)[0]==EXAMPLE_LABEL or self.supports_recovery(recent,sample):
            return True
        views = (self.reference, self.alternate, self.recovery, recent)
        for view in views:
            if view is None or not view.usable:
                continue
            shape = view.compare(sample)[0]
            if shape>=TEACHING_SIMILAR_SHAPE:
                return True
            if shape>=EXAMPLE_SHAPE_MIN and view.depth_heights is not None and sample.depth_heights is not None:
                if np.all(np.abs(np.asarray(view.depth_heights)-sample.depth_heights)<=TEACHING_HEIGHT_TOLERANCE):
                    return True
        return False

    def identify(self,current):
        if self.reference is None:
            return ("Candidate" if current.usable else "Poor lighting"),None
        scores = [self.reference.compare(current)]
        if not self.reference.usable or not current.usable:
            return "Poor lighting", scores[0]
        for extra in (self.alternate,self.recovery):
            if extra is not None and extra.usable:
                scores.append(extra.compare(current))
        # Keep color and shape evidence from the same view. Combining the
        # best of each can incorrectly admit an unrelated lookalike.
        for evidence in sorted(scores, reverse=True):
            if appearance_matches(evidence):
                return EXAMPLE_LABEL, evidence
        return OTHER_LABEL, max(scores)


@dataclass(frozen=True)
class TaskRecognition:
    """Reserve taught instances before considering a name for a surface."""
    examples: dict[str,Example]
    active: str
    named: tuple | None

    def identify(self, sample):
        results = {label:example.identify(sample) for label,example in self.examples.items()}
        matches = [(label,scores) for label,(result,scores) in results.items() if result==EXAMPLE_LABEL]
        if len(matches)>1:
            return AMBIGUOUS_EXAMPLE,None
        if matches:
            return matches[0]
        return results.get(self.active,(None,None))


def chromaticity(pixels):
    """Bilinearly vote for red and green fractions. Blue is the remainder."""
    values=pixels.astype(np.float32)
    total=values.sum(axis=1)
    valid=total>=60
    if valid.sum()<12:
        return None
    ratios=values[valid,:2]/total[valid,None]*24
    left=np.floor(ratios).astype(int)
    frac=ratios-left
    hist=np.zeros(26*26)
    for dx in (0,1):
        for dy in (0,1):
            weight=(frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])
            hist+=np.bincount((left[:,0]+dx)*26+left[:,1]+dy,weights=weight,minlength=len(hist))
    return np.sqrt(hist/hist.sum())


def foreground_colors(image,rows,cols,side):
    """Square-root histogram of RGB samples strictly inside the depth silhouette."""
    from PIL import Image, ImageFilter
    mask=np.zeros((side,side),dtype=np.uint8)
    mask[rows,cols]=255
    interior=np.asarray(Image.fromarray(mask).filter(ImageFilter.MinFilter(3)))>0
    if interior.sum()<12:
        interior=mask>0
    pixels=np.asarray(image.resize((side,side),Image.Resampling.BILINEAR))[interior]
    bins=pixels.astype(int)//32
    hist=np.bincount(bins@np.array([64,8,1]),minlength=512)
    # A flat clipped channel can collapse two distinct materials into the
    # same apparent color. Do not enroll or pursue a washed-out silhouette.
    peak=pixels.max(axis=1)
    usable=bool(len(peak)>=12 and (peak>=250).mean()<.45 and (peak<30).mean()<.60)
    return np.sqrt(hist/max(1,len(pixels))),chromaticity(pixels),usable


class CropMatcher:
    def __init__(self, path, device):
        from transformers import AutoTokenizer, SiglipModel
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model = SiglipModel.from_pretrained(path,local_files_only=True).eval()
        if device=="mps":
            self.model.half()
        self.model.to(device)

    def prompts(self, query, competitors=()):
        import torch
        requested = list(dict.fromkeys((query,*competitors)))
        labels = requested + [name for name in ALTERNATIVES
                              if all(name!=target and not target.endswith(" "+name) for target in requested)]
        tokens = self.tok(["a "+name+" on the floor." for name in labels],
                          padding="max_length",max_length=64,return_tensors="pt")
        if tokens.input_ids.shape[1]!=64:
            raise ValueError("Use a shorter object name.")
        with torch.inference_mode():
            features = self.model.get_text_features(**tokens.to(self.device))
            return labels,torch.nn.functional.normalize(features,dim=-1)

    def encode(self, image, box):
        from PIL import Image
        import torch
        x,y,w,h = box
        size = image.width
        u,v = (x+w/2)*size,(y+h/2)*size
        views = []
        for factor in (1.25,1.75,2.5):
            side = int(np.ceil(max(w,h)*size*factor))
            l,t = round(u-side/2),round(v-side/2)
            crop = image.crop((l,t,l+side,t+side)).resize((224,224),Image.Resampling.BILINEAR)
            views.append(np.asarray(crop,dtype=np.float32)/127.5-1)
        pixels = torch.from_numpy(np.stack(views)).permute(0,3,1,2).to(self.device,self.model.dtype)
        with torch.inference_mode():
            embeddings = torch.nn.functional.normalize(self.model.get_image_features(pixel_values=pixels),dim=-1)
            return pixels,embeddings

    def appearance(self,image,box,rows,cols,side,*,encoded=None):
        _,embeddings=self.encode(image,box) if encoded is None else encoded
        views=embeddings.float().cpu().numpy()
        if not np.isfinite(views).all() or np.linalg.norm(views.mean(axis=0))<1e-6:
            return None
        return Appearance(views,*foreground_colors(image,rows,cols,side))

    def classify(self, image, box, prompts, *, encoded=None):
        import torch
        labels,text=prompts
        pixels,embeddings=self.encode(image,box) if encoded is None else encoded
        with torch.inference_mode():
            logits = embeddings @ text.T * self.model.logit_scale.exp() + self.model.logit_bias
            scores = logits.float().cpu().numpy()
            features = embeddings.float().cpu().numpy()
            answer = consensus(labels,scores,features)
            if answer is not None and strong_match(answer.logit,answer.gap,answer.votes):
                return answer
            # Check orientation sensitivity on uncertain frames. Reflections
            # share each original crop's vote and never supply tracking features.
            mirrored = self.model.get_image_features(pixel_values=pixels.flip(-1))
            other = (torch.nn.functional.normalize(mirrored,dim=-1) @ text.T
                     * self.model.logit_scale.exp() + self.model.logit_bias)
            combined = consensus(labels,(scores+other.float().cpu().numpy())/2,features)
            if answer and combined and combined.label!=answer.label:
                return None
            return combined
