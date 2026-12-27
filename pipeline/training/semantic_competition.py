"""Compare the requested object with other concrete classes on its own pixels."""
import re

import numpy as np

from . import semantic_model, semantic_owl
from .semantic_request import head


ALTERNATIVES = (*semantic_model.ALTERNATIVES, *(
    "airplane bear bicycle bird boat bus butterfly car cat chair clock cow cup deer dog dolphin "
    "elephant fish flashlight frog guitar hammer helmet horse knife lion mouse rabbit racket "
    "refrigerator scissors sheep snake speaker spoon stereo table teapot tiger train truck turtle"
).split())
NEAR_PARAPHRASE_SIMILARITY = .961
WIDE_RIVAL_LIMIT = 6


def agreement_gap():
    from .semantic_perception import MIN_COMPETITOR, MIN_SCORE

    return np.log((MIN_COMPETITOR / (1. - MIN_COMPETITOR)) / (MIN_SCORE / (1. - MIN_SCORE)))


def text_similarity(text, label_count, request_count):
    vectors = text.reshape(label_count, len(semantic_model.TEMPLATES), -1)
    return (vectors[request_count:, None] * vectors[None, :request_count]).sum(dim=-1).mean(dim=-1).amax(dim=1)


def compare(tight, masked, query, target, model, confirm, *, diagnostics=False, shortlist=False,
            cross_view=False, wide=None, grounded_agreement=False):
    # A lead must span the existing primary floor–competitor band in both views.
    gap = agreement_gap()
    words = set(re.findall(r"\w+", query))
    requested = tuple(dict.fromkeys((query, target)))
    prompts = tuple(dict.fromkeys(p for p in ALTERNATIVES
                                 if p not in requested and (diagnostics or not set(p.split()) <= words)))
    views = (tight, masked)
    labels = (*requested, *prompts)
    features = model.images(tuple(((rgb.shape[1], rgb.shape[0]), rgb.tobytes()) for rgb in views))
    with model.torch.inference_mode():
        text = model.torch.cat((model.text(requested), model.text(prompts)))
        similarity = text_similarity(text, len(labels), len(requested)).float().cpu().tolist()
        logits = features @ text.T * model.model.logit_scale.exp() + model.model.logit_bias
        logits = logits.reshape(len(views), len(labels), len(semantic_model.TEMPLATES)).mean(dim=-1)
        logits = np.asarray(logits.float().cpu(), dtype=float)
    request_owl = {phrase: float(confirm([masked], phrase)[0]) for phrase in requested}
    target_logits = logits[:, :len(requested)].max(axis=1)
    target_owl = max(request_owl.values())
    candidates = []
    rivals = []
    cross_view_rivals = []
    rgb_rivals = []
    grounded_rivals = []
    for i, (prompt, alternative, affinity) in enumerate(zip(prompts, logits[:, len(requested):].T, similarity)):
        margin = alternative - target_logits
        compatible = affinity >= NEAR_PARAPHRASE_SIMILARITY or set(prompt.split()) <= words
        if shortlist and not compatible and np.isfinite(margin).all():
            rivals.append((float(min(margin)), prompt))
        if (cross_view and not compatible and head(prompt)!=target
                and not set(query.split())<=set(re.findall(r"\w+",prompt))
             and np.isfinite(margin).all()):
            cross_view_rivals.append((float(min(margin)),prompt,float(margin[0]),float(margin[1])))
            if wide is not None and np.all(margin>0.) and margin.sum()>=gap:
                rgb_rivals.append((i,prompt,margin))
            if grounded_agreement and margin[1]>0. and (margin[0]>0. or margin[1]>=gap):
                grounded_rivals.append(dict(prompt=prompt,siglip_margin=margin.tolist()))
        competitive = not compatible and bool(np.all(margin >= gap))
        if competitive or diagnostics:
            owl = float(confirm([masked], prompt)[0])
            agreement = competitive and owl - target_owl >= semantic_owl.STRONG_MARGIN
            strong_siglip = competitive and np.all(margin >= semantic_model.MAX_SOFT_COMPETITION_PENALTY)
            if agreement and owl >= semantic_owl.STRONG_SCORE:
                reason = "agreement"
            elif strong_siglip:
                reason = "conflict" if target_owl > owl else "strong-siglip"
            else:
                reason = "relative-agreement" if agreement else None
            candidates.append(dict(prompt=prompt, siglip=alternative.tolist(), margin=margin.tolist(),
                                   owl=owl, competitive=competitive, compatible=compatible,
                                   text_similarity=affinity, reason=reason))
    matches = [c for c in candidates if c["reason"] is not None]
    veto = max(matches, key=lambda c: c["owl"], default=None)
    report = dict(target=dict(siglip=target_logits.tolist(), owl=target_owl), alternatives=candidates,
                matches=matches, veto=veto,
                requested={p: dict(siglip=logits[:, i].tolist(), owl=request_owl[p]) for i, p in enumerate(requested)})
    if shortlist:
        report["wide_rivals"] = [p for _,p in sorted(rivals,key=lambda row:-row[0])[:WIDE_RIVAL_LIMIT]]
    if grounded_agreement:
        report["grounded_rival"] = max(grounded_rivals,
                                      key=lambda row:(row["siglip_margin"][1],row["prompt"]),default=None)
    if cross_view:
        ranked = sorted(cross_view_rivals,key=lambda row:-row[0])[:WIDE_RIVAL_LIMIT]

        def masked_detection(prompt):
            values = np.asarray(confirm([masked],prompt),dtype=float)
            if values.shape!=(1,) or not 0.<=values[0]<=1.:
                from .semantic_perception import SelectionError
                raise SelectionError("Invalid masked rival detection.",status="ambiguous",query=query)
            return float(values[0])

        # A shaded reconstruction loses colour and texture. Keep the depth
        # veto for plausible alternatives, but exclude classes already ruled
        # out by both RGB crops and the independent masked detector.
        relief_rivals = []
        for _,prompt,tight_margin,masked_margin in ranked:
            if target_owl >= .5 and max(tight_margin,masked_margin) <= -2*gap:
                rival_owl = masked_detection(prompt)
                if rival_owl < semantic_owl.STRONG_SCORE:
                    continue
            relief_rivals.append(prompt)
        report["relief_rivals"] = relief_rivals
        # A consistent competitor can be strong in aggregate even when
        # neither crop independently clears the two-view veto above.
        for _,prompt,tight_margin,masked_margin in ranked:
            if min(tight_margin,masked_margin)<=0. or tight_margin+masked_margin<gap:
                continue
            rival_owl = masked_detection(prompt)
            if rival_owl >= semantic_owl.STRONG_SCORE:
                report["pooled_rival"] = dict(prompt=prompt,owl=rival_owl,
                                              siglip_margin=[tight_margin,masked_margin])
                break
        report["cross_view_rivals"] = [
            (prompt,tight_margin) for _,prompt,tight_margin,masked_margin in ranked
            if tight_margin>=gap or
            (target_owl<semantic_owl.STRONG_SCORE and tight_margin>0. and masked_margin>0.
             and tight_margin+masked_margin>=gap)]
    if rgb_rivals and veto is None:
        features = model.images((((wide.shape[1], wide.shape[0]), wide.tobytes()),))
        with model.torch.inference_mode():
            wide_logits = features @ text.T * model.model.logit_scale.exp() + model.model.logit_bias
            wide_logits = wide_logits.reshape(len(labels),len(semantic_model.TEMPLATES)).mean(dim=-1)
            wide_logits = np.asarray(wide_logits.float().cpu(),dtype=float)
        wide_margins = wide_logits[len(requested):]-wide_logits[:len(requested)].max()
        conflicts = [dict(prompt=prompt,siglip_margin=[*margin,float(wide_margins[i])])
                     for i,prompt,margin in rgb_rivals
                     if np.isfinite(wide_margins[i]) and wide_margins[i]>0.]
        report["rgb_conflict"] = max(conflicts,key=lambda row:(min(row["siglip_margin"]),row["prompt"]),
                                     default=None)
    return report


def corroborate_wide(crop, query, rivals, confirm, *, masked_request):
    if not rivals:
        return None
    phrases = (query,*rivals[:WIDE_RIVAL_LIMIT])
    batch = getattr(getattr(confirm,"__self__",None),"scores_for_queries",None)
    scores = np.asarray(batch(crop,phrases) if batch is not None
                        else [confirm([crop],p)[0] for p in phrases])
    if (scores.shape!=(len(phrases),) or not np.isfinite(scores).all()
            or np.any((scores<0.)|(scores>1.))):
        return None
    best = 1+int(np.argmax(scores[1:]))
    requested = max(scores[0],masked_request)
    gap = scores[best]-requested
    if scores[best]>=semantic_owl.STRONG_SCORE and scores[best]>=requested+semantic_owl.STRONG_MARGIN:
        return dict(prompt=phrases[best],confidence=float(scores[best]),
                    requested=float(requested),margin=float(gap))
    return None


def corroborate_views(wide, masked, rivals, confirm, *, wide_request, masked_request, masked_scores):
    if not rivals:
        return None
    batch = getattr(getattr(confirm,"__self__",None),"scores_for_queries",None)

    def scores(crop, phrases):
        values = np.asarray(batch(crop,phrases) if batch is not None
                            else [confirm([crop],p)[0] for p in phrases])
        if (values.shape==(len(phrases),) and np.isfinite(values).all()
                and np.all((values>=0.)&(values<=1.))):
            return values
        return ()

    def strong(score, requested):
        return score>=semantic_owl.STRONG_SCORE and score>=requested+semantic_owl.STRONG_MARGIN

    rivals = rivals[:WIDE_RIVAL_LIMIT]
    missing = tuple(p for p,_ in rivals if p not in masked_scores)
    if missing:
        masked_scores = {**masked_scores,**dict(zip(missing,scores(masked,missing)))}
    wins = [(p,m) for p,m in rivals if p in masked_scores and strong(masked_scores[p],masked_request)]
    if not wins:
        return None
    for (prompt,margin),score in zip(wins,scores(wide,tuple(p for p,_ in wins))):
        if strong(score,wide_request):
            return dict(prompt=prompt,tight_siglip_margin=margin,
                        masked_owl=float(masked_scores[prompt]),masked_request=float(masked_request),
                        wide_owl=float(score),wide_request=float(wide_request))
    return None
