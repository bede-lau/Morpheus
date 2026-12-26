#!/usr/bin/env python3
"""Fit pipeline/training/semantic_ranking.npz on development scenes, with every kind scored by a fit that never saw it.

    MORPHEUS_SIGLIP_DEVICE=mps python scripts/calibrate-recognition.py
"""
import argparse
from collections import Counter
import json
import math

import recognition_scenes as scenes
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pipeline.training import semantic_model, semantic_perception, semantic_ranking as ranking
from pipeline.training.semantic_request import UnsupportedRequest, parts

FALSE_ACCEPT = .0002    # share of all absent names, over every development scene, that may pass
SHOWN_ACCEPT = .0003    # the same for an object found by how it looked when shown
DAMP = 2.               # how strongly to shrink directions in which crops of one object vary
DIRECTIONS = 96
FOLDS = 5
POSITIVE_WEIGHT = .3
FIT_EVERY = 12          # share of absent names used to fit the weights
# Names that also describe the object, so asking for them is not asking for something absent.
ALSO = {"cup":"mug glass bowl pot","water bottle":"wine bottle jar spray bottle","soda can":"jar","candle":"can",
        "jar":"bottle glass can jug pot cup milk carton","wine glass":"glass cup","top hat":"hat","rubber duck":"bird",
        "frying pan":"pot saucepan","alarm clock":"stopwatch","book":"notebook","dice":"box","lemon":"lime",
        "pear":"avocado","teapot":"pot kettle jug","light bulb":"lamp","donut":"bagel","sponge":"soap","fish":"figurine",
        "vase":"jug flower pot pot jar bottle cup"}
WIDE = {"figurine","plant","rock","paper","bag"}


def also(kind):
    text = f" {ALSO.get(kind,'')} "
    return {name for name in ranking.rivals() if f" {name} " in text}


def askable(name):
    try:
        return bool(parts(name))
    except UnsupportedRequest:
        return False


def embed(jobs, model):
    rows = []
    for job in jobs:
        path = scenes.WORK/"features"/f"{job['seed']}.npz"
        if not path.exists():
            rgb,depth,shown,camera,truth = scenes.frame(job)
            found = semantic_perception.discover_candidates(rgb,depth,camera)
            crops = [v for c in found for v in ranking.views(c,rgb,depth,camera)]
            vectors = np.concatenate([model.embed(crops[i:i+16]) for i in range(0,len(crops),16)])
            path.parent.mkdir(parents=True,exist_ok=True)
            part = path.with_suffix(".part.npz")
            np.savez_compressed(part,vectors=vectors.astype(np.float32),pixels=[len(c.grasp_cloud[0]) for c in found],
                                owner=[scenes.owner(c,shown,camera) for c in found],truth=json.dumps(truth))
            part.replace(path)
        with np.load(path) as saved:
            truth = json.loads(str(saved["truth"]))
            rows.append(dict(job,context=saved["vectors"][::2].astype(float),alone=saved["vectors"][1::2].astype(float),
                             pixels=saved["pixels"],truth=truth,
                             kinds=[truth["names"][i] if i>=0 else None for i in saved["owner"]]))
    return rows


def requests(rows, names, vectors):
    rng = np.random.default_rng(0)
    unit = vectors/np.linalg.norm(vectors,axis=1,keepdims=True)
    index,out = {name:i for i,name in enumerate(names)},[]
    for n,row in enumerate(rows):
        kinds = list(dict.fromkeys(row["truth"]["names"]))
        out += [(n,kind,"duplicate" if kind==row["duplicate"] else "present") for kind in kinds]
        taken = WIDE.union(kinds,*map(also,kinds))
        words = [set(kind.split()) for kind in kinds]
        absent = [i for i,name in enumerate(names) if name not in taken
                  and not any(set(name.split())<=w or w<=set(name.split()) for w in words)]
        near = (unit[absent]@unit[[index[k] for k in kinds]].T).max(axis=1)
        order = [absent[i] for i in np.argsort(-near,kind="stable")]
        out += [(n,names[i],"lookalike") for i in order[:6]]
        out += [(n,names[i],"absent") for i in rng.permutation(order[6:])]
    return out


def logistic(rows, labels, weight, ridge=1.):
    mean,spread = rows.mean(axis=0),rows.std(axis=0)+1e-9
    x = (rows-mean)/spread
    def loss(b):
        z = x@b[:-1]+b[-1]
        error = weight*(expit(z)-labels)/weight.sum()
        value = (weight*(np.logaddexp(0.,z)-labels*z)).sum()/weight.sum()+ridge*(b[:-1]**2).sum()/len(x)
        return value,np.append(x.T@error+2*ridge*b[:-1]/len(x),error.sum())
    b = minimize(loss,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B").x
    slope = b[:-1]/spread
    return np.append(slope,b[-1]-slope@mean)


def damping(vectors, kinds):
    """Rows B such that x - (x B') B shrinks the directions in which vectors of the same kind differ."""
    spread = np.concatenate([vectors[kinds==k]-vectors[kinds==k].mean(axis=0) for k in sorted(set(kinds)-{"None"})])
    _,size,axes = np.linalg.svd(spread/math.sqrt(len(spread)),full_matrices=False)
    gain = 1./np.sqrt(size**2/(DAMP*np.mean(size**2))+1.)
    return axes[:DIRECTIONS]*np.sqrt(1.-gain[:DIRECTIONS,None])


def fit(rows, asked, text, encoded, skip=()):
    """Centre, damping, weights and a rough probability scale from every object and request outside ``skip``."""
    kinds = np.array([str(k) for r in rows for k in r["kinds"]])
    keep = ~np.isin(kinds,list(skip))
    fitted = dict(rivals=encoded,threshold=.5,shown=np.array([0.,-99.]))
    for view,end in (("context",""),("alone","_alone")):
        vectors = np.concatenate([r[view] for r in rows])[keep]
        centre = vectors.mean(axis=0)
        fitted["centre"+end],fitted["damping"+end] = centre,damping(vectors-centre,kinds[keep])
    names = ranking.rivals()
    look = [ranking.damp(r["context"],fitted["centre"],fitted["damping"]) for r in rows]
    table,labels = [],[]
    for i,(n,name,kind) in enumerate(asked):
        if name in skip or kind=="absent" and i%FIT_EVERY:
            continue
        against = encoded[ranking.rival_mask(name,names)]
        if parts(name)[1]:
            against = np.vstack((against,text[parts(name)[1]]))
        table.append(ranking.features(100.*look[n]@text[name],100.*look[n]@against.T))
        labels.append(np.array([k==name for k in rows[n]["kinds"]],dtype=float))
    x,y = np.concatenate(table),np.concatenate(labels)
    weights = logistic(x,y,np.where(y>0,(y==0).sum()/y.sum()*POSITIVE_WEIGHT,1.))
    # Scale the score so it reads as the chance that the best proposal is right, over these requests.
    top = np.array([[(s:=t@weights[:-1]+weights[-1]).max(),l[s.argmax()]] for t,l in zip(table,labels)])
    a,b = logistic(top[:,:1],top[:,1],np.ones(len(top)),0.)
    return dict(fitted,weights=np.append(weights[:-1]*a,weights[-1]*a+b))


def prepare(rows, fitted):
    return [(ranking.damp(r["context"],fitted["centre"],fitted["damping"]),
             ranking.damp(r["alone"],fitted["centre_alone"],fitted["damping_alone"])) for r in rows]


def shown_pairs(rows, looks, kinds, count, repeats=4):
    """Show an object ``count`` times, then look for it in every other scene. Best proposal's likeness, and if it is right."""
    rng,out = np.random.default_rng(1),[]
    for kind in kinds:
        places = [(n,i) for n,r in enumerate(rows) for i,k in enumerate(r["kinds"]) if k==kind and r["pixels"][i]>=100]
        for _ in range(repeats):
            chosen = [places[i] for i in rng.choice(len(places),count,replace=False)]
            pictures = np.array([looks[n][0][i] for n,i in chosen])
            for n in set(range(len(rows)))-{n for n,_ in chosen}:
                if len(looks[n][0]) and rows[n]["duplicate"] is None:
                    alike = (ranking.unit(looks[n][0])@ranking.unit(pictures).T).max(axis=1)
                    out.append((n,kind,pictures,float(alike.max()),kind in rows[n]["truth"]["names"],
                                rows[n]["kinds"][alike.argmax()]==kind))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true",help="report only, keep the current calibration")
    args = parser.parse_args()
    scenes.props(scenes.DEVELOPMENT)
    model = semantic_model.load()
    rows = embed(scenes.development(),model)
    rivals = ranking.rivals()
    names = [n for n in dict.fromkeys((*rivals,*scenes.DEVELOPMENT)) if askable(n)]
    # The stored vectors are half precision, so fit with exactly those.
    encoded = np.concatenate([model._describe(rivals[i:i+32],ranking.TEMPLATES) for i in range(0,len(rivals),32)]).astype("<f2")
    text = {name:model.describe(name,ranking.TEMPLATES) for name in names}
    text.update({m:model.describe(m,ranking.TEMPLATES) for m in {parts(name)[1] for name in names}-{""}})
    encoded = encoded.astype(float)
    asked = requests(rows,names,np.stack([text[n] for n in names]))
    kinds = sorted({name for _,name,_ in asked})
    np.random.default_rng(0).shuffle(kinds)
    folds = [set(kinds[f::FOLDS]) for f in range(FOLDS)]
    fits = [fit(rows,asked,text,encoded,skip) for skip in folds]
    looks = [prepare(rows,fitted) for fitted in fits]
    fold = {name:f for f,skip in enumerate(folds) for name in skip}

    def ask(n, name, fitted, look, **options):
        return ranking.decide(name,text[name],*look[n],rows[n]["pixels"],fitted,modifier=text.get(parts(name)[1]),**options)

    absent = [ask(n,name,fits[fold[name]],looks[fold[name]])[2]["confidence"] for n,name,kind in asked
              if kind in ("absent","lookalike") and len(rows[n]["pixels"])]
    threshold = float(np.quantile(absent,1-FALSE_ACCEPT))
    pairs = [p for f in range(FOLDS) for p in shown_pairs(rows,looks[f],sorted(folds[f]&set(scenes.DEVELOPMENT)),1)]
    slope,offset = logistic(np.array([[p[3]] for p in pairs]),np.array([float(p[4] and p[5]) for p in pairs]),np.ones(len(pairs)),0.)
    offset = -slope*float(np.quantile([p[3] for p in pairs if not p[4]],1-SHOWN_ACCEPT))
    for fitted in fits:
        fitted.update(threshold=threshold,shown=np.array([slope,offset]))
    report = {}

    def tally(kind, outcome):
        report.setdefault(kind,Counter())[outcome] += 1

    def outcome(n, name, found):
        index,status,_ = found
        return status if index is None else "correct" if rows[n]["kinds"][index]==name else "wrong"

    for n,name,kind in asked:
        if len(rows[n]["pixels"]):
            if kind=="duplicate" and scenes.clear_copies(rows[n]["truth"],name):
                kind = "duplicate, both clear"
            tally(kind,outcome(n,name,ask(n,name,fits[fold[name]],looks[fold[name]])))
    # Every object of a scene named at once, and the same with one name swapped for something that is not there.
    others = {}
    for n,name,kind in asked:
        if kind=="lookalike" or kind=="absent" and len(others.get(n,()))<18:
            others.setdefault(n,[]).append(name)
    for n,row in enumerate(rows):
        named = [k for k in dict.fromkeys(row["truth"]["names"]) if askable(k)]
        if row["duplicate"] or len(named)<2 or not len(row["pixels"]):
            continue
        def together(names):
            return ranking.settle(lambda name,slack:ask(n,name,fits[fold[name]],looks[fold[name]],slack=slack),names)
        done = [outcome(n,name,f) for name,f in together(named).items()]
        size = f"{len(named)} named together"
        tally(size,"all correct" if all(d=="correct" for d in done) else "one wrong" if "wrong" in done else "refused")
        for i in range(len(named)):
            for name in others[n]:
                swapped = [*named[:i],name,*named[i+1:]]
                if len(set(swapped))==len(named):
                    done = together(swapped)
                    tally(size+", one absent","moved" if all(f[0] is not None for f in done.values()) else "refused")
    for count in (1,3):
        for f in range(FOLDS):
            for n,kind,pictures,_,present,_ in shown_pairs(rows,looks[f],sorted(folds[f]&set(scenes.DEVELOPMENT)),count,2):
                tally(f"shown {count}, "+("present" if present else "absent"),
                      outcome(n,kind,ask(n,kind,fits[f],looks[f],shown=pictures)))
    fitted = fit(rows,asked,text,encoded)
    print(json.dumps(dict(threshold=threshold,weights=fitted["weights"].tolist(),shown=[slope,offset],
                          unseen_kinds={k:dict(sorted(v.items())) for k,v in sorted(report.items())}),indent=1))
    if not args.dry_run:
        np.savez_compressed(ranking.CALIBRATION,names=np.array(rivals),templates=np.array(ranking.TEMPLATES),
                            shown=np.array([slope,offset]),
                            **{k:fitted[k].astype("<f4") for k in ("centre","centre_alone")},
                            **{k:fitted[k].astype("<f2") for k in ("damping","damping_alone")},
                            rivals=encoded.astype("<f2"),weights=fitted["weights"],threshold=threshold)


if __name__=="__main__":
    main()
