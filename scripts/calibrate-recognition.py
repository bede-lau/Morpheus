#!/usr/bin/env python3
"""Fit pipeline/training/semantic_ranking.npz on development scenes, with every kind scored by a fit that never saw it.

    MORPHEUS_SIGLIP_DEVICE=mps python scripts/calibrate-recognition.py
"""
import argparse
import json

import recognition_scenes as scenes
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pipeline.training import semantic_model, semantic_perception, semantic_ranking as ranking
from pipeline.training.semantic_request import UnsupportedRequest, parts

FALSE_ACCEPT = .005     # share of absent development requests, half of them lookalikes, that may pass
FOLDS = 5
POSITIVE_WEIGHT = .3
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
        out += [(n,names[i],"absent") for i in rng.choice(order[6:],6,replace=False)]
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


def fit(rows, asked, text, encoded, skip=()):
    """Centre, weights and a rough probability scale from every object and request outside ``skip``."""
    keep = [np.array([k not in skip for k in r["kinds"]]) for r in rows]
    centre = np.concatenate([r["context"][k] for r,k in zip(rows,keep)]).mean(axis=0)
    centre_alone = np.concatenate([r["alone"][k] for r,k in zip(rows,keep)]).mean(axis=0)
    names = ranking.rivals()
    table,labels = [],[]
    for n,name,_ in asked:
        if name in skip:
            continue
        context = rows[n]["context"]-centre
        against = encoded[ranking.rival_mask(name,names)]
        if parts(name)[1]:
            against = np.vstack((against,text[parts(name)[1]]))
        table.append(ranking.features(100.*context@text[name],100.*context@against.T))
        labels.append(np.array([k==name for k in rows[n]["kinds"]],dtype=float))
    x,y = np.concatenate(table),np.concatenate(labels)
    weights = logistic(x,y,np.where(y>0,(y==0).sum()/y.sum()*POSITIVE_WEIGHT,1.))
    # Scale the score so it reads as the chance that the best proposal is right, over these requests.
    top = np.array([[(s:=t@weights[:-1]+weights[-1]).max(),l[s.argmax()]] for t,l in zip(table,labels)])
    a,b = logistic(top[:,:1],top[:,1],np.ones(len(top)),0.)
    return dict(centre=centre,centre_alone=centre_alone,rivals=encoded,weights=np.append(weights[:-1]*a,weights[-1]*a+b),
                threshold=0.)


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
    results = [None]*len(asked)
    for fold in range(FOLDS):
        skip = set(kinds[fold::FOLDS])
        fitted = fit(rows,asked,text,encoded,skip)
        for i,(n,name,_) in enumerate(asked):
            if name in skip:
                r = rows[n]
                index,status,evidence = ranking.decide(name,text[name],r["context"],r["alone"],r["pixels"],fitted,
                                                          modifier=text.get(parts(name)[1]))
                results[i] = status,None if index is None else r["kinds"][index]==name,evidence["confidence"]
    absent = np.array([r[2] for r,(_,_,kind) in zip(results,asked) if kind in ("absent","lookalike")])
    threshold = float(np.quantile(absent,1-FALSE_ACCEPT))
    report = {}
    for (status,right,confidence),(n,name,kind) in zip(results,asked):
        if kind=="duplicate" and scenes.clear_copies(rows[n]["truth"],name):
            kind = "duplicate, both clear"
        outcome = ("absent" if confidence<threshold else "ambiguous" if status=="ambiguous" else
                   "correct" if right else "wrong")
        count = report.setdefault(kind,{})
        count[outcome] = count.get(outcome,0)+1
    fitted = fit(rows,asked,text,encoded)
    print(json.dumps(dict(threshold=threshold,weights=fitted["weights"].tolist(),unseen_kinds=report),indent=1))
    if not args.dry_run:
        np.savez_compressed(ranking.CALIBRATION,names=np.array(rivals),templates=np.array(ranking.TEMPLATES),
                            centre=fitted["centre"].astype("<f4"),centre_alone=fitted["centre_alone"].astype("<f4"),
                            rivals=encoded.astype("<f2"),weights=fitted["weights"],threshold=threshold)


if __name__=="__main__":
    main()
