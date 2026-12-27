#!/usr/bin/env python3
"""Fit pipeline/training/semantic_ranking.npz on development scenes, and report every request scored by a fit that never
saw it: once with the kind of object left out, and once with only the scene left out.

    MORPHEUS_SIGLIP_DEVICE=mps python scripts/calibrate-recognition.py
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import recognition_scenes as scenes
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pipeline.training import semantic_model, semantic_perception, semantic_ranking as ranking
from pipeline.training.semantic_request import UnsupportedRequest, parts

SHOWN_ACCEPT = .0003    # share of absent objects that may pass for one shown to the robot
DAMP = 2.               # how strongly to shrink directions in which crops of one object vary
DIRECTIONS = 96
FOLDS = 5
POSITIVE_WEIGHT = .3
RANK,STEPS,CAUTION = 16,600,30.     # of the trained step; CAUTION keeps it small
SEEDS = 3
NEAR,RANDOM = 8,24      # absent names asked for in each scene: nearest in meaning to each object, and any other
# Names that also describe an object, written from the text alone. Asking for one of them is not asking for something absent.
ALSO = json.loads(Path(__file__).with_name("recognition-also.json").read_text())


# Names that are close to a thing of the release and still wrong for it. They are asked for in every scene that holds it.
WRONG = {"tape roll":("duct tape","ring","bracelet","toilet roll"),"bottle":("vase","jar","water bottle")}


def also(kind, names):
    fits = {kind,*ALSO.get(kind,())}
    fits |= {n for f in fits for n in ranking._synonyms().get(ranking._key(f),())}
    words = set(kind.split())
    return {n for n in names if n in fits or set(n.split())<=words or words<=set(n.split())}


def askable(name):
    try:
        return bool(parts(name))
    except UnsupportedRequest:
        return False


def embed(jobs, model):
    """Six views of every proposal: in context and alone, for the first picture, the closer one and its mirror image."""
    rows = []
    for job in jobs:
        path = scenes.WORK/"features-closer"/f"{job['seed']}.npz"
        if not path.exists():
            rgb,depth,shown,camera,truth = scenes.frame(job)
            fine_rgb,fine_depth,_,fine_camera,_ = scenes.frame(job,8)
            found = semantic_perception.discover_candidates(rgb,depth,camera)
            crops = [v for c in found for v in (*ranking.views(c,rgb,depth,camera),
                                                *ranking.closer_views(c,depth,camera,(fine_rgb,fine_depth,fine_camera)))]
            vectors = np.concatenate([model.embed(crops[i:i+16]) for i in range(0,len(crops),16)]) if crops else np.zeros((0,768))
            path.parent.mkdir(parents=True,exist_ok=True)
            part = path.with_suffix(".part.npz")
            np.savez_compressed(part,vectors=vectors.reshape(-1,3,2,768).astype(np.float32),
                                pixels=[len(c.grasp_cloud[0]) for c in found],
                                owner=[scenes.owner(c,shown,camera) for c in found],truth=json.dumps(truth))
            part.replace(path)
        with np.load(path) as saved:
            if len(saved["pixels"]):
                truth = json.loads(str(saved["truth"]))
                job = dict(job,duplicate=scenes.SPOKEN.get(job["duplicate"],job["duplicate"]))
                rows.append(dict(job,vectors=saved["vectors"].astype(float),pixels=saved["pixels"],truth=truth,
                                 kinds=[truth["names"][i] if i>=0 else None for i in saved["owner"]]))
    return rows


def requests(rows, names, vectors):
    rng = np.random.default_rng(0)
    vectors = ranking.unit(vectors-vectors.mean(axis=0))
    index,out,fits = {name:i for i,name in enumerate(names)},[],{}
    for n,row in enumerate(rows):
        kinds = list(dict.fromkeys(row["truth"]["names"]))
        for kind in kinds:
            fits.setdefault(kind,also(kind,names))
        out += [(n,kind,"duplicate" if kind==row["duplicate"] else "present") for kind in kinds if askable(kind)]
        taken = set().union(*(fits[k] for k in kinds))
        absent = np.array([i for i,name in enumerate(names) if name not in taken])
        near = vectors[absent]@vectors[[index[k] for k in kinds]].T
        close = {int(absent[i]) for column in near.T for i in np.argsort(-column,kind="stable")[:NEAR]}
        close |= {index[name] for kind in kinds for name in WRONG.get(kind,()) if name not in taken}
        out += [(n,names[i],"near name") for i in sorted(close)]
        rest = [i for i in absent if i not in close]
        out += [(n,names[i],"other name") for i in rng.choice(rest,RANDOM,replace=False)]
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


def train(vectors, kinds, text, encoded, seed):
    """A small step x + (x A') B that moves each crop towards its own name and away from every other allowed one."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    known = sorted(set(kinds)-{"None"})
    use = kinds!="None"
    crops = torch.tensor(vectors[use],dtype=torch.float32)
    names = torch.tensor(np.vstack((encoded,[text[k] for k in known])),dtype=torch.float32)
    allowed = torch.tensor(np.hstack((np.stack([ranking._allowed(k) for k in known]),np.eye(len(known),dtype=bool))))
    label = torch.tensor([known.index(k) for k in kinds[use]])
    share = 1./torch.bincount(label).float()[label]
    out = torch.zeros(768,RANK,requires_grad=True)
    into = torch.nn.Parameter(torch.randn(768,RANK)*.05)
    sharpness = torch.tensor(1.,requires_grad=True)
    step = torch.optim.AdamW([dict(params=[out,into],weight_decay=1e-2),dict(params=[sharpness],weight_decay=0.)],lr=3e-3)
    draw = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        batch = torch.multinomial(share,256,True,generator=draw)
        moved = (crops[batch]@into)@out.T
        scores = (100.*(crops[batch]+moved)@names.T*sharpness).masked_fill(~allowed[label[batch]],-1e4)
        loss = (torch.nn.functional.cross_entropy(scores,len(encoded)+label[batch])
                +.5*CAUTION*(moved**2).sum(dim=1).mean())
        step.zero_grad()
        loss.backward()
        step.step()
    return into.detach().double().numpy().T,out.detach().double().numpy().T


def prepare(rows, fitted):
    """Per scene: adjusted vectors of the first picture alone, and averaged over all pictures, each in context and alone."""
    looks = []
    for row in rows:
        context,alone = (ranking.adjust(row["vectors"][:,:,i],fitted,view) for i,view in enumerate(("","_alone")))
        looks.append(((context[:,0],alone[:,0]),(context.mean(axis=1),alone.mean(axis=1))))
    return looks


def fit(rows, asked, text, encoded, use, seeds=SEEDS):
    """Everything the selector needs, from the proposals and requests for which ``use(scene, kind)`` holds."""
    kinds = np.array([str(k) for r in rows for k in r["kinds"]])
    keep = np.array([use(n,k) for n,r in enumerate(rows) for k in r["kinds"]])
    vectors = np.concatenate([r["vectors"] for r in rows])[keep]
    fitted = dict(rivals=encoded,shown=np.array([0.,-99.]))
    repeated = np.repeat(kinds[keep],3)
    for i,view in enumerate(("","_alone")):
        flat = vectors[:,:,i].reshape(-1,768)
        centre = flat.mean(axis=0)
        damped = damping(flat-centre,repeated)
        heads = [train(ranking.damp(flat,centre,damped),repeated,text,encoded,s) for s in range(1,1+(1 if view else seeds))]
        fitted.update({"centre"+view:centre,"damping"+view:damped,"head_in"+view:np.vstack([a for a,_ in heads]),
                       "head_out"+view:np.vstack([b for _,b in heads])/len(heads)})
    looks = prepare(rows,fitted)
    for i,name in enumerate(("first","both")):
        table,labels = [],[]
        for n,query,_ in asked:
            if use(n,query):
                table.append(features(looks[n][i][0],query,text,encoded))
                labels.append(np.array([k==query for k in rows[n]["kinds"]],dtype=float))
        x,y = np.concatenate(table),np.concatenate(labels)
        fitted[name] = logistic(x,y,np.where(y>0,(y==0).sum()/y.sum()*POSITIVE_WEIGHT,1.))
    return fitted,looks


def features(look, query, text, encoded):
    others = np.where(ranking._allowed(query),100.*look@encoded.T,-np.inf)
    modifier = ranking.describing_word(query)
    if modifier:
        others = np.column_stack((others,100.*look@text[modifier]))
    return ranking.features(100.*look@text[query],others)


def shown_pairs(rows, looks, places, count, repeats=4):
    """Show an object ``count`` times, then look for it in every other scene. Best proposal's likeness, and if it is right."""
    rng,out = np.random.default_rng(1),[]
    for kind,seen in places.items():
        for _ in range(repeats):
            chosen = [seen[i] for i in rng.choice(len(seen),count,replace=False)]
            pictures = np.array([looks[n][1][0][i] for n,i in chosen])
            for n in rng.permutation([n for n in range(len(rows)) if n not in {n for n,_ in chosen}])[:300]:
                if rows[n]["duplicate"] is None:
                    alike = (ranking.unit(looks[n][1][0])@ranking.unit(pictures).T).max(axis=1)
                    out.append((n,kind,pictures,float(alike.max()),kind in rows[n]["truth"]["names"],
                                rows[n]["kinds"][alike.argmax()]==kind))
    return out


def words(model, rivals, more=()):
    """Every name to ask for, the text vectors of all of them, and those of the rival names."""
    kinds = (*scenes.WIDER,*(k for k in scenes.RELEASE if k not in scenes.SPOKEN),*more)
    names = [n for n in dict.fromkeys((*rivals,*kinds,*(n for w in WRONG.values() for n in w))) if askable(n)]
    def describe(words):
        return np.concatenate([model._describe(words[i:i+32],ranking.TEMPLATES) for i in range(0,len(words),32)])
    # The stored vectors are half precision, so fit with exactly those.
    encoded = describe(rivals).astype("<f2").astype(float)
    extra = sorted({*names,*kinds,*(ranking.describing_word(n) for n in names)}-{""})
    return names,dict(zip(extra,describe(extra))),encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true",help="report only, keep the current calibration")
    parser.add_argument("--fit-only",action="store_true",help="skip the report and keep the limit for shown objects")
    args = parser.parse_args()
    scenes.props((*scenes.WIDER,*scenes.RELEASE))
    model = semantic_model.load()
    jobs = (scenes.development()+scenes.development(720,scenes.WIDER,scenes.FIRST_WIDER_SEED)
            +scenes.release(240,scenes.FIRST_RELEASE_SEED))
    rows = embed(jobs,model)
    rivals = ranking.rivals()
    names,text,encoded = words(model,rivals)
    asked = requests(rows,names,np.stack([text[n] for n in names]))
    order = sorted(scenes.WIDER)
    np.random.default_rng(1).shuffle(order)
    group = {name:i%FOLDS for i,name in enumerate(order)}
    group.update({name:sum(map(ord,name))%FOLDS for name in names if name not in group})
    report,shown = {},None

    def run(mode, fold_of, use):
        nonlocal shown
        tally = {}
        folds = [fit(rows,asked,text,encoded,use(f)) for f in range(FOLDS)]
        if mode=="unseen kinds":
            kinds = {f:{k:p for k in scenes.WIDER if group[k]==f and len(p:=[(n,i) for n,r in enumerate(rows)
                     for i,x in enumerate(r["kinds"]) if x==k and r["pixels"][i]>=100])>3} for f in range(FOLDS)}
            pairs = [p for f in range(FOLDS) for p in shown_pairs(rows,folds[f][1],kinds[f],1)]
            slope,_ = logistic(np.array([[p[3]] for p in pairs]),np.array([float(p[4] and p[5]) for p in pairs]),np.ones(len(pairs)),0.)
            shown = np.array([slope,-slope*float(np.quantile([p[3] for p in pairs if not p[4]],1-SHOWN_ACCEPT))])
            for fitted,_ in folds:
                fitted["shown"] = shown

        def ask(n, name, fitted, looks, closer, **options):
            return ranking.decide(name,text[name],*looks[n][closer],rows[n]["pixels"],fitted,closer=bool(closer),
                                  modifier=text.get(ranking.describing_word(name)),**options)

        def twice(n, name, f, **options):
            found = ask(n,name,*folds[f],0,**options)
            return found if found[0] is not None else ask(n,name,*folds[f],1,**options)

        def count(kind, n, name, found):
            index,status,evidence = found
            what = status if index is None else "right" if rows[n]["kinds"][index]==name else "wrong object"
            tally.setdefault(kind,Counter())[what+(", first look" if index is not None and evidence["looks"]=="first" else "")] += 1

        for n,name,kind in asked:
            if kind=="duplicate":
                kind += ", both clear" if scenes.clear_copies(rows[n]["truth"],name) else ", one mostly hidden"
            count(kind,n,name,twice(n,name,fold_of(n,name)))
        absent = {}
        for n,name,kind in asked:
            if kind=="near name" and len(absent.setdefault(n,[]))<8:
                absent[n].append(name)
        for n,row in enumerate(rows):       # every object named at once, and with one name swapped for an absent one
            named = [k for k in dict.fromkeys(row["truth"]["names"]) if askable(k)]
            if row["duplicate"] or len(named)<2:
                continue
            def together(names):
                def one(name, slack):
                    return twice(n,name,fold_of(n,name),slack=slack)
                return ranking.settle(one,names)
            found = together(named)
            right = [i is not None and row["kinds"][i]==name for name,(i,_,_) in found.items()]
            wrong = [i is not None and row["kinds"][i]!=name for name,(i,_,_) in found.items()]
            tally.setdefault(f"{len(named)} named together",Counter())["all right" if all(right) else "one wrong" if any(wrong) else "refused"] += 1
            for i in range(len(named)):
                for name in absent.get(n,()):
                    done = together([*named[:i],name,*named[i+1:]])
                    tally.setdefault("one of several absent",Counter())["moved" if all(f[0] is not None for f in done.values()) else "refused"] += 1
        if mode=="unseen kinds":
            for number in (1,3):
                for f in range(FOLDS):
                    for n,kind,pictures,_,present,_ in shown_pairs(rows,folds[f][1],kinds[f],number,2):
                        count(f"shown {number}, "+("present" if present else "absent"),n,kind,ask(n,kind,*folds[f],1,shown=pictures))
        report[mode] = {k:dict(sorted(v.items())) for k,v in sorted(tally.items())}
        print(mode,json.dumps(report[mode],indent=1),flush=True)

    if args.fit_only:
        shown = np.array(ranking.calibration()["shown"])
    else:
        run("unseen kinds",lambda n,name:group[name],lambda f:lambda n,k:group.get(k)!=f)
        run("known kinds, new scenes",lambda n,name:n%FOLDS,lambda f:lambda n,k:n%FOLDS!=f)
    fitted,_ = fit(rows,asked,text,encoded,lambda n,k:True)
    print(json.dumps(dict(first=fitted["first"].tolist(),both=fitted["both"].tolist(),shown=shown.tolist())))
    if not args.dry_run:
        np.savez_compressed(ranking.CALIBRATION,names=np.array(rivals),templates=np.array(ranking.TEMPLATES),shown=shown,
                            first=fitted["first"],both=fitted["both"],
                            **{k:fitted[k].astype("<f4") for k in ("centre","centre_alone")},
                            **{k:fitted[k].astype("<f2") for k in ranking.VECTORS if not k.startswith("centre")})


if __name__=="__main__":
    main()
