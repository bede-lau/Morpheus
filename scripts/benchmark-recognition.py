#!/usr/bin/env python3
"""Whole requests with the earlier and the calibrated selector on identical scenes. The action policy is the same.

    python scripts/benchmark-recognition.py --split fresh --out fresh.jsonl --selectors calibrated --name new
    MORPHEUS_CODE_ROOT=<checkout> python scripts/benchmark-recognition.py --split fresh --out fresh.jsonl --selectors calibrated --name before
    python scripts/benchmark-recognition.py --split fresh --together --out together.json

``--together`` moves nothing. It names all objects of a scene at once, and tests objects that were shown beforehand.

Each kind of object has scenes where it is asked for, the same scenes asked for a lookalike that is not there, and
scenes with two clear copies. Requests that were refused stay in every count. Truth is read here and nowhere else.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import recognition_scenes as scenes
import numpy as np

SPLIT = Path(__file__).with_name("recognition-split.json")
FIRST = 95000000
SCENES,COPIES = 10,5        # per kind of object
# Written before any recognition model scored these objects.
LOOKALIKES = {"strawberry":"raspberry","pineapple":"coconut","eggplant":"zucchini","corn":"asparagus",
              "cupcake":"birthday cake","ice cream cone":"lollipop","bowling pin":"baseball bat","dumbbell":"hammer",
              "trophy":"wine glass","flashlight":"microphone","paintbrush":"toothbrush","snowman":"penguin",
              "sailboat":"surfboard","toy airplane":"toy helicopter","rocket":"lighthouse","cactus":"broccoli",
              "traffic cone":"party hat","padlock":"handbag","guitar":"violin","bell":"lampshade","mug":"bucket",
              "bowl":"hat","plate":"frisbee","spoon":"fork"}


# The second held-out split. Also written before any recognition model scored these objects.
SPLIT_FRESH = Path(__file__).with_name("recognition-split-2.json")
FIRST_FRESH = 95100000
LOOKALIKES_FRESH = {"pumpkin":"orange","crown":"bowl","boot":"sock","turtle":"frog","snail":"slug","teddy bear":"rabbit",
                    "robot":"doll","toy house":"mailbox","octopus":"spider","crab":"lobster","bone":"wrench",
                    "key":"bottle opener","scissors":"pliers","axe":"hammer","saw":"knife","croissant":"banana",
                    "pretzel":"rope","grapes":"raspberry","anchor":"pickaxe","candy cane":"umbrella","windmill":"fan",
                    "fire hydrant":"faucet","chess pawn":"salt shaker","lollipop":"magnifying glass"}


# The third held-out split. Written without looking at which names the selector's list contains.
SPLIT_THIRD = Path(__file__).with_name("recognition-split-3.json")
FIRST_THIRD = 95200000
LOOKALIKES_THIRD = {"burger":"sandwich","pizza slice":"cheese wedge","chili pepper":"green bean","acorn":"hazelnut",
                    "hourglass":"perfume bottle","watering can":"kettle","birdhouse":"lantern","toy tractor":"toy truck",
                    "toy helicopter":"drone","school bus":"ambulance","penguin":"owl","elephant":"rhinoceros","whale":"dolphin",
                    "butterfly":"dragonfly","ladybug":"beetle","spinning top":"yo-yo","treasure chest":"suitcase",
                    "microphone":"hairbrush","binoculars":"camera","megaphone":"trumpet","rolling pin":"cucumber",
                    "plunger":"broom","lighthouse":"chimney","horseshoe":"magnet"}
SPLITS = {"held_out":(SPLIT,FIRST,LOOKALIKES),"fresh":(SPLIT_FRESH,FIRST_FRESH,LOOKALIKES_FRESH),
          "third":(SPLIT_THIRD,FIRST_THIRD,LOOKALIKES_THIRD)}


def write_split(path=SPLIT, first=FIRST, lookalikes=LOOKALIKES):
    """Uses rendered visibility only. No recognition model runs here."""
    scenes.props(lookalikes)
    rng = np.random.default_rng(first)
    rows,seed = [],first
    for kind in lookalikes:
        others = [k for k in lookalikes if k!=kind and k!=lookalikes[kind]]
        for wanted,duplicate in ((SCENES,None),(COPIES,kind)):
            kept = tried = 0
            while kept<wanted:
                if tried==40:
                    raise RuntimeError("No clear pair of "+kind)
                group = [kind,*map(str,rng.choice(others,2,replace=False))]
                job = dict(seed=seed,layout=("tabletop","pantry")[tried%2],wide=tried%4>=2,
                           station="workshop" if tried%8==7 else "kitchen",
                           categories=[scenes.asset(k) for k in rng.permutation(group)],duplicate=duplicate,object=kind)
                seed,tried = seed+1,tried+1
                if duplicate and not scenes.clear_copies(scenes.frame(job)[4],kind):
                    continue
                if path!=SPLIT and not duplicate:
                    job["absent"] = str(rng.choice([k for k in lookalikes if k not in group]))
                rows.append(job)
                kept += 1
    path.write_text(json.dumps(dict(
        recorded="before any recognition model scored these objects or scenes",objects="scripts/recognition_props.py",
        duplicates="both copies at least half visible and 100 pixels, judged from the render",
        lookalikes=lookalikes,scenes=rows),indent=0)+"\n")


def release_controls():
    """Small paired motion check. The duplicate seed uses only visibility, before either selector runs."""
    scenes.props((*scenes.WIDER,*scenes.RELEASE))
    pairs = (("cup","bucket"),("water bottle","vase"),("sponge","brick"),("bottle","jar"),("tape roll","bracelet"))
    rows = []
    for i,(name,lookalike) in enumerate(pairs):
        seed = 60007000+100*i
        scene = dict(seed=seed,layout=("tabletop","pantry")[i%2],wide=False,station="kitchen",
                     categories=[name,"fish","apple"],object=name,duplicate=None)
        rows.extend(dict(scene,kind=kind,query=query) for kind,query in (
            ("present",name),("lookalike",lookalike),("absent","wrench")))
        for offset in range(1,45):
            pair = dict(scene,seed=seed+offset,duplicate=name,kind="duplicate",query=name)
            if scenes.clear_copies(scenes.frame(pair)[4],name):
                rows.append(pair)
                break
        else:
            raise RuntimeError("No clear pair of "+name)
    return rows


def jobs(split):
    if split=="release-controls":
        return release_controls()
    if split in SPLITS:
        plan = json.loads(SPLITS[split][0].read_text())
        scenes.props(plan["lookalikes"])
        rows = []
        for job in plan["scenes"]:
            if job["duplicate"]:
                rows.append(dict(job,query=job["object"],kind="duplicate"))
            else:
                rows += [dict(job,query=job["object"],kind="present"),
                         dict(job,query=plan["lookalikes"][job["object"]],kind="lookalike")]
                if job.get("absent"):
                    rows.append(dict(job,query=job["absent"],kind="absent"))
        return rows
    if split=="regression":
        plan = json.loads(Path(__file__).with_name("manipulation-split.json").read_text())
        part,rows = plan["held_out"],[]
        names = list(dict.fromkeys(n for g in part["objects"] for n in g))
        for group in part["objects"]:
            for name in group:
                for k in range(part["scenes_per_object"]):
                    seed = part["first_seed"]+len(rows)//2
                    job = dict(seed=seed,layout=plan["layouts"][k%2],wide=k%4>=2,station="kitchen",categories=group,
                               duplicate=None,object=name)
                    missing = [n for n in names if n not in group]
                    rows += [dict(job,query=name,kind="present"),dict(job,query=missing[seed%len(missing)],kind="absent")]
        return rows
    scenes.props(scenes.DEVELOPMENT)
    rows = []
    for job in scenes.development()[::3]:
        kind = job["duplicate"] or job["categories"][0]
        name = next((k for k in scenes.DEVELOPMENT if scenes.asset(k)==kind),kind)
        rows.append(dict(job,object=name,query=name,kind="duplicate" if job["duplicate"] else "present"))
    return rows


def run(job):
    from pipeline.training import semantic_perception, semantic_scene, vision_manipulation
    if not hasattr(semantic_scene,"_plain"):
        semantic_scene._plain = semantic_scene.scene
        semantic_perception._plain = semantic_perception.SemanticTracker.recognize
        semantic_perception._closer = getattr(semantic_perception.SemanticTracker,"look_closer",None)
    seen = {}

    def note(self, start):
        """The evaluator's note of what was chosen, read from the render after the selector has decided."""
        seen["recognition_seconds"] = round(seen.get("recognition_seconds",0.)+time.time()-start,2)
        if self.grasp_cloud is not None:
            shown,truth = scenes.frame(job)[2],scenes.frame(job)[4]
            class Chosen:
                grasp_cloud = self.grasp_cloud
            index = scenes.owner(Chosen,shown,seen["camera"])
            seen["picked"] = truth["names"][index] if index>=0 else "background"

    def recognize(self, rgb, depth, t, camera):
        fresh = self.selection is None and self.error is None
        start = time.time()
        semantic_perception._plain(self,rgb,depth,t,camera)
        if fresh:
            seen["camera"] = camera
            note(self,start)

    def look_closer(self, rgb, depth, camera):
        start = time.time()
        semantic_perception._closer(self,rgb,depth,camera)
        note(self,start)

    semantic_scene.scene = lambda seed,**options:scenes.arrange(semantic_scene._plain(seed,**options),job)
    semantic_perception.SemanticTracker.recognize = recognize
    if semantic_perception._closer is not None:
        semantic_perception.SemanticTracker.look_closer = look_closer
    semantic_perception.SELECTOR = job["selector"]
    start = time.time()
    truth = scenes.frame(job)[4]
    try:
        result = vision_manipulation.run("Pick up the "+job["query"],seed=job["seed"],layout=job["layout"],
                                         categories=job["categories"],station=job["station"])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,failure_code="error",reason=repr(exc),success=False,steps=0,picked=None)
    seen.pop("camera",None)
    evidence,recognition = result.get("evidence") or {},result.get("recognition") or {}
    return dict(job,**seen,success=bool(result["success"]),failure_code=result["failure_code"],reason=result["reason"],
                steps=result["commanded_control_steps"],truth=truth,
                recognition={k:recognition.get(k) for k in ("status","branch","confidence","similarity","margin",
                                                           "nearest_name","copies","looks")},
                touched_other=bool(evidence.get("distractor_contact")),seconds=round(time.time()-start,1))


def wilson(k, n, z=1.96):
    if not n:
        return [0.,1.]
    p,d = k/n,1+z*z/n
    c,h = (p+z*z/(2*n))/d,z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(c-h,3),round(c+h,3)]


def mcnemar(b, c):
    n = b+c
    return 1. if not n else min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n)


MEASURES = {
    "correct_selection":lambda r:r["kind"]=="present" and r.get("picked")==r["object"],
    "false_refusal":lambda r:r["kind"]=="present" and not r.get("picked") and r["failure_code"]!="unsure",
    "asked_a_question":lambda r:r["failure_code"]=="unsure",        # neither a success nor a wrong motion
    "wrong_selection":lambda r:bool(r.get("picked")) and (r["kind"]!="present" or r["picked"]!=r["object"]),
    "arm_moved_wrongly":lambda r:r["steps"]>0 and (r["kind"]!="present" or r.get("picked")!=r["object"]),
    "verified_lift":lambda r:r["kind"]=="present" and r["success"],
    "saved_wrongly":lambda r:r["kind"]!="present" and r["success"],
}


def summarize(rows):
    selectors = sorted({r["selector"] for r in rows})
    out = {}
    for kind in ("all",*sorted({r["kind"] for r in rows})):
        table = {}
        for name,measure in MEASURES.items():
            values = {s:{(r["seed"],r["query"]):bool(measure(r)) for r in rows
                         if r["selector"]==s and kind in ("all",r["kind"])} for s in selectors}
            if not any(any(v.values()) for v in values.values()):
                continue
            entry = {s:[sum(v.values()),len(v),wilson(sum(v.values()),len(v))] for s,v in values.items()}
            if len(selectors)==2:
                a,b = (values[s] for s in selectors)
                both = a.keys()&b.keys()
                only = [sum(a[k] and not b[k] for k in both),sum(b[k] and not a[k] for k in both)]
                entry.update(pairs=len(both),only=dict(zip(selectors,only)),p=round(mcnemar(*only),5))
            table[name] = entry
        table["outcomes"] = {s:dict(Counter(r["failure_code"] or "lifted" for r in rows
                                            if r["selector"]==s and kind in ("all",r["kind"]))) for s in selectors}
        out[kind] = table
    return out


def together(split):
    """Decisions only: every object of a scene named at once, one of them swapped for an absent one, and shown objects."""
    from pipeline.training import semantic_model, semantic_perception, semantic_ranking as ranking
    model,plan = semantic_model.load(),{(j["seed"],j["kind"]):j for j in jobs(split)}
    views,count,spelled = [],{},lambda asset:asset.removeprefix("local-").replace("-"," ")

    def tally(group, outcome):
        count.setdefault(group,Counter())[outcome] += 1

    def find(view, names):
        if hasattr(ranking,"locate"):
            return {n:c for n,(c,_) in ranking.locate(view["found"],names,*view["seen"],model,**view["closer"]).items()}
        return {n:ranking.select(view["found"],n,*view["seen"],model)[0] for n in names}

    # Old comparison checkouts predate the selector-specific discovery path.
    discover = getattr(semantic_perception,"calibrated_candidates",semantic_perception.discover_candidates)
    for (seed,kind),job in sorted(plan.items()):
        if kind!="present":
            continue
        rgb,depth,shown,camera,truth = scenes.frame(job)
        found = discover(rgb,depth,camera)
        closer = {}
        if hasattr(ranking,"closer_views"):
            fine = scenes.frame(job,8)
            closer = dict(closer=(fine[0],fine[1],fine[3]))
        named = [spelled(n) for n in truth["names"]]
        view = dict(seen=(rgb,depth,camera),closer=closer,found=found,names=named,seed=seed,
                    kinds=[named[i] if (i:=scenes.owner(c,shown,camera))>=0 else None for c in found])
        views.append(view)
        own = {id(c):k for c,k in zip(found,view["kinds"])}
        done = find(view,named)
        right = sum(c is not None and own[id(c)]==n for n,c in done.items())
        wrong = any(c is not None and own[id(c)]!=n for n,c in done.items())
        tally("all present","one wrong" if wrong else f"{right} of {len(named)} right")
        for i in range(len(named)):
            for name in {plan[seed,"lookalike"]["query"],plan[seed,"absent"]["query"]}:
                if name not in named:
                    done = find(view,[*named[:i],name,*named[i+1:]])
                    tally("one absent","would move" if all(c is not None for c in done.values()) else "refused")
    if not hasattr(ranking,"example"):
        return count
    rng = np.random.default_rng(0)
    for kind in sorted({n for v in views for n in v["names"]}):
        places = [(v,c) for v in views for c,k in zip(v["found"],v["kinds"]) if k==kind and len(c.grasp_cloud[0])>=100]
        for size in (1,3):
            if len(places)<=size:
                tally(f"shown {size}, too few pictures",kind)
                continue
            chosen = [places[i] for i in rng.choice(len(places),size,replace=False)]
            pictures = [ranking.example(c,*v["seen"],model,**v["closer"]) for v,c in chosen]
            for v in views:
                if v["seed"] not in {u["seed"] for u,_ in chosen}:
                    c = ranking.select(v["found"],kind,*v["seen"],model,examples=pictures,**v["closer"])[0]
                    got = "refused" if c is None else "right" if dict(zip(map(id,v["found"]),v["kinds"]))[id(c)]==kind else "wrong"
                    tally(f"shown {size}, "+("present" if kind in v["names"] else "absent"),got)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("development",*SPLITS,"regression","release-controls"),default="development")
    parser.add_argument("--selectors",nargs="+",choices=("cascade","calibrated"),default=["cascade","calibrated"])
    parser.add_argument("--out",type=Path,help="JSON lines file; finished cases are kept on restart")
    parser.add_argument("--name",help="label for these rows, when comparing checkouts")
    parser.add_argument("--together",action="store_true")
    parser.add_argument("--write-split",action="store_true")
    args = parser.parse_args()
    if args.write_split:
        return write_split(*SPLITS[args.split])
    if args.out is None:
        parser.error("--out is required")
    if args.together:
        args.out.write_text(json.dumps(together(args.split),indent=1)+"\n")
        return print(args.out.read_text())
    key = lambda r:(r["seed"],r["query"],r["selector"])
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {key(r) for r in rows}
    with args.out.open("a") as stream:
        for job in jobs(args.split):
            for selector in args.selectors:
                task = dict(job,selector=args.name or selector)
                if key(task) not in done:
                    rows.append(dict(run(dict(job,selector=selector)),selector=task["selector"]))
                    stream.write(json.dumps(rows[-1])+"\n")
                    stream.flush()
    print(json.dumps(summarize(rows),indent=1))


if __name__=="__main__":
    main()
