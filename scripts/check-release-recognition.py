#!/usr/bin/env python3
"""Compare two versions of pipeline/training/semantic_ranking.npz on scenes of the first release that neither was fitted on.

The kinds of object were trained on, only the scenes are new, so this says nothing about unfamiliar objects.

The rule, written before the new file was fitted. Keep the new file only if:
1. bottle and tape roll are each found at least as often as the cup is with the old file;
2. no other thing of the release is found less often than with the old file;
3. no more requests for something absent start a motion than with the old file.

    MORPHEUS_SIGLIP_DEVICE=mps python scripts/check-release-recognition.py OLD.npz NEW.npz
"""
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import recognition_scenes as scenes
import numpy as np

from pipeline.training import semantic_model, semantic_ranking as ranking

spec = importlib.util.spec_from_file_location("calibrate_recognition",Path(__file__).with_name("calibrate-recognition.py"))
calibrate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibrate)


def load(path):
    ranking.CALIBRATION = Path(path)
    ranking.calibration.cache_clear()
    return ranking.calibration()


def answers(rows, asked, text, fitted):
    """What the robot does for each request by name: the closer picture is used only if the first look finds nothing."""
    looks = calibrate.prepare(rows,fitted)
    for n,name,kind in asked:
        for closer in (0,1):
            index,status,_ = ranking.decide(name,text[name],*looks[n][closer],rows[n]["pixels"],fitted,closer=bool(closer),
                                            modifier=text.get(ranking.describing_word(name)))
            if index is not None:
                break
        yield n,name,kind,None if index is None else str(rows[n]["kinds"][index]),status


def compare(rows, model, files, more=()):
    names,text,encoded = calibrate.words(model,ranking.rivals(),more)
    asked = calibrate.requests(rows,names,np.stack([text[n] for n in names]))
    report = {}
    for label,path in files.items():
        found,wrong,absent = defaultdict(Counter),[],Counter()
        for n,name,kind,got,status in answers(rows,asked,text,load(path)):
            row = rows[n]
            if kind=="present":
                raw = next(k for k in (c.removeprefix("local-").replace("-"," ") for c in row["categories"]) if scenes.SPOKEN.get(k,k)==name)
                found[raw]["asked"] += 1
                found[raw]["right" if got==name else "another object" if got else status] += 1
                if got and got!=name:
                    wrong.append((row["seed"],name,kind,got))
            else:
                kind = kind if kind!="duplicate" or scenes.clear_copies(row["truth"],name) else "one copy mostly hidden"
                absent[kind] += 1
                if got:
                    wrong.append((row["seed"],name,kind,got))
        report[label] = dict(found={k:dict(v) for k,v in sorted(found.items())},asked=dict(absent),
                             moved=dict(Counter(kind for _,_,kind,_ in wrong)),wrong=wrong)
    return report


def verdict(old, new):
    def share(report, *kinds):
        rows = [report["found"][k] for k in kinds if k in report["found"]]
        return sum(r.get("right",0) for r in rows)/sum(r["asked"] for r in rows)
    def absent(report):
        return sum(report["moved"].get(k,0) for k in ("near name","other name"))
    cup = share(old,"cup","room cup")
    others = [k for k in scenes.RELEASE if k not in ("bottle","tape roll")]
    return {"found as often as the cup was":{k:share(new,k)>=cup for k in ("bottle","tape roll")},
            "not found less often":{k:share(new,k)>=share(old,k) for k in others},
            "no more motions for absent things":absent(new)<=absent(old)}


def main():
    files = dict(zip(("old","new"),sys.argv[1:3],strict=True))
    scenes.props((*scenes.WIDER,*scenes.RELEASE))
    model = semantic_model.load()
    rows = calibrate.embed(scenes.release(240,scenes.FIRST_RELEASE_TEST_SEED),model)
    report = compare(rows,model,files)
    print(json.dumps(dict(report,scenes=len(rows),verdict=verdict(report["old"],report["new"])),indent=1))


if __name__=="__main__":
    main()
