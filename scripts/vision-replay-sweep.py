"""Measure how far the near-repeat heuristic generalizes on archived live RGB."""
import argparse
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import decode_color
from pipeline.training.vision_api import FrameHistory


def recordings(file):
    if file.suffix=='.npz':
        with np.load(file,allow_pickle=False) as data:
            views=json.loads(str(data['metadata']))['views']
            for i,(_,_,view,_) in enumerate(views):
                if view!='reference':
                    yield i,decode_color(data[f'jpeg{i}'].tobytes())
        return
    samples=json.loads(file.read_text())
    rows=json.loads(file.with_suffix('.json').read_text())
    if len(rows)!=len(samples) or any(outage for _,outage in samples):
        raise ValueError("Choose a fresh camera recording with one response per image")
    # Fixed positions along the walk, without any selection by detector score.
    walking=[i for i,row in enumerate(rows) if row['state']=='tracking']
    if len(walking)<10:
        raise ValueError("Need ten live tracking images per walk")
    for index in np.linspace(0,len(walking)-1,10,dtype=int):
        i=walking[index]
        yield i,decode_color(base64.b64decode(samples[i][0]))


def sweep(files,seed=0):
    groups={}
    for file in files:
        # Independent lighting, angle and material archives use unseen settings.
        holdout=file.suffix=='.npz'
        sigmas=(5,8,11) if holdout else (0,3,6,9)
        qualities=(55,80,92) if holdout else (50,60,72,85,94)
        for i,original in recordings(file):
            source=np.asarray(original)
            rng=np.random.default_rng(seed+i)
            noise=rng.normal(size=source.shape).astype('f')
            for sigma in sigmas:
                noisy=Image.fromarray(np.clip(np.rint(source+sigma*noise),0,255).astype(np.uint8))
                for quality in qualities:
                    buf=io.BytesIO()
                    noisy.save(buf,'JPEG',quality=quality)
                    history=FrameHistory()
                    assert not history.repeated(dict(fov=70),original,b'prior',[])
                    stale=decode_color(buf.getvalue())
                    detected=history.repeated(dict(fov=69.88),stale,b'fresh',[])
                    groups.setdefault((sigma,quality),[]).append(detected)
    return [dict(sigma=s,quality=q,detected=sum(scores),tested=len(scores))
            for (s,q),scores in sorted(groups.items())]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('samples',type=Path,nargs='+')
    parser.add_argument('--seed',type=int,default=0,help='Offset for independent noise realizations')
    args=parser.parse_args()
    print(json.dumps(sweep(args.samples,args.seed),indent=2))
