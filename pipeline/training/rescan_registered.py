"""Evaluate actual MuJoCo viewpoint selection with imperfect map registration."""
import json
import numpy as np

from .partial_scan import scenarios
from .rescan_pose import PoseBounds, consensus, sensor
from .rescan_views import DepthRoom, predict_views, survey


def registered(image, radii):
    """Only unanimous evidence over every admissible source pixel counts."""
    if image.shape!=radii[0].shape or image.shape!=radii[1].shape or not np.isin(image,[0,1,2]).all():
        raise ValueError("Expected a registered depth-label grid.")
    return consensus(image==1,radii),consensus(image==2,radii)


def experiment(seeds=range(42,47)):
    results=[]
    limits=PoseBounds()
    for xs,ys,truth,hidden,blocked,free,paths,added,floor in scenarios(include_reference_floor=True):
        # Predictions derive solely from the same partial map in both rooms.
        predictions=predict_views(xs,ys,free,blocked,hidden)
        room=DepthRoom(xs,ys,floor,truth)
        measured={v:room.observe(v) for v in predictions}
        radii=limits.radii(hidden.shape)
        conservative={v:consensus(mask,radii) for v,mask in predictions.items()}
        for seed in seeds:
            rng=np.random.default_rng(seed)
            samples={}
            gap={}
            for view,(ground,wall) in measured.items():
                pose=(rng.uniform(-2,2),rng.uniform(.98,1.02),*rng.uniform(-1,1,2))
                labels=np.where(wall,2,np.where(ground,1,0))
                labels[rng.random(hidden.shape)<.015]=0
                samples[view]=registered(sensor(labels,*pose),radii)
                labels[:,np.argmin(abs(xs-2.02))]=0
                gap[view]=registered(sensor(labels,*pose),radii)
            for mode,rank,views,budget in (
                ("nominal",predictions,samples,3),
                ("bounded",conservative,samples,3),
                ("more_views",conservative,samples,8),
                ("blind_strip",conservative,gap,8)):
                row=dict(seed=seed,missingPercent=int(100*hidden.mean()),addedObstacle=added,
                         mode=mode,budget=budget,tested=len(paths),clear=0,blocked=0,
                         conflict=0,unknown=0,contactsAccepted=0,viewsUsed=0)
                for route,hit in paths:
                    status,steps=survey(route,free,blocked,rank,views.__getitem__,budget)
                    row[status]+=1
                    row["viewsUsed"]+=len(steps)
                    row["contactsAccepted"]+=int(status=="clear" and hit)
                results.append(row)
    return results


if __name__=="__main__":
    print(json.dumps(experiment(),indent=2))
