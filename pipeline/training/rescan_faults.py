"""Counterfactual MuJoCo depth tests for an obstacle missing from a rescan."""
import json

from .partial_scan import scenarios
from .rescan_views import DepthRoom, predict_views, survey


def experiment(budget=8):
    rows=[]
    baseline={}
    for xs,ys,truth,hidden,blocked,free,paths,added,floor in scenarios(include_reference_floor=True):
        missing=round(float(hidden.mean())*100)
        predictions=predict_views(xs,ys,free,blocked,hidden)
        room=DepthRoom(xs,ys,floor,truth)
        current={v:room.observe(v) for v in predictions}
        if not added:
            baseline[missing]=current
        # A faulty frame is an actual rendering of the same view before
        # the extra obstacle appeared. Only this sensor knows both rooms.
        old=baseline[missing]
        assert old.keys()==current.keys()
        for mode in ("fresh","first_stale","always_stale"):
            for corroborate in (False,True):
                row=dict(missingPercent=missing,addedObstacle=added,mode=mode,
                         corroborate=corroborate,budget=budget,tested=len(paths),
                         clear=0,blocked=0,unknown=0,conflict=0,contactsAccepted=0,
                         clearRejected=0,viewsUsed=0)
                for route,hit in paths:
                    count=0
                    def observe(view):
                        nonlocal count
                        count+=1
                        stale=mode=="always_stale" or (mode=="first_stale" and count==1)
                        return (old if stale else current)[view]
                    status,steps=survey(route,free,blocked,predictions,observe,budget,
                                        corroborate=corroborate)
                    row[status]+=1
                    row["contactsAccepted"]+=int(status=="clear" and hit)
                    row["clearRejected"]+=int(status!="clear" and not hit)
                    row["viewsUsed"]+=len(steps)
                rows.append(row)
    return rows


if __name__=="__main__":
    print(json.dumps(experiment(),indent=2))
