"""Generate a portable local comparison from the actual masks and collision tests."""
import json
from pathlib import Path

import numpy as np

from .partial_scan import rectangles, rescan_regions, scenarios
from .rescan_views import DepthRoom, predict_views, survey
from .rescan_pose import PoseBounds, register_band, survey_views


def boxes(mask):
    return [[int(l),int(len(mask)-t),int(r-l),int(t-b)] for l,r,b,t in rectangles(mask)]


def comparison(directory):
    cases={}
    old_rooms={}
    for xs,ys,truth,hidden,blocked,free,paths,obstruction,floor in scenarios(include_reference_floor=True):
        missing=round(100*hidden.mean())
        with np.load(directory/f"missing-{missing}"/"proposals.npz",allow_pickle=False) as source:
            samples=source["proposedFree"]
            if (not np.array_equal(source["observedFree"],free) or
                    not np.array_equal(source["observedOccupied"],blocked) or
                    np.any(samples[:,blocked]) or not np.all(samples[:,free])):
                raise ValueError("The proposals do not match the measured cells.")
        # Select the central 1.85 m route by its footprint, independent of ordering.
        x,y=np.meshgrid(xs,ys)
        mask=(np.abs(x-2.02)<=.276)&(y>=-.91-.276)&(y<=1.85+.276)
        hit=next(hit for route,hit in paths if np.array_equal(route,mask))
        if not obstruction:
            (l,b,r,t),=rescan_regions(mask,free,blocked,xs,ys)["regions"]
            cases[missing]=dict(known=boxes(blocked),unknown=boxes(~(blocked|free)),
                route=boxes(mask),rescan=boxes(mask&~(blocked|free)),
                size=f"{r-l:.2f} × {t-b:.2f} m",truth=boxes(truth),baseHit=hit,
                samples=[dict(extra=boxes(~s&~blocked),clear=bool(s[mask].all())) for s in samples])
        else:
            cases[missing].update(obstacle=boxes(truth&hidden&mask),hit=hit)
        views=survey_views(xs,truth,floor,42)
        reports={}
        for mode in ("fixed_gap","new_view"):
            measured,solid,conflict=register_band(views,hidden,free,blocked,mode,PoseBounds())
            if conflict.any():
                raise ValueError("Rescan conflicts with the original kitchen.")
            remaining=mask & ~(measured|solid)
            status=rescan_regions(mask,measured,solid,xs,ys)["status"]
            reports[mode]=dict(known=boxes(solid),unknown=boxes(~(measured|solid)),
                               rescan=boxes(remaining),status=status,
                               area=round(float(remaining.sum())*.0025,3))
        # Rank only from the measured map. Project separate simulated depth
        # returns onto the requested footprint, keeping all other cells intact.
        predictions=predict_views(xs,ys,free,blocked,hidden)
        sensor=DepthRoom(xs,ys,floor,truth)
        if not obstruction:
            old_rooms[missing]=sensor
        positions=[]
        def point(x,y,_):
            return [round(float((x-xs[0])/.05+.5),2),round(float((ys[-1]-y)/.05+.5),2)]
        def record(clear,walls,view):
            positions.append(point(*view.eye))
            remaining=mask&~(clear|walls)
            reports[f"camera_{len(positions)}"]=dict(
                known=boxes(walls),unknown=boxes(~(clear|walls)),rescan=boxes(remaining),
                status=rescan_regions(mask,clear,walls,xs,ys)["status"],
                area=round(float(remaining.sum())*.0025,3),eyes=positions.copy(),aim=point(*view.aim))
        survey(mask,free,blocked,predictions,sensor.observe,budget=2,record=record)
        reports.setdefault("camera_2",reports["camera_1"])
        for mode in ("stale_once","stale_all"):
            snapshots=[]
            def observe(view):
                stale=not snapshots or mode=="stale_all"
                return (old_rooms[missing] if stale else sensor).observe(view)
            status,steps=survey(mask,free,blocked,predictions,observe,budget=8,corroborate=True,
                                record=lambda f,b,v: snapshots.append((f,b)))
            # A conflict leaves the last trusted map untouched. Plot the
            # disagreeing position too, even though its cells were rejected.
            clear,walls=snapshots[-1] if snapshots else (free,blocked)
            remaining=mask&~(clear|walls)
            reports[mode]=dict(known=boxes(walls),unknown=boxes(~(clear|walls)),
                               rescan=boxes(remaining),status=status,
                               area=round(float(remaining.sum())*.0025,3),
                               eyes=[point(*step["eye"]) for step in steps],
                               aim=point(*steps[0]["aim"]))
        cases[missing]["withObstacle" if obstruction else "withoutObstacle"]=reports
    return cases


def write_report(directory):
    template=Path(__file__).with_name("scan_report.html").read_text()
    data=json.dumps(comparison(directory),separators=(",",":"))
    (directory/"comparison.html").write_text(template.replace("/*SCAN_DATA*/",data))
