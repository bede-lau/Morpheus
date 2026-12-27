"""Evaluate targeted rescans with a simulated, registered measurement source."""
import json
import numpy as np

from .partial_scan import scenarios


class RegistrationConflict(ValueError):
    """Observed labels disagree at a registered location."""


def request_patch(route,free,blocked):
    """Ask for missing route cells only. A known obstruction already vetoes it."""
    if (route&blocked).any():
        return np.zeros_like(route)
    return route&~(free|blocked)


def integrate(free,blocked,patch,new_free,new_blocked):
    """Contradictions require review. Missing measurements remain unknown."""
    masks=(free,blocked,patch,new_free,new_blocked)
    if any(m.dtype!=bool or m.shape!=free.shape for m in masks):
        raise ValueError("All masks must be registered boolean grids.")
    if np.any((free&blocked) | (patch&((new_free&new_blocked)|(free&new_blocked)|(blocked&new_free)))):
        raise RegistrationConflict("Conflicting measurements. Recheck scan registration.")
    return free|(new_free&patch),blocked|(new_blocked&patch)


def experiment():
    rows=[]
    for xs,ys,truth,hidden,blocked,free,paths,obstruction,floor in scenarios(include_reference_floor=True):
        for mode in ("full_patch","missing_strip"):
            areas=[]
            accepted=collisions=0
            for route,hit in paths:
                patch=request_patch(route,free,blocked)
                if patch.any():
                    areas.append(round(float(patch.sum())*.0025,4))
                # Only the simulated sensor sees withheld data. The interrupted
                # condition omits a 5 cm column through each requested patch.
                seen=patch.copy()
                if mode=="missing_strip" and seen.any():
                    column=np.flatnonzero(seen.any(axis=0))
                    seen[:,column[len(column)//2]]=False
                updated,walls=integrate(free,blocked,patch,seen&floor&~truth,seen&truth)
                if updated[route].all() and not (walls&route).any():
                    accepted+=1
                    collisions+=int(hit)
            rows.append(dict(missingPercent=round(float(hidden.mean())*100),
                        addedObstacle=obstruction,mode=mode,tested=len(paths),requested=len(areas),
                        medianRequestedM2=round(float(np.median(areas)),4),maxRequestedM2=max(areas),
                        accepted=accepted,collisions=collisions,
                        clearRejected=sum(not hit for _,hit in paths)-(accepted-collisions)))
    return rows


if __name__=="__main__":
    print(json.dumps(experiment(),indent=2))
