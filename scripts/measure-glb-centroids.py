"""Report centroid-vs-area-quadrature color error without changing the renderer."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glbs", type=Path, nargs="+")
    args = parser.parse_args()
    tool = runpy.run_path(str(Path(__file__).with_name("convert-glb-face-swatches.py")))
    lattice = np.array([(i,j,12-i-j) for i in range(13) for j in range(13-i)]) / 12
    for path in args.glbs:
        faces, uv, pixels, factor = tool["read"](path)
        centroid = tool["sample"](uv.mean(axis=1), pixels, factor)
        averages = []
        for start in range(0,len(uv),1024):
            coords = np.einsum("ij,fjk->fik",lattice,uv[start:start+1024])
            averages.append(tool["sample"](coords,pixels,factor).mean(axis=1))
        averaged = np.concatenate(averages)
        error = np.linalg.norm(centroid-averaged,axis=1)
        weights = tool["areas"](faces)
        print(json.dumps(dict(asset=str(path),samples_per_face=len(lattice),
                             weighted_rgb_error=float(np.average(error,weights=weights)),
                             p95_rgb_error=float(np.percentile(error,95)),
                             area_above_32=float(np.average(error>32,weights=weights)),
                             centroid_dark_area=tool["dark_area"](faces,centroid),
                             quadrature_dark_area=tool["dark_area"](faces,averaged))),flush=True)


if __name__ == "__main__":
    main()
