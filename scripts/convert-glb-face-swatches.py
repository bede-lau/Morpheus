#!/usr/bin/env python3
"""Offline Z-up GLB to validated C392 face-swatch prop; requires the runtime on PYTHONPATH."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys

try:
    import fast_simplification
    import numpy as np
    from PIL import Image
    from scipy.spatial import cKDTree
    import trimesh
except ImportError as exc:
    raise SystemExit(f"Missing dependency ({exc}); install numpy Pillow scipy trimesh fast_simplification") from exc


C431 = runpy.run_path(str(Path(__file__).with_name("convert-glb-yup.py")))
ROTATION = C431["Z_TO_Y"]
MAX_FACES = 10_000
SWATCH = 8
# Distances use source longest-axis units; colors use 8-bit sRGB.
SURFACE_P95 = .01
SURFACE_MAX = .05
COLOR_TOLERANCE = 32.
COLOR_OUTLIER_FRACTION = .05
DARK_AREA_EXCESS = .005
RENDER_COLOR_DELTA = 15.
RENDER_DARK_EXCESS = .01
RENDER_MASK_IOU = .90
MAX_TRANSFER_NEIGHBORS = 262_144
QUADRATURE = np.array(((1/3,1/3,1/3), (.059715872,.470142064,.470142064),
                       (.470142064,.059715872,.470142064), (.470142064,.470142064,.059715872),
                       (.797426985,.1012865075,.1012865075), (.1012865075,.797426985,.1012865075),
                       (.1012865075,.1012865075,.797426985)))
WEIGHTS = np.array((.225,.1323941527,.1323941527,.1323941527,.1259391805,.1259391805,.1259391805))


def read(path, y_up=False):
    if path.stat().st_size > C431["MAX_BYTES"]:
        raise ValueError("Input exceeds the offline GLB byte limit")
    return read_bytes(path.read_bytes(),y_up)


def read_bytes(data, y_up=False):
    doc, blob = C431["read_glb"](data)
    C431["_uris"](doc)
    if doc.get("animations") or doc.get("skins") or doc.get("extensionsRequired"):
        raise ValueError("Expected uncompressed static GLB; unpack required extensions first")
    mesh, world = C431["_mesh_world"](doc)
    prim, = doc["meshes"][mesh]["primitives"]
    if prim.get("mode", 4) != 4 or prim.get("targets"):
        raise ValueError("Expected a static triangle list")
    pbr = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
    tex = pbr["baseColorTexture"]
    if tex.get("extensions"):
        raise ValueError("Unsupported base-color texture transform")
    info = doc["images"][doc["textures"][tex["index"]]["source"]]
    _, data = C431["_view"](doc, blob, info["bufferView"])
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        if max(image.size) > 8192 or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Unsupported atlas dimensions or animation")
        pixels = np.asarray(image.convert("RGB"))
    read = lambda attr: C431["accessor"](doc, blob, attr)
    attrs = prim["attributes"]
    pos = read(attrs["POSITION"]) @ world[:3, :3].T + world[:3, 3]
    uv = read(attrs[f"TEXCOORD_{tex.get('texCoord', 0)}"])
    indices = read(prim["indices"]).astype(int).reshape(-1,3) if "indices" in prim else np.arange(len(pos)).reshape(-1,3)
    if len(pos) != len(uv) or indices.min() < 0 or indices.max() >= len(pos):
        raise ValueError("Invalid face or UV indices")
    if np.linalg.det(world[:3,:3]) < 0:
        indices = indices[:, ::-1]
    if y_up:
        pos = pos @ ROTATION
    triangles, coords = pos[indices], uv[indices]
    factor = np.asarray(pbr.get("baseColorFactor", [1,1,1,1]), dtype=float)[:3]
    if not all(np.isfinite(a).all() for a in (triangles, coords, factor)) or not np.all((0 <= factor) & (factor <= 1)):
        raise ValueError("Invalid positions, UVs or material")
    valid = areas(triangles) > 0
    if not valid.any():
        raise ValueError("No nondegenerate triangles")
    return triangles[valid], coords[valid], pixels, factor


def areas(triangles):
    return np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                                   triangles[:,2]-triangles[:,0]), axis=1) / 2


def sample(uv, pixels, factor):
    h,w = pixels.shape[:2]
    xy = ((uv % 1) * (w,h)).astype(int)
    return pixels[xy[...,1],xy[...,0]] * factor


class Surface:
    def __init__(self, faces, *, max_neighbors=None):
        self.faces = faces
        self.max_neighbors = max_neighbors
        centers = faces.mean(axis=1)
        radius = np.linalg.norm(faces - centers[:,None], axis=-1).max(axis=1)
        self.centers = cKDTree(centers)
        bands = np.frexp(radius)[1]
        self.groups = []
        for band in np.unique(bands):
            ids = np.flatnonzero(bands == band)
            self.groups.append((cKDTree(centers[ids]), ids, radius[ids].max()))

    def closest(self, points):
        results, distances, matches = [], [], []
        for start in range(0, len(points), 1024):
            p = points[start:start+1024]
            idx = self.centers.query(p)[1]
            best = trimesh.triangles.closest_point(self.faces[idx], p)
            bound = np.linalg.norm(best - p, axis=1)
            for tree, ids, radius in self.groups:
                # A closer triangle must have its center within bound + its radius.
                reach = bound + radius + 1e-12
                if self.max_neighbors is not None and tree.query_ball_point(p,reach,return_length=True).sum()>self.max_neighbors:
                    raise ValueError("Source alignment query exceeds the offline neighborhood budget.")
                neighbors = tree.query_ball_point(p, reach)
                count = np.fromiter(map(len, neighbors), int)
                if count.sum() == 0:
                    continue
                pidx = np.repeat(np.arange(len(p)), count)
                fidx = ids[np.concatenate(neighbors).astype(int)]
                q = trimesh.triangles.closest_point(self.faces[fidx], p[pidx])
                dist = np.linalg.norm(q - p[pidx], axis=1)
                order = np.lexsort((dist, pidx))
                first = order[np.r_[True, np.diff(pidx[order]) != 0]]
                improved = first[dist[first] < bound[pidx[first]]]
                rows = pidx[improved]
                best[rows], bound[rows], idx[rows] = q[improved], dist[improved], fidx[improved]
            results.append(best)
            distances.append(bound)
            matches.append(idx)
        return np.concatenate(results), np.concatenate(distances), np.concatenate(matches)


def original_colors(surface, points, uv, pixels, factor):
    hit, distance, face = surface.closest(points)
    weights = trimesh.triangles.points_to_barycentric(surface.faces[face], hit)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid closest-point barycentrics")
    coords = np.einsum("ni,nij->nj", weights, uv[face])
    return sample(coords, pixels, factor), distance


def pack(faces, colors):
    if not 0 < len(faces) <= MAX_FACES or len(colors) != len(faces):
        raise ValueError("Cannot pack more than 10,000 face swatches")
    side = int(np.ceil(np.sqrt(len(faces)))) * SWATCH
    cells = np.arange(len(faces))
    x,y = SWATCH*(cells % (side//SWATCH)), SWATCH*(cells // (side//SWATCH))
    image = np.zeros((side,side,3), np.uint8)
    for i, color in enumerate(colors):
        image[y[i]:y[i]+SWATCH,x[i]:x[i]+SWATCH] = color
    tex = np.repeat((np.stack((x,y),axis=1)+SWATCH/2)/side, 3, axis=0)
    blob, views, accessors = bytearray(), [], []

    def put(data):
        blob.extend(b"\0"*(-len(blob)%4))
        views.append(dict(buffer=0,byteOffset=len(blob),byteLength=len(data)))
        blob.extend(data)
        return len(views)-1

    def add(array, kind, component):
        accessors.append(dict(bufferView=put(array.tobytes()),componentType=component,
                              count=len(array),type=kind))
        return len(accessors)-1

    vertices = (faces.reshape(-1,3) @ ROTATION.T).astype("<f4")
    pos = add(vertices,"VEC3",5126)
    accessors[pos].update(min=vertices.min(axis=0).tolist(),max=vertices.max(axis=0).tolist())
    uv = add(tex.astype("<f4"),"VEC2",5126)
    ind = add(np.arange(len(vertices),dtype="<u2"),"SCALAR",5123)
    png = BytesIO()
    Image.fromarray(image).save(png,format="PNG")
    texture = put(png.getvalue())
    doc = dict(asset=dict(version="2.0"),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],
               meshes=[dict(primitives=[dict(attributes=dict(POSITION=pos,TEXCOORD_0=uv),
                                              indices=ind,material=0)])],
               materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))],
               textures=[dict(source=0)],images=[dict(bufferView=texture,mimeType="image/png")],
               accessors=accessors,bufferViews=views,buffers=[dict(byteLength=len(blob)+(-len(blob)%4))])
    return C431["write_glb"](doc, bytes(blob))


def simplify(faces, limit):
    vertices, index = np.unique(faces.reshape(-1,3),axis=0,return_inverse=True)
    index = index.reshape(-1,3)
    if len(index) > limit:
        vertices, index = fast_simplification.simplify(vertices,index,target_count=limit)
    result = vertices[index]
    result = result[areas(result) > 0]
    if not 0 < len(result) <= limit:
        raise ValueError("Simplifier failed the face budget")
    return result


def centers(faces):
    return np.einsum("ij,fjk->fik", QUADRATURE, faces).reshape(-1,3)


def distance_report(values):
    return dict(mean=float(values.mean()),p95=float(np.percentile(values,95)),sampled_max=float(values.max()))


def dark_area(geometry, colors):
    return float(np.average(colors.max(axis=1) <= 16, weights=areas(geometry)))


def render(faces, colors, origin, extent, angle):
    from pipeline.training.vision_camera import _draw

    yaw = np.deg2rad(angle)
    r = np.array([np.cos(yaw),np.sin(yaw),0.])
    h = np.array([-np.sin(yaw),np.cos(yaw),0.])
    f = np.cos(.58)*h - [0.,0.,np.sin(.58)]
    p = ((faces-origin)/extent) @ np.stack((r,-np.cross(r,f),f),axis=1)
    p[...,2] += 1.75
    depth = np.zeros((480,640))
    rgb = np.full((480,640,3),95,np.uint8)
    gx,gy = np.meshgrid(np.arange(640),np.arange(480),sparse=True)
    _draw(p,colors,depth,rgb,(520.,520.,320.,240.,gx,gy))
    return rgb, depth > 0


def audit(source, target, target_colors, images=None, source_surface=None):
    geometry,uv,pixels,factor = source
    lo,hi = geometry.min(axis=(0,1)),geometry.max(axis=(0,1))
    origin,extent = (hi+lo)/2,(hi-lo).max()
    source_surface = source_surface or Surface((geometry-origin)/extent)
    expected, d1 = original_colors(source_surface,(target.mean(axis=1)-origin)/extent,uv,pixels,factor)
    out = Surface((target-origin)/extent)
    d2 = out.closest((np.concatenate((geometry.mean(axis=1),np.unique(geometry.reshape(-1,3),axis=0)))-origin)/extent)[1]
    d1 = np.r_[d1,source_surface.closest((target.reshape(-1,3)-origin)/extent)[1]]
    error = np.linalg.norm(target_colors - expected,axis=-1)
    source_colors = sample(uv.mean(axis=1),pixels,factor).astype(np.uint8)
    source_dark,target_dark = dark_area(geometry,source_colors),dark_area(target,target_colors)
    renders = []
    for angle in (0,90,180,270):
        a,am = render(geometry,source_colors,origin,extent,angle)
        b,bm = render(target,target_colors,origin,extent,angle)
        overlap = am & bm
        if not overlap.any():
            raise ValueError("Matched renders do not overlap")
        mean_a,mean_b = a[am].mean(axis=0),b[bm].mean(axis=0)
        da,db = [(im[mask].max(axis=1)<=16).mean() for im,mask in ((a,am),(b,bm))]
        renders.append(dict(yaw=angle,mask_iou=float(overlap.sum()/(am|bm).sum()),
                            source_mean=mean_a.tolist(),target_mean=mean_b.tolist(),
                            color_delta=float(np.linalg.norm(mean_a-mean_b)),
                            source_dark_fraction=float(da),target_dark_fraction=float(db)))
        if images:
            for name, rgb in (("source",a),("target",b)):
                Image.fromarray(rgb).save(images/f"{name}-{angle}.png")
    return dict(target_to_source=distance_report(d1),source_to_target=distance_report(d2),
                mean_centroid_rgb_error=float(error.mean()),p95_centroid_rgb_error=float(np.percentile(error,95)),
                centroid_outlier_area=float(np.average(error>COLOR_TOLERANCE,weights=areas(target))),
                centroid_outlier_fraction=float(np.mean(error>COLOR_TOLERANCE)),
                source_dark_area=source_dark,target_dark_area=target_dark,renders=renders)


def validate(report):
    for direction in ("source_to_target","target_to_source"):
        row = report[direction]
        if row["p95"] > SURFACE_P95 or row["sampled_max"] > SURFACE_MAX:
            raise ValueError(f"{direction} alignment failed: {row}")
    if max(report["centroid_outlier_area"], report["centroid_outlier_fraction"]) > COLOR_OUTLIER_FRACTION:
        raise ValueError("Face centroid RGB error exceeded the allowed outlier fraction")
    if report["target_dark_area"] - report["source_dark_area"] > DARK_AREA_EXCESS:
        raise ValueError("Dark surface area increased beyond tolerance")
    for row in report["renders"]:
        if (row["color_delta"] > RENDER_COLOR_DELTA or row["mask_iou"] < RENDER_MASK_IOU
                or row["target_dark_fraction"]-row["source_dark_fraction"] > RENDER_DARK_EXCESS):
            raise ValueError(f"Matched render failed: {row}")


def transfer_colors(base, source, before):
    geometry,uv,pixels,factor = source
    lo,hi = base.min(axis=(0,1)),base.max(axis=(0,1))
    origin,extent = (lo+hi)/2,(hi-lo).max()
    bounds_error = float(np.max(np.abs([geometry.min(axis=(0,1))-lo,geometry.max(axis=(0,1))-hi]))/extent)
    if bounds_error>SURFACE_MAX:
        raise ValueError(f"Source bounds do not align with the base: {bounds_error:.4f}")
    surface = Surface((geometry-origin)/extent,max_neighbors=MAX_TRANSFER_NEIGHBORS)
    normalized = (base-origin)/extent
    colors,distances = original_colors(surface,normalized.mean(axis=1),uv,pixels,factor)
    reverse = Surface(normalized,max_neighbors=MAX_TRANSFER_NEIGHBORS).closest(
        ((geometry-origin)/extent).mean(axis=1))[1]
    stats = dict(bounds_error=bounds_error,bounds_limit=SURFACE_MAX,
                 median_limit=SURFACE_P95/2,p95_limit=SURFACE_P95)
    for direction,values in (("base_to_source",distances),("source_to_base",reverse)):
        stats[direction] = dict(median=float(np.median(values)),**distance_report(values))
        row = stats[direction]
        if row["median"]>stats["median_limit"] or row["p95"]>SURFACE_P95:
            raise ValueError(f"{direction} alignment failed: {row}")
    colors = np.rint(colors).astype(np.uint8)
    before_dark,after_dark = dark_area(base,before),dark_area(base,colors)
    if after_dark-before_dark>DARK_AREA_EXCESS:
        raise ValueError("Repaired dark surface area increased beyond tolerance.")
    stats.update(before_dark_area=before_dark,after_dark_area=after_dark,renders=[])
    panels = []
    for angle in (0,90,180,270):
        old,old_mask = render(base,before,origin,extent,angle)
        repaired,new_mask = render(base,colors,origin,extent,angle)
        if not old_mask.any() or not np.array_equal(old_mask,new_mask):
            raise ValueError("Repaired renders must retain the original visible surface.")
        old_dark,new_dark = (float((im[old_mask].max(axis=1)<=16).mean()) for im in (old,repaired))
        if new_dark-old_dark>RENDER_DARK_EXCESS:
            raise ValueError(f"Repaired render at yaw {angle} increased near-black pixels.")
        stats["renders"].append(dict(yaw=angle,before_dark=old_dark,after_dark=new_dark))
        panels.append(np.concatenate((old,repaired),axis=1))
    return colors,stats,np.concatenate(panels,axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path,help="Output GLB, or existing comparison GLB with --measure")
    p.add_argument("--measure",action="store_true",help="Compare without writing a prop")
    p.add_argument("--source-y-up",action="store_true")
    p.add_argument("--target-z-up",action="store_true",help="Only for --measure; targets default to Y-up")
    p.add_argument("--faces",type=int,default=MAX_FACES)
    p.add_argument("--images",type=Path,help="Existing directory for matched PNGs")
    a = p.parse_args()
    try:
        from pipeline.training import local_props

        if not 4 <= a.faces <= MAX_FACES or (a.images and not a.images.is_dir()):
            raise ValueError("Expected 4–10000 faces and an existing PNG directory")
        source = read(a.source,a.source_y_up)
        geometry,uv,pixels,factor = source
        lo,hi = geometry.min(axis=(0,1)),geometry.max(axis=(0,1))
        origin,extent = (hi+lo)/2,(hi-lo).max()
        surface = Surface((geometry-origin)/extent)
        if a.measure:
            faces,uv2,pixels2,factor2 = read(a.target,not a.target_z_up)
            colors = sample(uv2.mean(axis=1),pixels2,factor2).astype(np.uint8)
        else:
            faces = simplify(geometry,a.faces)
            sampled,_ = original_colors(surface,(centers(faces)-origin)/extent,uv,pixels,factor)
            sampled = sampled.reshape(-1,len(QUADRATURE),3)
            average = np.average(sampled,axis=1,weights=WEIGHTS)
            # Project the area-average onto the centroid-error budget before quantization.
            delta = average - sampled[:,0]
            length = np.linalg.norm(delta,axis=1)
            scale = np.minimum(1.,(COLOR_TOLERANCE-np.sqrt(3)/2)/np.maximum(length,1e-12))
            colors = np.rint(sampled[:,0]+scale[:,None]*delta).astype(np.uint8)
            output = pack(faces,colors)
            if len(output) > local_props.MAX_BYTES:
                raise ValueError("C392 byte budget exceeded")
            _, decoded, actual, _, _ = local_props._parse(output)
            if len(decoded) != len(faces) or not np.array_equal(actual,colors):
                raise ValueError("C392 decoded face/color mismatch")
            doc, blob = C431["read_glb"](output)
            faces = C431["accessor"](doc,blob,0).reshape(-1,3,3) @ ROTATION
            colors = actual
        report = audit(source,faces,colors,a.images,surface)
        print(json.dumps(dict(faces=len(faces),**report)),flush=True)
        if not a.measure:
            validate(report)
            with a.target.open("xb") as stream:
                stream.write(output)
    except (ImportError,OSError,ValueError,IndexError,KeyError) as exc:
        p.exit(1,f"Conversion/measurement refused: {exc}\n")


if __name__ == "__main__":
    main()
