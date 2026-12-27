#!/usr/bin/env python3
"""Transfer colors from a registered high-quality GLB onto a listed prop's original faces."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy

from PIL import Image

from pipeline.training import local_props


MAX_SOURCE_BYTES = 64*1024**2
MAX_SOURCE_JSON = 2*1024**2
MAX_SOURCE_VERTICES = 1_000_000
MAX_SOURCE_TRIANGLES = 2_000_000
MAX_SOURCE_NODES = 256
MAX_SOURCE_TEXTURES = 1
MAX_SOURCE_TEXTURE_SIDE = 4096


def validate_source(source):
    if len(source)>MAX_SOURCE_BYTES:
        raise ValueError("Source GLB exceeds the offline byte limit.")
    local_props._read_mesh(
        *local_props._chunks(source,max_json=MAX_SOURCE_JSON),
        max_vertices=MAX_SOURCE_VERTICES,max_triangles=MAX_SOURCE_TRIANGLES,max_nodes=MAX_SOURCE_NODES,
        max_textures=MAX_SOURCE_TEXTURES,max_texture_side=MAX_SOURCE_TEXTURE_SIDE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_id",choices=local_props.listing())
    parser.add_argument("source",type=Path,help="Aligned, textured GLB in the base asset coordinate frame")
    parser.add_argument("--source-z-up",action="store_true",help="Source coordinates are Z-up, not Y-up")
    parser.add_argument("--replace",action="store_true")
    args = parser.parse_args()
    script = Path(__file__).with_name("convert-glb-face-swatches.py")
    try:
        swatches = runpy.run_path(str(script))
        with local_props._directory(args.source.parent) as parent:
            source = local_props._read(parent,args.source.name,MAX_SOURCE_BYTES)
        validate_source(source)

        def convert(data):
            triangles,before = local_props._read_mesh(*local_props._chunks(data))
            colors,stats,qa = swatches["transfer_colors"](
                triangles,swatches["read_bytes"](source,y_up=not args.source_z_up),before)
            png = BytesIO()
            Image.fromarray(qa).save(png,format="PNG")
            return colors,stats,png.getvalue()

        version = sha256(script.read_bytes()+script.with_name("convert-glb-yup.py").read_bytes()).hexdigest()
        manifest = local_props.import_improved(
            args.asset_id,convert,replace=args.replace,created=datetime.now(timezone.utc).isoformat(),
            source_sha=sha256(source).hexdigest(),
            converter=dict(name=script.name,version=version,args=dict(source_z_up=args.source_z_up)))
    except (ImportError,OSError,ValueError,IndexError,KeyError,TypeError,RuntimeError,AttributeError,OverflowError,
            Image.DecompressionBombError) as exc:
        parser.exit(1,f"Import refused: {exc}\n")
    print(json.dumps(manifest,sort_keys=True))


if __name__=="__main__":
    main()
