#!/usr/bin/env python3
"""Offline QA converter: Z-up static GLB -> glTF Y-up GLB.

Bakes the mesh node's transform, rotates Z-up to Y-up ((x, y, z) -> (x, z, -y)),
drops degenerate triangles, compacts unused vertices and keeps embedded images.
Expects one self-contained binary glTF 2.0 file with a single triangle primitive
and float POSITION. Never touches the network or the input file.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

MAX_BYTES = 64*1024*1024
COMPONENTS = {5120:"<i1",5121:"<u1",5122:"<i2",5123:"<u2",5125:"<u4",5126:"<f4"}
WIDTH = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}
Z_TO_Y = np.array([[1,0,0],[0,0,1],[0,-1,0]],dtype=np.float64)


class GLBError(ValueError):
    pass


def _fail(message):
    raise GLBError(message)


def read_glb(data):
    if len(data)<28 or struct.unpack_from("<4sII",data)!=(b"glTF",2,len(data)):
        _fail("expected a binary glTF 2.0 file")
    length,tag = struct.unpack_from("<I4s",data,12)
    end = 20+length
    if tag!=b"JSON" or end+8>len(data):
        _fail("invalid JSON chunk")
    count,tag = struct.unpack_from("<I4s",data,end)
    if tag!=b"BIN\0" or end+8+count!=len(data):
        _fail("expected exactly one embedded BIN chunk")
    try:
        doc = json.loads(data[20:end])
    except (UnicodeDecodeError,json.JSONDecodeError) as exc:
        raise GLBError("invalid JSON") from exc
    if not isinstance(doc,dict):
        _fail("JSON root must be an object")
    return doc,data[end+8:end+8+count]


def _uris(value):
    if isinstance(value,dict):
        if "uri" in value:
            _fail("external or data URIs are not supported; embed every buffer and image")
        for child in value.values():
            _uris(child)
    elif isinstance(value,list):
        for child in value:
            _uris(child)


def _view(doc,binary,index):
    view = doc["bufferViews"][index]
    if view.get("buffer",0)!=0:
        _fail("bufferView must use the embedded buffer")
    start = view.get("byteOffset",0)
    stop = start+view["byteLength"]
    if not 0<=start<=stop<=len(binary):
        _fail("bufferView outside the BIN chunk")
    return view,binary[start:stop]


def accessor(doc,binary,index):
    acc = doc["accessors"][index]
    if "sparse" in acc or "bufferView" not in acc:
        _fail("sparse or view-less accessors are not supported")
    dtype = np.dtype(COMPONENTS[acc["componentType"]])
    width,count = WIDTH[acc["type"]],acc["count"]
    view,raw = _view(doc,binary,acc["bufferView"])
    stride = view.get("byteStride") or dtype.itemsize*width
    offset = acc.get("byteOffset",0)
    need = offset+stride*(count-1)+dtype.itemsize*width if count else 0
    if count<0 or need>len(raw):
        _fail("accessor outside its bufferView")
    out = np.lib.stride_tricks.as_strided(
        np.frombuffer(raw,np.uint8,offset=offset,count=max(need-offset,0)).view(np.uint8),
        shape=(count,width*dtype.itemsize),strides=(stride,1)).copy().view(dtype)
    if acc.get("normalized") and dtype.kind in "iu":
        out = out.astype(np.float32)/np.float32(np.iinfo(dtype).max)
        if dtype.kind=="i":
            out = np.maximum(out,-1)
    return out.reshape(count,width)


def _node_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"],dtype=np.float64).reshape(4,4).T
    t = np.asarray(node.get("translation",(0,0,0)),dtype=np.float64)
    x,y,z,w = np.asarray(node.get("rotation",(0,0,0,1)),dtype=np.float64)
    s = np.asarray(node.get("scale",(1,1,1)),dtype=np.float64)
    r = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                  [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                  [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    m = np.eye(4)
    m[:3,:3] = r*s
    m[:3,3] = t
    return m


def _mesh_world(doc):
    nodes = doc.get("nodes",[])
    scene = doc.get("scenes",[{"nodes":list(range(len(nodes)))}])[doc.get("scene",0)]
    found = []
    stack = [(i,np.eye(4),0) for i in scene.get("nodes",[])]
    while stack:
        index,parent,depth = stack.pop()
        if depth>64:
            _fail("node hierarchy too deep")
        node = nodes[index]
        world = parent@_node_matrix(node)
        if "mesh" in node:
            found.append((node["mesh"],world))
        stack.extend((c,world,depth+1) for c in node.get("children",[]))
    if len(found)!=1:
        _fail(f"expected exactly one mesh instance, found {len(found)}")
    return found[0]


def convert(data,*,area_epsilon=1e-12):
    doc,binary = read_glb(data)
    _uris(doc)
    if doc.get("asset",{}).get("version")!="2.0":
        _fail("expected glTF asset version 2.0")
    if doc.get("animations") or doc.get("skins") or doc.get("extensionsRequired"):
        _fail("animated, skinned or extension-required files are not static")
    if len(doc.get("buffers",[]))!=1:
        _fail("expected one buffer")
    mesh_index,world = _mesh_world(doc)
    prims = doc["meshes"][mesh_index]["primitives"]
    if len(prims)!=1:
        _fail("expected a single primitive")
    prim = prims[0]
    if prim.get("mode",4)!=4 or prim.get("targets"):
        _fail("expected a plain triangle-list primitive")
    attrs = prim["attributes"]
    if doc["accessors"][attrs["POSITION"]]["componentType"]!=5126:
        _fail("POSITION must be float")
    pos = accessor(doc,binary,attrs["POSITION"]).astype(np.float64)
    n = len(pos)
    tri = (accessor(doc,binary,prim["indices"]).astype(np.int64).ravel()
           if "indices" in prim else np.arange(n,dtype=np.int64))
    if len(tri)%3 or (len(tri) and (tri.min()<0 or tri.max()>=n)):
        _fail("invalid triangle indices")
    tri = tri.reshape(-1,3)
    linear = Z_TO_Y@world[:3,:3]
    pos = pos@linear.T+Z_TO_Y@world[:3,3]
    if not np.isfinite(pos).all():
        _fail("non-finite positions")
    a,b,c = pos[tri[:,0]],pos[tri[:,1]],pos[tri[:,2]]
    area2 = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    keep = ((tri[:,0]!=tri[:,1])&(tri[:,1]!=tri[:,2])&(tri[:,0]!=tri[:,2])
            &(area2>2*area_epsilon))
    tri = tri[keep]
    if not len(tri):
        _fail("no non-degenerate triangles remain")
    used = np.unique(tri)
    remap = np.full(n,-1,dtype=np.int64)
    remap[used] = np.arange(len(used))
    tri = remap[tri]
    if np.linalg.det(linear)<0:
        tri = tri[:,[0,2,1]]

    out_bin = bytearray()
    views,accessors = [],[]

    def put(raw,target=None):
        out_bin.extend(b"\0"*(-len(out_bin)%4))
        view = {"buffer":0,"byteOffset":len(out_bin),"byteLength":len(raw)}
        if target:
            view["target"] = target
        out_bin.extend(raw)
        views.append(view)
        return len(views)-1

    def add(values,kind,component,*,target=34962,bounds=False,normalized=False):
        array = np.ascontiguousarray(values,dtype=COMPONENTS[component])
        acc = {"bufferView":put(array.tobytes(),target),"componentType":component,
               "count":len(array),"type":kind}
        if normalized:
            acc["normalized"] = True
        if bounds:
            acc["min"] = array.min(0).astype(float).tolist()
            acc["max"] = array.max(0).astype(float).tolist()
        accessors.append(acc)
        return len(accessors)-1

    new_attrs = {"POSITION":add(pos[used],"VEC3",5126,bounds=True)}
    normal_matrix = np.linalg.inv(linear).T
    for name,index in attrs.items():
        if name=="POSITION":
            continue
        values = accessor(doc,binary,index)
        if len(values)!=n:
            _fail(f"{name} count does not match POSITION")
        values = values[used]
        source = doc["accessors"][index]
        if name=="NORMAL":
            v = values.astype(np.float64)@normal_matrix.T
            v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
            new_attrs[name] = add(v,"VEC3",5126)
        elif name=="TANGENT":
            v = values.astype(np.float64)
            xyz = v[:,:3]@linear.T
            xyz /= np.maximum(np.linalg.norm(xyz,axis=1,keepdims=True),1e-12)
            w = v[:,3:]*np.sign(np.linalg.det(linear))
            new_attrs[name] = add(np.hstack((xyz,w)),"VEC4",5126)
        elif name.startswith(("TEXCOORD_","COLOR_")):
            comp = source["componentType"]
            new_attrs[name] = add(accessor_raw(doc,binary,index)[used],source["type"],comp,
                                  normalized=source.get("normalized",False))
        else:
            _fail(f"unsupported vertex attribute {name}")
    index_type = 5123 if len(used)<65535 else 5125
    new_prim = {"attributes":new_attrs,
                "indices":add(tri.ravel(),"SCALAR",index_type,target=34963),"mode":4}
    if "material" in prim:
        new_prim["material"] = prim["material"]

    images = []
    for image in doc.get("images",[]):
        if "bufferView" not in image:
            _fail("images must be embedded")
        _,raw = _view(doc,binary,image["bufferView"])
        entry = {k:v for k,v in image.items() if k!="bufferView"}
        entry["bufferView"] = put(bytes(raw))
        images.append(entry)

    mesh = {k:v for k,v in doc["meshes"][mesh_index].items() if k!="primitives"}
    mesh["primitives"] = [new_prim]
    result = {"asset":{"version":"2.0","generator":"morpheus convert-glb-yup"},
              "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[mesh],
              "accessors":accessors,"bufferViews":views,
              "buffers":[{"byteLength":len(out_bin)+(-len(out_bin)%4)}]}
    for key in ("materials","textures","samplers","extensionsUsed"):
        if doc.get(key):
            result[key] = doc[key]
    if images:
        result["images"] = images
    stats = {"input_vertices":int(n),"output_vertices":int(len(used)),
             "input_triangles":int(len(keep)),"output_triangles":int(len(tri)),
             "dropped_degenerate":int((~keep).sum()),"images":len(images)}
    return write_glb(result,bytes(out_bin)),stats


def accessor_raw(doc,binary,index):
    acc = dict(doc["accessors"][index])
    acc.pop("normalized",None)
    return accessor({"accessors":[acc],"bufferViews":doc["bufferViews"]},binary,0)


def write_glb(doc,binary):
    meta = json.dumps(doc,separators=(",",":")).encode()
    meta += b" "*(-len(meta)%4)
    binary += b"\0"*(-len(binary)%4)
    total = 28+len(meta)+len(binary)
    return (struct.pack("<4sII",b"glTF",2,total)+struct.pack("<I4s",len(meta),b"JSON")+meta
            +struct.pack("<I4s",len(binary),b"BIN\0")+binary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--force",action="store_true",help="overwrite an existing output file")
    args = parser.parse_args(argv)
    try:
        if args.input.is_symlink() or not args.input.is_file():
            _fail("input must be a regular file")
        if args.output.exists() and (args.output.resolve()==args.input.resolve()
                                     or os.path.samefile(args.output,args.input)):
            _fail("output must differ from input; originals are never edited")
        if args.output.exists() and not args.force:
            _fail("output exists; pass --force to replace it")
        if args.input.stat().st_size>MAX_BYTES:
            _fail("input exceeds 64 MiB")
        data,stats = convert(args.input.read_bytes())
        temp = args.output.with_name(args.output.name+".tmp")
        temp.write_bytes(data)
        os.replace(temp,args.output)
    except (GLBError,KeyError,IndexError,TypeError,AttributeError,OverflowError,
            np.linalg.LinAlgError,OSError) as exc:
        print(f"error: {exc.__class__.__name__}: {exc}",file=sys.stderr)
        return 1
    print(json.dumps(stats))
    return 0


if __name__=="__main__":
    sys.exit(main())
