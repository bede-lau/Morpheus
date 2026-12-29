"""Bounded offline GLBs for the kitchen simulator; never a policy input."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import stat
import struct

import numpy as np
from PIL import Image

from .semantic_assets import ROOT, _rotation
from .semantic_request import head, UnsupportedRequest


MAX_BYTES = 8 * 1024**2
MAX_MANIFEST = 4096
MAX_VERTICES = 32_000
MAX_TRIANGLES = 32_000
MAX_COLOR_BYTES = 4+MAX_MANIFEST+3*MAX_TRIANGLES
MAX_QA_BYTES = 8*1024**2
MAX_TEXTURE_SIDE = 1024
MAX_TEXTURES = 8
MAX_NODES = 128
MAX_SPLIT = 60_000
PLAIN = 40              # of 255: smaller differences of colour do not count as a picture
DENSITY = 450
_ID = re.compile(r"local-[a-z]+(?:-[a-z]+)*")
_SHA = re.compile(r"[0-9a-f]{64}")
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@dataclass(frozen=True)
class LocalProp:
    label: str
    revision: str
    triangles: np.ndarray
    colors: np.ndarray
    vertices: np.ndarray
    factor: float


def _root():
    return Path(os.environ.get("MORPHEUS_LOCAL_PROPS",ROOT/"props")).expanduser()


def _catalogue():
    try:
        with os.scandir(_root()) as entries:
            names = [entry.name for entry in entries if entry.name.lower().endswith(".glb")
                     and entry.is_file(follow_symlinks=False)]
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ValueError("Could not list the configured local GLB directory.") from exc
    records,duplicates = {},set()
    for name in sorted(names):
        stem = re.sub(r"(?<=[a-z])(?=[A-Z])","-",name[:-4])
        label = " ".join(re.split(r"[-_ ]+",stem.lower())).strip()
        ident = "local-"+label.replace(" ","-")
        if len(ident)>64 or not _ID.fullmatch(ident):
            continue
        try:
            head(label)
        except UnsupportedRequest:
            continue
        if ident in records:
            duplicates.add(ident)
        records[ident] = (label,name)
    return {name:value for name,value in records.items() if name not in duplicates}


def listing():
    return {name:label for name,(label,_) in _catalogue().items()}


def _invalid(reason):
    raise ValueError(reason)


@contextmanager
def _directory(name, parent=None, *, create=False):
    if create:
        try:
            os.mkdir(name,mode=0o700,dir_fd=parent)
        except FileExistsError:
            pass
        else:
            os.fsync(parent)
    fd = os.open(name,_DIR,dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _read(parent, filename, limit=MAX_BYTES):
    fd = os.open(filename,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,dir_fd=parent)
    with os.fdopen(fd,"rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size>limit:
            _invalid("Expected a regular file within the local prop size limit.")
        data = stream.read(limit+1)
        if len(data)>limit:
            _invalid("Local prop exceeds the size limit.")
        return data


def _atomic(parent, filename, data):
    temp = ".tmp-"+secrets.token_hex(16)
    fd = os.open(temp,os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,0o600,dir_fd=parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp,filename,src_dir_fd=parent,dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        try:
            os.unlink(temp,dir_fd=parent)
        except FileNotFoundError:
            pass


def _entries(value):
    if not isinstance(value,dict):
        _invalid("Expected a GLB object.")
    return value


def _index(items,index):
    if type(index) is not int or not 0<=index<len(items):
        _invalid("GLB contains an out-of-range index.")
    return items[index]


def _size(value,limit):
    if type(value) is not int or not 0<=value<=limit:
        _invalid("GLB exceeds a resource limit or has an invalid count.")
    return value


def _vector(value,width):
    if not isinstance(value,(tuple,list)) or len(value)!=width or any(type(v) not in (float,int) for v in value):
        _invalid("Invalid GLB transform or material vector.")
    result = np.asarray(value,dtype=float)
    if not np.isfinite(result).all() or np.max(np.abs(result))>1e8:
        _invalid("GLB vector is non-finite or too large.")
    return result


def _chunks(data, *, max_json=512*1024):
    if len(data)<28 or struct.unpack_from("<4sII",data)!= (b"glTF",2,len(data)):
        _invalid("Expected a binary glTF 2.0 file.")
    length,tag = struct.unpack_from("<I4s",data,12)
    end = 20+length
    if (tag!=b"JSON" or length%4 or length>max_json or end+8>len(data)):
        _invalid("Invalid GLB JSON chunk.")
    count,tag = struct.unpack_from("<I4s",data,end)
    if tag!=b"BIN\0" or count%4 or end+8+count!=len(data):
        _invalid("Expected one embedded GLB binary buffer.")
    doc = _entries(json.loads(data[20:end]))
    if doc["asset"]["version"]!="2.0":
        _invalid("Expected glTF asset version 2.0.")
    pending = [doc]
    while pending:
        value = pending.pop()
        if isinstance(value,dict):
            if "uri" in value:
                _invalid("GLB URI references are not supported; embed every buffer and image.")
            pending.extend(value.values())
        elif isinstance(value,list):
            pending.extend(value)
        elif isinstance(value,float) and not np.isfinite(value):
            _invalid("GLB contains a non-finite number.")
    if (doc.get("animations") or doc.get("skins") or doc.get("extensionsRequired")
            or len(doc["buffers"])!=1):
        _invalid("Expected a static rigid GLB with no required extensions and one buffer.")
    byte_length = _size(doc["buffers"][0]["byteLength"],count)
    if count-byte_length>3:
        _invalid("GLB buffer length does not match its binary chunk.")
    return doc,memoryview(data)[end+8:end+8+byte_length]


_SPOTS = np.array([(i,j,6-i-j) for i in range(7) for j in range(7-i)])/6.     # evenly over a triangle, corners included


def _split(triangles, uv, finest, colour=None):
    """Halve long triangles, so that one colour each still shows the printed picture. Those of one plain colour stay whole."""
    done = []
    while len(triangles):
        edges = np.linalg.norm(triangles-np.roll(triangles,-1,axis=1),axis=2)
        long = edges.max(axis=1)>finest
        if colour is not None and long.any():
            seen = colour(np.einsum("sc,tcd->tsd",_SPOTS,uv[long]).reshape(-1,2)).reshape(-1,len(_SPOTS),3).astype(int)
            long[long] = np.ptp(seen,axis=1).max(axis=1)>PLAIN
        done.append((triangles[~long],uv[~long]))
        if not long.any() or sum(len(t) for t,_ in done)+2*long.sum()>MAX_SPLIT:
            done.append((triangles[long],uv[long]))
            break
        halves = []
        rows,first = np.arange(long.sum()),edges[long].argmax(axis=1)
        for values in (triangles[long],uv[long]):
            a,b,c = (values[rows,(first+k)%3] for k in range(3))
            middle = (a+b)/2
            halves.append(np.concatenate([np.stack([a,middle,c],axis=1),np.stack([middle,b,c],axis=1)]))
        triangles,uv = halves
    return tuple(np.concatenate(parts) for parts in zip(*done))


def _read_mesh(doc,payload, *, finest=None, max_vertices=MAX_VERTICES, max_triangles=MAX_TRIANGLES,
               max_textures=MAX_TEXTURES, max_texture_side=MAX_TEXTURE_SIDE, max_nodes=MAX_NODES,
               surface_maps=None):
    def view(index):
        info = _index(doc["bufferViews"],index)
        if type(info["buffer"]) is not int or info["buffer"]!=0:
            _invalid("GLB buffer view must reference the embedded buffer.")
        start = _size(info.get("byteOffset",0),len(payload))
        length = _size(info["byteLength"],len(payload)-start)
        return payload[start:start+length],info.get("byteStride")

    def accessor(index,shape,types,width):
        info = _index(doc["accessors"],index)
        if (info["type"]!=shape or info["componentType"] not in types or "sparse" in info
                or info.get("normalized")):
            _invalid("Unsupported GLB accessor encoding.")
        dtype = np.dtype({5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[info["componentType"]])
        block,stride = view(info["bufferView"])
        row = dtype.itemsize*width
        stride = row if stride is None else _size(stride,252)
        offset = _size(info.get("byteOffset",0),len(block))
        count = _size(info["count"],max_triangles*3 if shape=="SCALAR" else max_vertices)
        if not count or stride<row or offset+(count-1)*stride+row>len(block):
            _invalid("GLB accessor overruns its buffer view.")
        values = np.ndarray((count,width),dtype,block,offset,(stride,dtype.itemsize))
        if values.dtype.kind=="f" and (not np.isfinite(values).all() or np.max(np.abs(values))>1e8):
            _invalid("GLB accessor contains non-finite or oversized coordinates.")
        return values

    images = doc.get("images",[])
    textures = doc.get("textures",[])
    if not isinstance(images,list) or not isinstance(textures,list):
        _invalid("Expected GLB image and texture lists.")
    if max(len(images),len(textures))>max_textures:
        _invalid("GLB exceeds the limit of eight embedded images or textures.")

    def open_image(info):
        block,stride = view(info["bufferView"])
        formats = {"image/png":"PNG","image/jpeg":"JPEG"}
        if stride is not None or info.get("mimeType") not in formats:
            _invalid("GLB textures must be embedded PNG or JPEG images.")
        return Image.open(BytesIO(block),formats=[formats[info["mimeType"]]])

    def check_image(image):
        if not all(0<side<=max_texture_side for side in image.size) or getattr(image,"n_frames",1)!=1:
            _invalid("GLB exceeds the texture size or frame limit.")

    decoded = {}

    def base_color_image(index):
        info = _index(images,index)
        if index not in decoded:
            with open_image(info) as image:
                check_image(image)
                decoded[index] = np.asarray(image.convert("RGB"))
        return decoded[index]

    tris,colors,visited = [],[],set()
    nv = nt = 0

    def visit(index,parent,depth):
        nonlocal nv,nt
        node = _index(doc["nodes"],index)
        if depth>24 or index in visited or "skin" in node or "weights" in node:
            _invalid("Expected an acyclic rigid GLB node tree.")
        visited.add(index)
        if "matrix" in node:
            if any(key in node for key in ("translation","rotation","scale")):
                _invalid("GLB node mixes matrix and TRS transforms.")
            matrix = _vector(node["matrix"],16).reshape(4,4).T
            if not np.array_equal(matrix[3],[0,0,0,1]):
                _invalid("GLB nodes must have affine transforms.")
        else:
            rotation = _vector(node.get("rotation",(0,0,0,1)),4)
            if not np.isclose(np.linalg.norm(rotation),1.,atol=.001):
                _invalid("GLB node quaternion must be normalized.")
            matrix = np.eye(4)
            matrix[:3,:3] = _rotation(rotation)*_vector(node.get("scale",(1,1,1)),3)
            matrix[:3,3] = _vector(node.get("translation",(0,0,0)),3)
        world = parent@matrix
        if not np.isfinite(world).all() or np.max(np.abs(world))>1e10:
            _invalid("GLB world transform is oversized.")
        if "mesh" in node:
            mesh = _index(doc["meshes"],node["mesh"])
            for primitive in mesh["primitives"]:
                if primitive.get("mode",4)!=4 or primitive.get("targets"):
                    _invalid("Only rigid GLB triangle primitives are supported.")
                attrs = primitive["attributes"]
                pos = accessor(attrs["POSITION"],"VEC3",(5126,),3)
                nv = _size(nv+len(pos),max_vertices)
                faces = (accessor(primitive["indices"],"SCALAR",(5121,5123,5125),1).ravel()
                         if "indices" in primitive else np.arange(len(pos)))
                if len(faces)%3 or int(faces.max())>=len(pos):
                    _invalid("Invalid GLB triangle indices.")
                faces = faces.reshape(-1,3)
                nt = _size(nt+len(faces),max_triangles)
                vertices = pos@world[:3,:3].T+world[:3,3]
                tri = vertices[faces][:,:,[0,2,1]]
                tri[:,:,1] *= -1
                tris.append(tri)
                material = (_index(doc["materials"],primitive["material"])
                            if "material" in primitive else {})
                pbr = material.get("pbrMetallicRoughness",{})
                factor = _vector(pbr.get("baseColorFactor",(1,1,1,1)),4)[:3]
                if np.any((factor<0)|(factor>1)):
                    _invalid("GLB material color is out of range.")
                if "baseColorTexture" in pbr:
                    tex = pbr["baseColorTexture"]
                    tex_def = _index(textures,tex["index"])
                    image = base_color_image(tex_def["source"])
                    attr = "TEXCOORD_"+str(_size(tex.get("texCoord",0),1))
                    uv = accessor(attrs[attr],"VEC2",(5126,),2)
                    if len(uv)!=len(pos):
                        _invalid("GLB texture coordinates do not match vertices.")
                    transform = tex.get("extensions",{}).get("KHR_texture_transform",{})
                    corners = uv[faces]
                    stretch = _vector(transform.get("scale",(1,1)),2)
                    angle = _vector([transform.get("rotation",0)],1)[0]
                    c,s = np.cos(angle),np.sin(angle)
                    def look(at):
                        at = (at*stretch)@np.array(((c,s),(-s,c)))+_vector(transform.get("offset",(0,0)),2)
                        xy = ((at%1)*(image.shape[1],image.shape[0])).astype(int)
                        return image[xy[:,1],xy[:,0]]
                    if finest is not None:
                        tris[-1],corners = _split(tri,corners,finest,look)
                    if surface_maps is not None:
                        if surface_maps:
                            _invalid("Detail rendering requires a single textured primitive.")
                        # Keep unwrapped corner coordinates. Wrapping before
                        # interpolation would draw seams through the image.
                        mapped = corners.astype(float)*stretch
                        mapped = mapped@np.array(((c,s),(-s,c)))+_vector(transform.get("offset",(0,0)),2)
                        if not np.isfinite(mapped).all() or np.max(np.abs(mapped))>1e5:
                            _invalid("Invalid detail texture coordinates.")
                        surface_maps.append((mapped,(image*factor).astype(np.uint8)))
                    rgb = look(corners.mean(axis=1,dtype=float))
                else:
                    rgb = 255
                colors.append(np.broadcast_to(rgb*factor,(len(tris[-1]),3)).astype(np.uint8))
        for child in node.get("children",[]):
            visit(child,world,depth+1)

    _size(len(doc["nodes"]),max_nodes)
    for root in _index(doc["scenes"],doc.get("scene",0))["nodes"]:
        visit(root,np.eye(4),0)
    if not tris:
        _invalid("GLB has no triangles in its active scene.")
    for index,info in enumerate(images):
        if index not in decoded:
            with open_image(info) as image:
                check_image(image)
    return np.concatenate(tris),np.concatenate(colors)


def _normalize(triangles):
    low,high = triangles.min(axis=(0,1)),triangles.max(axis=(0,1))
    span = high-low
    longest = float(max(span))
    if not np.isfinite(longest) or not 1e-8<=longest<=1e9:
        _invalid("GLB mesh has invalid or degenerate bounds.")
    scaled = (triangles-np.array((*((low+high)*.5)[:2],low[2])))/longest
    a,b = scaled[:,1]-scaled[:,0],scaled[:,2]-scaled[:,0]
    if np.any(np.linalg.norm(np.cross(a,b),axis=1)<1e-10):
        _invalid("GLB contains degenerate triangles.")
    vertices = np.unique(scaled.reshape(-1,3),axis=0)
    spread = np.linalg.svd(vertices-vertices.mean(axis=0),compute_uv=False)
    if len(vertices)<4 or spread[-1]<.025*spread[0]:
        _invalid("GLB must enclose a non-degenerate three-dimensional hull.")
    return scaled.astype(np.float32),vertices.astype(np.float32),float(np.clip(longest,.075,.11))


def surface_map(name, revision):
    """Render-only UVs for one validated, revision-pinned local mesh."""
    _, filename = _asset(name)
    with _directory(_root()) as root:
        data = _read(root,filename)
    if sha256(data).hexdigest()!=revision:
        _invalid("Detail texture does not match the loaded mesh revision.")
    _decode(data)
    maps = []
    triangles,_ = _read_mesh(*_chunks(data),surface_maps=maps)
    if not maps or len(maps[0][0])!=len(triangles):
        _invalid("Detail rendering requires a single textured primitive.")
    return maps[0]


@lru_cache(maxsize=12)
def _decode(data):
    try:
        return _parse(data)
    except ValueError:
        raise
    except (KeyError,IndexError,TypeError,AttributeError,OverflowError,RecursionError,struct.error,OSError,
            Image.DecompressionBombError,np.linalg.LinAlgError) as exc:
        raise ValueError("Malformed or unsupported GLB structure.") from exc


def _parse(data):
    triangles,colors = _read_mesh(*_chunks(data))
    triangles,vertices,factor = _normalize(triangles)
    for values in (triangles,vertices,colors):
        values.setflags(write=False)
    return sha256(data).hexdigest(),triangles,colors,vertices,factor


def _asset(name):
    records = _catalogue()
    if type(name) is not str or name not in records:
        _invalid("Unknown local GLB asset ID.")
    return records[name]


def is_revision(value):
    return isinstance(value,str) and _SHA.fullmatch(value) is not None


def _blob(parent, revision, suffix=".glb", limit=MAX_BYTES):
    data = _read(parent,revision+suffix,limit)
    if sha256(data).hexdigest()!=revision:
        _invalid("Archived prop hash does not match its revision.")
    return data


def _manifest(parent, original):
    doc = json.loads(_read(parent,original+".json",MAX_MANIFEST))
    if (not isinstance(doc,dict) or
            set(doc)!={"original_sha256","improved_sha256"} or
            doc["original_sha256"]!=original or not is_revision(doc["improved_sha256"])):
        _invalid("Invalid local prop revision manifest.")
    return doc


def _colors(data):
    if len(data)<4:
        _invalid("Truncated face color sidecar.")
    size, = struct.unpack_from("<I",data)
    if not 0<size<=MAX_MANIFEST or len(data)<4+size:
        _invalid("Invalid face color header size.")
    header = json.loads(data[4:4+size])
    if (not isinstance(header,dict) or
            not is_revision(header.get("original_sha256")) or not is_revision(header.get("source_sha256"))):
        _invalid("Invalid face color header.")
    count = _size(header.get("faces"),MAX_TRIANGLES)
    if not count or len(data)!=4+size+count*3:
        _invalid("Invalid face color count.")
    return header,np.frombuffer(data,dtype=np.uint8,offset=4+size).reshape(count,3)


def import_improved(name, convert, *, source_sha, converter, created, replace=False):
    _,filename = _asset(name)
    with _directory(_root()) as root:
        original = _read(root,filename)
        original_sha,triangles,_,_,_ = _decode(original)
        colors,stats,qa = convert(original)
        if not isinstance(colors,np.ndarray) or colors.dtype!=np.uint8 or colors.shape!=(len(triangles),3):
            _invalid("Expected one RGB triplet per original face.")
        if qa is not None and (not isinstance(qa,bytes) or not 0<len(qa)<=MAX_QA_BYTES):
            _invalid("Invalid face color QA image size.")
        header = dict(original_sha256=original_sha,source_sha256=source_sha,faces=len(triangles),
                      converter=converter,created=created,stats=stats)
        meta = json.dumps(header,sort_keys=True,allow_nan=False).encode()
        if len(meta)>MAX_MANIFEST:
            _invalid("Face color header exceeds its size limit.")
        improved = struct.pack("<I",len(meta))+meta+colors.tobytes()
        _colors(improved)
        improved_sha = sha256(improved).hexdigest()
        manifest = dict(original_sha256=original_sha,improved_sha256=improved_sha)
        with _directory(".improved",root,create=True) as archive, _directory(name,archive,create=True) as sidecar:
            fcntl.flock(sidecar,fcntl.LOCK_EX)
            if sha256(_read(root,filename)).hexdigest()!=original_sha:
                _invalid("Original prop changed during conversion.")
            try:
                previous = _manifest(sidecar,original_sha)
            except FileNotFoundError:
                previous = None
            if previous and previous["improved_sha256"]!=improved_sha and not replace:
                _invalid("An improved revision already exists; use --replace to change it.")
            blobs = [(original_sha,original,".glb",MAX_BYTES),(improved_sha,improved,".rgb",MAX_COLOR_BYTES)]
            if qa is not None:
                blobs.append((sha256(qa).hexdigest(),qa,".png",MAX_QA_BYTES))
            for revision,data,suffix,limit in blobs:
                try:
                    _blob(sidecar,revision,suffix,limit)
                except FileNotFoundError:
                    _atomic(sidecar,revision+suffix,data)
            _atomic(sidecar,original_sha+".json",json.dumps(manifest,sort_keys=True).encode())
    result = dict(header,improved_sha256=improved_sha)
    if qa is not None:
        result["qa_image"] = str(_root()/".improved"/name/(sha256(qa).hexdigest()+".png"))
    return result


def load(name, revision=None, *, diagnostics=None):
    label,filename = _asset(name)
    if revision not in (None,"improved") and not is_revision(revision):
        _invalid("Invalid local prop revision.")
    try:
        with _directory(_root()) as root:
            try:
                original = _read(root,filename)
            except (OSError,ValueError):
                if revision in (None,"improved"):
                    raise
                original = None
            digest = sha256(original).hexdigest() if original is not None else None
            if revision is None or revision==digest:
                return LocalProp(label,*_decode(original))
            try:
                with _directory(".improved",root) as archive, _directory(name,archive) as sidecar:
                    wanted = _manifest(sidecar,digest)["improved_sha256"] if revision=="improved" else revision
                    try:
                        data = _blob(sidecar,wanted,".rgb",MAX_COLOR_BYTES)
                    except FileNotFoundError:
                        if revision=="improved":
                            raise
                        return LocalProp(label,*_decode(_blob(sidecar,wanted)))
                    header,colors = _colors(data)
                    base = header["original_sha256"]
                    if revision=="improved" and base!=digest:
                        _invalid("Face colors are for a different base GLB.")
                    base_data = original if base==digest else _blob(sidecar,base)
                    _,triangles,_,vertices,factor = _decode(base_data)
                    if len(colors)!=len(triangles):
                        _invalid("Face colors do not match the original faces.")
                    return LocalProp(label,wanted,triangles,colors,vertices,factor)
            except (OSError,ValueError,RecursionError) as exc:
                if revision!="improved":
                    raise ValueError("Archived prop revision is unavailable or invalid.") from exc
                if diagnostics is not None:
                    diagnostics[name] = "improved_unavailable_for_current_base" if isinstance(exc,FileNotFoundError) else "invalid_improved_revision"
                return LocalProp(label,*_decode(original))
    except (OSError,ValueError) as exc:
        raise ValueError(f"Local GLB {name}: {exc}") from exc


def replay_glb(prop):
    positions = prop.triangles.reshape(-1,3)[:,[0,2,1]].copy()
    positions[:,2] *= -1
    rgb = np.repeat(prop.colors,3,axis=0)
    rgba = np.full((len(rgb),4),255,dtype=np.uint8)
    rgba[:,:3] = rgb
    pos = positions.astype("<f4").tobytes()
    payload = pos+rgba.tobytes()
    doc = dict(asset={"version":"2.0"},scene=0,scenes=[{"nodes":[0]}],nodes=[{"mesh":0}],
               meshes=[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"material":0}]}],
               materials=[{"doubleSided":True,"pbrMetallicRoughness":{"metallicFactor":0}}],
               buffers=[{"byteLength":len(payload)}],
               bufferViews=[{"buffer":0,"byteLength":len(pos)},
                            {"buffer":0,"byteOffset":len(pos),"byteLength":rgba.nbytes}],
               accessors=[{"bufferView":0,"componentType":5126,"count":len(rgb),"type":"VEC3",
                           "min":positions.min(axis=0).tolist(),"max":positions.max(axis=0).tolist()},
                          {"bufferView":1,"componentType":5121,"count":len(rgb),"type":"VEC4","normalized":True}])
    meta = json.dumps(doc,separators=(",",":")).encode()
    meta += b" "*(-len(meta)%4)
    return (struct.pack("<4sII",b"glTF",2,28+len(meta)+len(payload))
            +struct.pack("<I4s",len(meta),b"JSON")+meta+struct.pack("<I4s",len(payload),b"BIN\0")+payload)
