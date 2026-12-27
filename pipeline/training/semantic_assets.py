"""Local, pinned visual meshes for the tabletop simulator (not perception)."""
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import struct

import numpy as np

NAMES = ("Avocado","WaterBottle","ToyCar","Lantern","BarramundiFish","CesiumMilkTruck",
         "BoomBox","DamagedHelmet","SheenChair")
ROOT = Path(__file__).resolve().parents[2] / ".morpheus/assets"


def asset(name):
    if name not in NAMES:
        raise ValueError("Unknown tabletop asset.")
    root = Path(os.environ.get("MORPHEUS_VISION_PROPS",ROOT/"vision-props"))
    path = root/(name+".glb")
    if not path.is_file():
        raise FileNotFoundError("Missing local tabletop asset: "+str(path))
    return path


def _rotation(quat):
    x,y,z,w = quat
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


@lru_cache(maxsize=6)
def visual(name):
    from PIL import Image

    data = asset(name).read_bytes()
    length,tag = struct.unpack_from("<I4s",data,12)
    if data[:4]!=b"glTF" or tag!=b"JSON":
        raise ValueError("Invalid tabletop GLB.")
    doc = json.loads(data[20:20+length])
    payload = memoryview(data)[28+length:]

    def view(index):
        v = doc["bufferViews"][index]
        start = v.get("byteOffset",0)
        return payload[start:start+v["byteLength"]],v.get("byteStride")

    def accessor(index):
        a = doc["accessors"][index]
        block,stride = view(a["bufferView"])
        dtype = np.dtype({5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        width = {"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
        return np.ndarray((a["count"],width),dtype,block,a.get("byteOffset",0),
                          (stride or width*dtype.itemsize,dtype.itemsize))

    @lru_cache(maxsize=6)
    def texture(index):
        info = doc["images"][doc["textures"][index]["source"]]
        block,_ = view(info["bufferView"])
        image = Image.open(BytesIO(block)).convert("RGB")
        image.thumbnail((768,768))
        return np.asarray(image)

    faces,colors = [],[]
    def visit(i,parent):
        node = doc["nodes"][i]
        matrix = np.eye(4)
        matrix[:3,:3] = _rotation(node.get("rotation",(0,0,0,1)))*node.get("scale",(1,1,1))
        matrix[:3,3] = node.get("translation",(0,0,0))
        world = parent@matrix
        for child in node.get("children",()):
            visit(child,world)
        if "mesh" not in node or name=="Lantern" and node["name"]!="LanternPole_Lantern":
            return
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attributes = primitive["attributes"]
            vertices = accessor(attributes["POSITION"])@world[:3,:3].T+world[:3,3]
            indexes = accessor(primitive["indices"]).reshape(-1,3)
            triangles = vertices[indexes][:,:,[0,2,1]]
            triangles[:,:,1] *= -1
            faces.append(triangles)
            material = doc["materials"][primitive["material"]].get("pbrMetallicRoughness",{})
            factor = np.asarray(material.get("baseColorFactor",(1,1,1,1)))[:3]
            if "baseColorTexture" in material:
                tex = material["baseColorTexture"]
                arr = texture(tex["index"])
                uv = accessor(attributes["TEXCOORD_0"])[indexes].mean(axis=1)
                transform = tex.get("extensions",{}).get("KHR_texture_transform",{})
                uv = (uv*transform.get("scale",(1,1))+transform.get("offset",(0,0)))%1
                xy = (uv*(arr.shape[1],arr.shape[0])).astype(int)
                rgb = arr[xy[:,1],xy[:,0]]
            else:
                rgb = np.broadcast_to(255,(len(indexes),3))
            colors.append(rgb*factor)

    for node in doc["scenes"][doc.get("scene",0)]["nodes"]:
        visit(node,np.eye(4))
    triangles = np.concatenate(faces)
    low,high = triangles.min(axis=(0,1)),triangles.max(axis=(0,1))
    origin = np.array((*((low+high)*.5)[:2],low[2]))
    return (triangles-origin).astype(np.float32),np.concatenate(colors).astype(np.uint8),origin,high-low
