"""Local test helpers for the simulated kitchen cameras."""
import json
import struct


def choose_menu_option(page, selector, value):
    """Select by value through the visible control on either kitchen UI."""
    control = page.locator(selector)
    control.wait_for(state="attached")
    if control.is_visible():
        control.select_option(value)
        return
    label = control.evaluate("(select, value) => Array.from(select.options).find(o => o.value === value)?.label",value)
    assert label is not None, (selector,value)
    control.locator("xpath=following-sibling::button[1]").click()
    page.get_by_role("menuitemradio",name=label,exact=True).click()


def recolor(path, tint=(.015,1.,.015)):
    """Keep all geometry and textures. Change the sample's glTF material tint."""
    data=path.read_bytes()
    size=struct.unpack_from("<I",data,12)[0]
    scene=json.loads(data[20:20+size])
    for material in scene["materials"]:
        material["pbrMetallicRoughness"]["baseColorFactor"]=[*tint,1.]
    header=json.dumps(scene).encode()
    header+=b" "*(-len(header)%4)
    return (data[:8]+struct.pack("<II",len(data)+len(header)-size,len(header))+
            data[16:20]+header+data[20+size:])


def shade_floor(jpeg,pose,plane,offset,mode,delta=0.,gain=.44,tint=0.):
    """Project a color-only shadow in world coordinates for one calibrated eye."""
    import base64
    import io
    import numpy as np
    from PIL import Image

    eye,look,right=(np.array(pose[key]) for key in ("eye","look","right"))
    eye=eye+offset*right
    up=np.cross(right,look)
    focal=256/np.tan(np.deg2rad(pose["fov"]/2))
    # A patch at one quarter of eye height shifts 5 cm on the floor from
    # the 15 cm auxiliary camera. The raised case tests that mismatch.
    shift=-offset/3 if mode=="raised" else 0.
    u=(np.arange(512,dtype=np.float32)+.5-256)/focal
    dx,dy,dz=(look[k]+right[k]*u[None,:]-up[k]*u[:,None] for k in range(3))
    slope=dz-plane[0]*dx-plane[1]*dy
    distance=(eye[2]-eye[:2]@plane[:2]-plane[2])/np.maximum(-slope,1e-5)
    x=eye[0]+distance*dx-shift
    y=eye[1]+distance*dy
    selected=(slope<0)&(abs(x-2.02-delta)<=.13)&(y>=.42)&(y<=.86)
    im=Image.open(io.BytesIO(base64.b64decode(jpeg))).convert("RGB")
    if mode=="opaque":
        dark=Image.new("RGB",im.size,(29,23,19))
    elif tint:
        dark=im.point([min(255,round(n*gain*channel)) for channel in (1.+tint,1.,1.-.75*tint) for n in range(256)])
    else:
        dark=im.point(lambda n:round(n*gain))
    im.paste(dark,mask=Image.fromarray(selected))
    if mode=="muted":
        shape=(slope<0)&(abs(x+offset/3-2.04)<.05)&(abs(y-.62)<.07)
        im.paste((29,23,19),(0,0,*im.size),Image.fromarray(shape))
    buf=io.BytesIO()
    im.save(buf,format="JPEG",quality=94)
    return base64.b64encode(buf.getvalue()).decode()


def camera_packet(payload):
    """Allow only calibrated sensor channels. Never accept identity metadata."""
    base={"ticket","jpeg","depthMm"}
    if set(payload)==base:
        return True
    if "sideJpeg" in payload:
        if not isinstance(payload["sideJpeg"],str) or not payload["sideJpeg"]:
            return False
        base.add("sideJpeg")
    sides=payload.get("sideDepthMm")
    return (set(payload)==base|{"sideDepthMm"} and isinstance(sides,list)
            and len(sides) in (2,3) and all(isinstance(v,str) and len(v)==98304 for v in sides))


def through_bottle(data, pose, plane, *, fault="floor", location=(2.16, .55)):
    import base64
    import numpy as np
    from pipeline.training.vision import camera_rays, decode_depth

    depth=decode_depth(base64.b64decode(data["depthMm"])).copy()
    i,j=np.nonzero((depth>=100)&(depth<=5000))
    eye,rays=camera_rays(pose,i,j)
    points=eye+rays*depth[i,j,None]*.001
    x,y,z=points.T
    # Only the fault injector knows the position of the test prop.
    x0, y0 = location
    region=(abs(x-x0)<.21)&(abs(y-y0)<.21) if fault=="blind" else (abs(x-x0)<.13)&(abs(y-y0)<.16)
    hit=region&(z-points[:,:2]@plane[:2]-plane[2]>.045)
    if hit.sum()<12:
        return 0
    if fault=="blind":
        # Replace even the bottom rim. All three depth views report the
        # supporting floor throughout this area, from the first sighting.
        hit=region
    rays=rays[hit]
    mm=np.rint(1000*(plane[2]+eye[:2]@plane[:2]-eye[2])/(rays[:,2]-rays[:,:2]@plane[:2]))
    # Go2's highest rays hit a distant vertical surface before the floor.
    wall=np.rint(1000*(3.2-eye[1])/rays[:,1])
    mm=np.where((mm>0)&(mm<wall),mm,wall)
    assert np.all((mm>=100)&(mm<=5000)), (mm.min(),mm.max())
    depth[i[hit],j[hit]]=mm.astype("<u2") if fault in ("floor","blind") else (0 if fault=="hole" else 65535)
    data["depthMm"]=base64.b64encode(depth.tobytes()).decode()
    return int(hit.sum())
