"""Depth-only acquisition checks. Synthetic images have no object IDs."""
import asyncio
import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("hypothesis")
pytest.importorskip("torch")
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import given, strategies as st
from pipeline.training import vision_api
from pipeline.training.vision import CameraRun, Foreground, SIDE_OFFSETS, broad_or_joined, inspect_depth, inspect_views, in_corridor
from pipeline.training.vision_floor import FloorWatch

POSE=dict(eye=[2.02,-1.,.20],look=[0,1,0],right=[1,0,0],fov=70)
PLANE=np.zeros(3)


def sensor(offset=0.,x=0.,mm=1550):
    depth=np.zeros((192,192),np.uint16)
    at=round(95.5+(x-offset)*96000/(np.tan(np.deg2rad(35))*mm))
    depth[89:102,at-5:at+6]=mm
    return depth


@given(st.floats(-.10,.10),st.integers(1300,2600))
def test_side_registration_and_replayed_buffers(x,mm):
    center=sensor(0,x,mm)
    left,right=(sensor(b,x,mm) for b in SIDE_OFFSETS)
    assert inspect_depth(POSE,PLANE,center,[left,right]) is None
    assert inspect_views(POSE,PLANE,center,[right,left],acquiring=False)==("unverified",())
    for invalid in ([left,left],[right,left],[left,center],[left],[],[left,np.zeros_like(right)]):
        assert inspect_depth(POSE,PLANE,center,invalid)=="unverified"


def test_side_disagreement_and_an_extra_surface_do_not_establish_identity():
    left,right=map(sensor,SIDE_OFFSETS)
    remote=sensor(SIDE_OFFSETS[0],.29)
    assert inspect_depth(POSE,PLANE,sensor(),[remote,right])=="unverified"
    assert inspect_depth(POSE,PLANE,sensor(),[np.maximum(left,remote),right])=="occluded"
    # Both views disagree. Extra foreground introduced by the wrong
    # projection must not turn the calibration warning into overlap advice.
    unrelated=sensor(SIDE_OFFSETS[1],.02,2100)
    reversed_pair=[np.maximum(right,unrelated),left]
    for acquiring in (True,False):
        assert inspect_views(POSE,PLANE,sensor(),reversed_pair,acquiring=acquiring)==("unverified",())


def test_joined_dense_silhouettes_and_sparse_single_shapes():
    def profile(heights,spacing=.01):
        cols=np.repeat(np.arange(len(heights)),heights)
        rows=np.concatenate([np.arange(n) for n in heights])
        return Foreground(rows,cols,np.stack([cols*spacing,rows*.01],axis=1))
    assert not broad_or_joined(profile([12]*20))
    assert broad_or_joined(profile([12]*20,.02))
    assert broad_or_joined(profile([12]*8+[3]*4+[12]*8))
    assert not broad_or_joined(profile([18]*2+[2]*16+[18]*2))


def test_acquisition_ticket_rejects_missing_extra_and_forged_sensor_channels(monkeypatch,tmp_path):
    from PIL import Image
    calls=[]
    auxiliary=[]
    class Run:
        pose=POSE
        target=None
        floor=FloorWatch(PLANE)
        registered_ranges=CameraRun.registered_ranges
        route_range_below_floor=CameraRun.route_range_below_floor
        clearance=SimpleNamespace(clear=lambda _:True)
        def __init__(self,*_):self.state="searching"
        def result(self):
            return dict(state=self.state,sideOffsets=list(SIDE_OFFSETS),
                        colorOffset=SIDE_OFFSETS[1] if len(calls)>=3 else None)
        def advance(self,obs,age,depth,*,blank,side_views,color,deadline):
            assert len(side_views)==(2 if obs else 0)
            assert (color is not None)==bool(obs)
            auxiliary.append([v.offset for v in side_views if v.color is not None])
            calls.append((obs,blank))
    class Detector:
        def prompts(self,q):return ([q],None)
        def infer_color(self,*_):return ["inference"]
    monkeypatch.setattr(vision_api,"ASSETS",tmp_path)
    monkeypatch.setattr(vision_api,"CameraRun",Run)
    monkeypatch.setattr(vision_api,"Detector",Detector)
    monkeypatch.setattr(vision_api,"layout",lambda:dict(plane=PLANE))
    (tmp_path/"siglip2").mkdir()
    (tmp_path/"siglip2/model.safetensors").touch()
    async def check():
        async with TestClient(TestServer(vision_api.app())) as client:
            async def send(route,payload,status=200):
                response=await client.post(vision_api.PREFIX+route,json=payload)
                assert response.status==status
                return await response.json()
            def wire(a):return base64.b64encode(a.tobytes()).decode()
            first=await send("/start",dict(query="apple",robot="go2"))
            def image(flat,x=10):
                buf=io.BytesIO()
                pixels=Image.new("RGB",(512,512),"gray")
                if not flat:
                    pixels.paste("white",(x,10,x+20,40))
                pixels.save(buf,format="JPEG")
                return base64.b64encode(buf.getvalue()).decode()
            frame=dict(ticket=first["ticket"],jpeg=image(False),depthMm=wire(sensor()))
            sides=[wire(sensor(b)) for b in first["sideOffsets"]]
            await send("/frame",frame,400)
            for bad in (None,[],sides[:1],sides*2,[sides[0],5],[sides[0],"eA=="]):
                await send("/frame",dict(frame,sideDepthMm=bad),400)
            await send("/frame",dict(frame,sideDepthMm=sides,objectId="forged"),400)
            await send("/frame",dict(frame,sideDepthMm=sides,sideJpeg=image(False)),400)
            assert not calls
            blocked=await send("/frame",dict(frame,sideDepthMm=sides[::-1]))
            assert blocked["state"]=="unverified" and calls==[([],False)]
            await send("/frame",dict(frame,sideDepthMm=sides),400)
            blank=await send("/frame",dict(frame,ticket=blocked["ticket"],jpeg=image(True),sideDepthMm=sides[::-1]))
            assert blank["state"]=="unverified" and calls[-1]==([],True)
            challenge=await send("/frame",dict(frame,ticket=blank["ticket"],sideDepthMm=sides))
            assert calls==[([],False),([],True),(["inference"],False)]
            assert challenge["colorOffset"]==SIDE_OFFSETS[1]
            packet=dict(frame,ticket=challenge["ticket"],sideDepthMm=sides)
            await send("/frame",packet,400)
            for bad in (None,1,[],wire(sensor())):
                await send("/frame",dict(packet,sideJpeg=bad),400)
            assert len(calls)==3
            for pixels,expected in ((image(False),[]),(image(True),[]),(image(False,140),[SIDE_OFFSETS[1]])):
                result=await send("/frame",dict(packet,sideJpeg=pixels))
                assert calls[-1]==(["inference"],False) and auxiliary[-1]==expected
                packet["ticket"]=result["ticket"]
    asyncio.run(check())


def test_two_regions_mask_each_other_before_classification(monkeypatch):
    from PIL import Image
    from pipeline.training import vision
    jpeg=io.BytesIO()
    pixels=Image.new("RGB",(512,512),"white")
    pixels.paste("black",(0,0,50,50))
    pixels.save(jpeg,format="JPEG")
    monkeypatch.setattr(vision,"layout",lambda:dict(plane=PLANE))
    depth=np.maximum(sensor(x=-.35),sensor(x=.35))
    crops=[]
    detector=vision.Detector.__new__(vision.Detector)
    detector.matcher=SimpleNamespace(classify=lambda image,*_:crops.append(np.asarray(image)))
    result=detector.infer(jpeg.getvalue(),depth,POSE,None)
    assert len(result)==len(crops)==2
    for index,part in enumerate(result):
        rows,cols=part.pixels
        pixel=tuple(int((a.mean()+.5)*512/192) for a in (rows,cols))
        assert (crops[index][pixel]==255).all()
        assert (crops[1-index][pixel]==132).all()


@given(st.sampled_from([0,1]),st.floats(-.16,.16),st.integers(1450,1690))
def test_one_side_can_veto_only_the_extended_route(index,x,mm):
    center=sensor(mm=2700)
    views=[sensor(offset,mm=2700) for offset in SIDE_OFFSETS]
    # Nearest range wins where the projected silhouettes overlap. The
    # obstacle can completely eclipse the target in the affected side eye.
    near=sensor(SIDE_OFFSETS[index],x,mm)
    views[index]=np.where(near,near,views[index])
    reason,registered=inspect_views(POSE,PLANE,center,views,acquiring=False)
    surfaces=[part.xy for view in registered for part in view.parts]
    assert reason is None and len(surfaces)>=2
    assert not any(in_corridor(points,-.91,0) for points in surfaces)
    assert any(in_corridor(points,-.91,.84) for points in surfaces)
    assert any(in_corridor(points,.84,-.91) for points in surfaces)
    assert inspect_depth(POSE,PLANE,center,views) in ("occluded","unverified")
    views[index]=np.zeros_like(center)
    assert inspect_views(POSE,PLANE,center,views,acquiring=False)==("unverified",())


@given(st.sampled_from(SIDE_OFFSETS),st.integers(1100,2000),st.integers(1,4),st.integers(0,65535))
def test_side_memory_needs_independent_range_and_color_changes(offset,mm,gain,new):
    from pipeline.training.vision import SideClearance, SideView, foreground
    depth=sensor(offset,mm=mm)
    pose=dict(POSE,eye=np.array(POSE["eye"])+np.array([offset,0,0]))
    parts=foreground(pose,PLANE,depth).components()
    assert len(parts)==1
    color=np.zeros((512,512,3),dtype=np.uint8)
    color[:]=[15,57,23]
    memory=SideClearance()
    memory.record(SideView(offset,depth,parts),parts,color,70)
    pixels,_=memory.projected()
    # Viewed from either side, the simulated square projects back to center.
    assert abs(pixels[1].mean()-256)<3
    restored=SideView(offset,np.full_like(depth,mm+100),[])
    assert not memory.cleared(restored,color*gain)
    assert not memory.cleared(restored,None)
    changed=color.copy()
    changed[pixels]=[115,58,32]
    assert not memory.cleared(None,changed)
    assert memory.cleared(restored,changed)
    restored.depth[95,np.flatnonzero(depth[95])[0]]=new
    assert memory.cleared(restored,changed)==(mm+15<new<=5000)


@given(st.integers(0,191),st.integers(0,191),st.floats(.85,1.15))
def test_clearance_probe_uses_the_same_optical_ray_or_holds(i,j,zoom):
    from pipeline.training.vision import Clearance
    memory=Clearance()
    memory.ranges[i,j]=1210
    frame=np.full((192,192),2200,dtype=np.uint16)
    # Project the original ray at the new focal length independently.
    pose=dict(POSE,fov=np.degrees(2*np.arctan(np.tan(np.radians(35))/zoom)))
    f=96/np.tan(np.radians(pose["fov"]/2))
    ray=np.array([j+.5-96,96-i-.5])*(np.tan(np.radians(35))/96)
    u,v=np.floor([96+f*ray[0],96-f*ray[1]]).astype(int)
    if min(u,v)<0 or max(u,v)>=192:
        assert not memory.clear(frame,zoom)
    else:
        assert memory.clear(frame,zoom)
        frame[v,u]=0
        assert not memory.clear(frame,zoom)


@pytest.mark.parametrize("offset",SIDE_OFFSETS)
def test_far_color_change_cannot_clear_a_near_bottle(offset):
    from pipeline.training.vision import SideClearance, SideView
    from pipeline.training.vision_floor import FloorWatch
    memory=SideClearance()
    watch=FloorWatch(PLANE)
    depth=np.full((192,192),1400,dtype=np.uint16)
    original=np.full((512,512,3),40,dtype=np.uint8)
    def record(x,y,col):
        part=Foreground(np.arange(80,106),np.full(26,col),np.tile([x,y],(26,1)))
        watch.remember_surface(part.xy)
        memory.record(SideView(offset,depth,[part]),[part],original,70)
    record(2.16,.52,115)
    record(1.85,.87,78)
    first=watch.first_deferred_row(-.8,.31)
    assert first is not None
    now=original.copy()
    now[memory.projected()[0]]=[10,160,50]
    near=memory.projected(first)[0]
    now[near]=original[near]*2
    restored=SideView(offset,np.full_like(depth,2200),[])
    assert not memory.cleared(restored,now,defer_from=first)
    now[near]=[160,45,10]
    assert memory.cleared(restored,now,defer_from=first)
    restored.depth[93,115]=0
    assert not memory.cleared(restored,now,defer_from=first)
