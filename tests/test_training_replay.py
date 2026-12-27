"""Temporal consistency of camera channels and the simulated stationary eye."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

pytest.importorskip("torch")
pytest.importorskip("aiohttp")
from pipeline.training.vision_api import FrameHistory


def pose(x, fov=70):
    return dict(eye=[x,1,2],look=[0,1,0],right=[1,0,0],fov=fov)


def packet(n):
    return [np.full((8,8,3),n,np.uint8),*[np.full((8,8),n+j,dtype=np.uint16) for j in range(3)]]


def repeated(history, view, data):
    return history.repeated(view,data[0],data[1],data[2:])


@given(st.integers(1,12),st.lists(st.integers(0,3),min_size=1,max_size=35))
def test_replay_of_any_channel_cannot_age_itself_out(length,channels):
    history=FrameHistory(4*length)
    for index in range(length):
        assert not repeated(history,pose(index),packet(index))
    for i,channel in enumerate(channels):
        frame=packet(50+i)
        frame[channel]=packet(i%length)[channel]
        assert repeated(history,pose(20),frame)
        assert history.stale_channel==("rgb","center","left","right")[channel]
    assert not repeated(history,pose(20),packet(91))


@pytest.mark.parametrize("key",["eye","look","right","fov"])
def test_same_pose_is_valid_but_any_change_requires_new_sensor_data(key):
    history=FrameHistory()
    point=pose(1)
    for _ in range(3):
        assert not repeated(history,point,packet(1))
    if key=="fov":
        point[key]+=.02
    else:
        point[key][0]+=.01
    assert repeated(history,point,packet(1))
    assert not repeated(history,point,packet(2))


def test_history_is_bounded_and_scoped_to_a_run():
    history=FrameHistory(20)
    for n in range(100):
        assert not repeated(history,pose(n),packet(n))
    assert len(history.seen)==20
    assert repeated(history,pose(101),packet(99))
    assert not repeated(FrameHistory(),pose(101),packet(99))


def test_jpeg_timestamp_cannot_refresh_a_frozen_image():
    import io
    from PIL import Image
    from pipeline.training.vision import decode_color
    image=Image.new("RGB",(512,512),"white")
    image.paste("orange",(20,20,120,120))
    out=io.BytesIO()
    image.save(out,format="JPEG")
    jpeg=out.getvalue()
    history=FrameHistory()
    for n in range(12):
        marker=bytes([255,254,0,3,n])
        changed=jpeg[:2]+marker+jpeg[2:]
        depth=np.full((192,192),1000+n,np.uint16)
        assert history.repeated(pose(n),decode_color(changed),depth,[]) == (n>0)


def kitchen_pattern(seed):
    from PIL import Image
    rng=np.random.default_rng(seed)
    # Smooth walls and textured edges at a mix of frequencies.
    tiles=rng.integers(12,244,(32,32,3),dtype=np.uint8)
    return Image.fromarray(tiles).resize((512,512),Image.Resampling.BILINEAR)


def jpeg_cycle(image,quality=90,sigma=0,seed=0):
    import io
    from PIL import Image
    from pipeline.training.vision import decode_color
    if sigma:
        noise=np.random.default_rng(seed).normal(0,sigma,(512,512,3))
        image=Image.fromarray(np.clip(np.rint(np.asarray(image)+noise),0,255).astype(np.uint8))
    buf=io.BytesIO()
    image.save(buf,'JPEG',quality=quality)
    return decode_color(buf.getvalue())


@given(st.integers(50,95),st.integers(0,9),st.integers(0,2**32-1))
@settings(max_examples=48,deadline=None)
def test_recompressed_image_cannot_follow_another_camera_pose(quality,sigma,seed):
    history=FrameHistory()
    first=jpeg_cycle(kitchen_pattern(seed))
    frame=jpeg_cycle(first,quality,sigma,seed)
    assert not history.repeated(pose(0),first,packet(1)[1],[])
    assert history.repeated(pose(1),frame,packet(2)[1],[])
    # An unaccepted replay cannot poison a legitimate repeat at the original pose.
    assert not history.repeated(pose(0),frame,packet(3)[1],[])
    history.clear()
    assert not history.recent and not history.seen
    assert not history.repeated(pose(1),frame,packet(2)[1],[])


def test_noisy_loop_cannot_age_itself_out_but_a_live_change_can_resume():
    history=FrameHistory()
    originals=[jpeg_cycle(kitchen_pattern(i)) for i in range(4)]
    for i,frame in enumerate(originals):
        assert not history.repeated(pose(i),frame,packet(i)[1],[])
    for i in range(12):
        stale=jpeg_cycle(originals[i%4],72+i,3,i)
        assert history.repeated(pose(5),stale,packet(10+i)[1],[])
    assert len(history.recent)==4
    assert not history.repeated(pose(5),jpeg_cycle(kitchen_pattern(42)),packet(42)[1],[])
    assert len(history.recent)==4


def test_edge_motion_and_uniform_noise_with_equal_residuals_are_distinct():
    x=np.arange(64)[None,:]
    frame=np.broadcast_to(np.where(x%8<4,60,180),(64,64)).astype(np.int16)
    # Identical histograms. In the first image the change tracks strong
    # edges, in the second it is spread evenly across walls and edges.
    motion=frame+np.where(x%4==3,4,0)
    noise=frame+np.where(np.arange(64)[:,None]%4==3,4,0)
    assert np.array_equal(np.sort((motion-frame).ravel()),np.sort((noise-frame).ravel()))
    assert not FrameHistory.near_repeat(frame,motion)
    assert FrameHistory.near_repeat(frame,noise)


@pytest.mark.parametrize("outliers", [1,2,3])
def test_isolated_artifacts_cannot_disguise_a_noisy_repeat(outliers):
    frame=np.full((64,64),100,dtype=np.int16)
    noisy=frame.copy()
    noisy[::2]+=1
    noisy[1::2]-=1
    noisy[0,:outliers]=220
    assert FrameHistory.near_repeat(frame,noisy)
    moved=noisy.copy()
    moved[21:24,20:24]=150
    assert not FrameHistory.near_repeat(frame,moved)


@given(st.lists(st.floats(min_value=0,max_value=.0015),min_size=6,max_size=22))
def test_small_live_steps_get_a_distinct_calibrated_projection(steps):
    history=FrameHistory()
    past=[]
    for x in steps:
        request=pose(x)
        selected=history.next_projection(request)
        assert request==pose(x)
        assert all(selected[k]==request[k] for k in ("eye","look","right"))
        assert abs(selected["fov"]-70)<.25
        assert selected["fov"] not in past[-4:]
        view=tuple(tuple(selected[k]) for k in ("eye","look","right"))+(selected["fov"],)
        history.recent.append((None,view))
        past.append(selected["fov"])
    assert history.next_projection(pose(1))==pose(1)
    history.clear()
    assert history.next_projection(pose(0))==pose(0)


@given(st.floats(-np.pi,np.pi),st.sampled_from(["g1","go2"]))
def test_floor_view_preserves_station_and_rejects_replayed_original(yaw,robot):
    from pipeline.training.vision import floor_view
    right=[np.cos(yaw),np.sin(yaw),0.]
    forward=np.array([-np.sin(yaw),np.cos(yaw),0.])
    def look(degrees):
        pitch=np.deg2rad(degrees)
        return forward*np.cos(pitch)-[0.,0.,np.sin(pitch)]
    initial=dict(pose(0),right=right,look=look(43 if robot=="g1" else 15).tolist())
    wide=floor_view(initial,robot)
    assert wide["eye"]==initial["eye"] and wide["right"]==right
    assert np.allclose(wide["look"],look(67 if robot=="g1" else 47)) and wide["fov"]==100
    history=FrameHistory()
    assert not repeated(history,initial,packet(1))
    assert repeated(history,wide,packet(1))
    for _ in range(6):
        selected=history.next_projection(wide)
        assert abs(selected["fov"]-100)<.25 and selected["floorView"]
        assert all(selected["fov"]!=view[-1] for _,view in history.recent)
        history.recent.append((None,tuple(tuple(selected[k]) for k in ("eye","look","right"))+(selected["fov"],)))


@pytest.mark.parametrize("robot,pitch,height",[("g1",43,1.13),("go2",15,.38)])
def test_floor_tilt_distinguishes_a_live_plane_from_replayed_or_biased_range(robot,pitch,height):
    from pipeline.training.vision import camera_rays, floor_view
    angle=np.deg2rad(pitch)
    original=dict(pose(0),eye=[0.,0.,height],look=[0.,np.cos(angle),-np.sin(angle)])
    wide=floor_view(original,robot)
    def depth(view):
        i,j=np.indices((192,192))
        _,rays=camera_rays(view,i.ravel(),j.ravel())
        distance=height/np.maximum(.001,-rays[:,2])
        return np.rint(np.minimum(distance,6.)*1000).astype(np.uint16).reshape(i.shape)
    for before,after in ((original,wide),(wide,original)):
        history=FrameHistory()
        prior=depth(before)
        assert not history.repeated(before,packet(1)[0],prior,[])
        assert history.repeated(after,packet(2)[0],prior,[])
        noise=np.random.default_rng(77).integers(-10,11,prior.shape)
        biased=(prior.astype(int)+350+noise).astype(np.uint16)
        assert history.repeated(after,packet(3)[0],biased,[])
        assert not history.repeated(after,packet(4)[0],depth(after),[])


def range_image(i):
    y,x=np.indices((192,192))
    return (1400+y*2+((x+7*i)%96)*8).astype(np.uint16)


@given(st.integers(0,2**32-1),st.integers(1,12),st.integers(-12,12))
@settings(max_examples=40,deadline=None)
def test_independent_range_jitter_bias_and_missing_rays(seed,sigma,bias):
    rng=np.random.default_rng(seed)
    source=range_image(1)
    noisy=np.rint(source+rng.normal(bias,sigma,source.shape)).astype(np.uint16)
    source[rng.random(source.shape)<.04]=0
    noisy[rng.random(noisy.shape)<.05]=65535
    prepare=FrameHistory.range_tiles
    assert FrameHistory.range_repeat(prepare(source),prepare(noisy))
    assert not FrameHistory.range_repeat(prepare(range_image(3)),prepare(noisy))


@given(st.integers(0,2**32-1),st.integers(0,2),st.integers(0,9))
@settings(max_examples=24,deadline=None)
def test_supplemental_depth_must_differ_from_recent_normal_and_shifted_views(seed,channel,jitter):
    history=FrameHistory()
    canonical=[range_image(i) for i in (0,3,6)]
    assert not history.repeated(pose(0),packet(0)[0],canonical[0],canonical[1:])
    rng=np.random.default_rng(seed)
    def noisy(image):
        return (image.astype(np.int32)+rng.integers(-jitter,jitter+1,size=image.shape)).astype(np.uint16)

    extra=range_image(9)
    assert not history.fresh_supplemental(pose(-.24),noisy(canonical[channel]))
    assert not history.fresh_supplemental(pose(-.24),np.zeros_like(extra))
    assert history.fresh_supplemental(pose(-.24),extra)
    assert not history.fresh_supplemental(pose(-.36),noisy(extra))
    assert history.fresh_supplemental(pose(-.36),range_image(12))
    history.clear()
    assert history.fresh_supplemental(pose(-.36),extra)


@pytest.mark.parametrize("channel",[0,1,2])
def test_range_loop_rejected_with_all_other_cameras_live(channel):
    history=FrameHistory()
    rng=np.random.default_rng(70+channel)
    def report(i):
        return [range_image(i+offset) for offset in (0,3,6)]
    for i in range(4):
        center,*sides=report(i)
        assert not history.repeated(pose(i),packet(i)[0],center,sides)
    for i in range(4,16):
        images=report(i)
        base=report(i%4)[channel]
        images[channel]=np.rint(base+rng.normal(0,4,base.shape)).astype(np.uint16)
        assert history.repeated(pose(i),packet(i)[0],images[0],images[1:])
        assert history.stale_channel==("center","left","right")[channel]
    assert len(history.ranges)==4 and len(history.seen)==16
    center,*sides=report(16)
    assert not history.repeated(pose(16),packet(16)[0],center,sides)
    history.clear()
    assert not history.ranges and history.stale_channel is None


def test_same_range_is_legitimate_only_at_the_same_pose():
    history=FrameHistory()
    source=range_image(2)
    for n in range(5):
        assert not history.repeated(pose(0),packet(n)[0],source+n,[])
    assert history.repeated(pose(0,69.88),packet(6)[0],source+5,[])
    assert not history.repeated(pose(0,69.88),packet(7)[0],range_image(3),[])


@pytest.mark.parametrize("shared",[1,4])
def test_distributed_depth_boundaries_and_isolated_noise(shared):
    rng=np.random.default_rng(7)
    y,x=np.indices((192,192))
    source=np.where(x%16<8,1200,2100)
    noise=rng.normal(0,3,(192//shared,192//shared)).repeat(shared,axis=0).repeat(shared,axis=1)
    changed=np.rint(source+noise).astype(np.uint16)
    prepare=FrameHistory.range_tiles
    prior=prepare(source)
    assert FrameHistory.range_repeat(prior,prepare(changed))
    # A single edge shifting, or large values unsupported by adjacent
    # surfaces, cannot pass the check. Six independent boundaries can.
    changed[2,7]=2100
    assert FrameHistory.range_repeat(prior,prepare(changed))
    changed[18:99:16,7]=3200
    assert FrameHistory.range_repeat(prior,prepare(changed))
    changed[18:99:16,7]=2100
    assert not FrameHistory.range_repeat(prior,prepare(changed))
