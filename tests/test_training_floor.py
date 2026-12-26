"""Color-only aisle changes, with independent render geometry for pose tests."""
import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st
from pipeline.training import vision_floor
from pipeline.training.vision_floor import FloorImage, FloorWatch


def render(watch, y, fov, exposure=1., obstacle=False):
    # Ray-cast a textured floor and optionally paint an object onto only RGB.
    # The axial range camera always reports the same plane.
    angle=np.deg2rad(38)
    pose=dict(eye=[2.02,y,1.05],right=[1,0,0],look=[0,np.cos(angle),-np.sin(angle)],fov=fov)
    def rays(n):
        u=(np.arange(n)+.5-n/2)*2/n*np.tan(np.deg2rad(fov/2))
        t=1.05/(np.sin(angle)+u*np.cos(angle))
        return t,2.02+t[:,None]*u[None,:],y+t[:,None]*(np.cos(angle)-u[:,None]*np.sin(angle))
    t,x,z=rays(512)
    base=93+25*np.sin(12*x)+16*np.cos(20*z)
    rgb=np.stack([base+12,base,base-14],axis=-1)
    if obstacle:
        rgb[(abs(x-2.15)<.065)&(abs(z-.68)<.15)]=[210,200,40]
    depth=np.repeat(np.clip(1000*rays(192)[0],0,65535).astype(np.uint16)[:,None],192,axis=1)
    return watch.sample(pose,np.clip(rgb*exposure,0,255).astype(np.uint8),depth)


@given(st.floats(1.90,2.14),st.floats(.45,1.25),st.integers(0,2),st.sampled_from((0,-220,220)))
def test_clearing_a_teaching_position_requires_floor_in_every_view(x,y,changed,range_error):
    watch=FloorWatch([0.,0.,0.])
    angle=np.deg2rad(38)
    slope=(1-(np.arange(192)+.5)/96)*np.tan(np.deg2rad(35))
    axial=1.05/(np.sin(angle)-slope*np.cos(angle))
    depth=np.repeat(np.rint(1000*axial).astype(np.uint16)[:,None],192,axis=1)
    views=[(dict(eye=[2.02+offset,-.35,1.05],right=[1.,0.,0.],look=[0.,np.cos(angle),-np.sin(angle)],fov=70.),depth)
           for offset in (0.,-.12,.12)]
    assert watch.sees_clear_patch([x,y],views)
    assert not watch.sees_clear_patch([x,y],views[:2])
    pose,_=views[changed]
    fault=np.zeros_like(depth) if range_error==0 else (depth.astype(int)+range_error).astype(np.uint16)
    views[changed]=(pose,fault)
    assert not watch.sees_clear_patch([x,y],views)


@given(st.floats(1.87,2.29),st.floats(.85,1.25),st.floats(.022,.026),st.booleans(),st.integers(0,2))
def test_witness_floor_reference_vetoes_a_shallow_surface_under_shared_drift(x,y,bias,range_drift,missing):
    from pipeline.training.vision import camera_rays

    watch=FloorWatch([0.,0.,0.])
    site=np.array([x,y])
    angle=np.deg2rad(38)
    rows,cols=np.indices((192,192))
    empty,occupied,without_reference=[],[],[]
    for index,offset in enumerate((0.,-.15,.15)):
        pose=dict(eye=[2.02+offset,-.35,1.05],right=[1.,0.,0.],look=[0.,np.cos(angle),-np.sin(angle)],fov=70.)
        eye,rays=camera_rays(pose,rows.ravel(),cols.ravel())
        slope=np.minimum(rays[:,2],-.001)
        ground=-eye[2]/slope
        surface=(.05-eye[2])/slope
        points=eye[:2]+surface[:,None]*rays[:,:2]
        on_prop=(np.abs(points-site)<[.18,.13]).all(axis=1)
        gain=1.+bias/eye[2] if range_drift else 1.
        if not range_drift:
            pose=dict(pose,eye=[*pose["eye"][:2],eye[2]-bias])
        ranges=np.rint(ground*gain*1000).clip(0,6000).astype(np.uint16).reshape(rows.shape)
        raised=np.where(on_prop,surface,ground)
        faulty=np.rint(raised*gain*1000).clip(0,6000).astype(np.uint16).reshape(rows.shape)
        empty.append((pose,ranges))
        occupied.append((pose,faulty))
        footprint=eye[:2]+ground[:,None]*rays[:,:2]
        near=(np.linalg.norm(footprint-site,axis=1)<.19).reshape(rows.shape)
        without_reference.append((pose,np.where(near,ranges,0) if index==missing else ranges))

    # The centre return fits inside the original 3.5 cm band in every eye.
    assert all(watch.project_floor(np.array([[x,y,0.]]),pose,depth)[2][0] for pose,depth in occupied)
    assert watch.witness_patch_evidence(site,empty)==(True,False)
    assert watch.witness_patch_evidence(site,occupied)==(False,True)
    assert watch.witness_patch_evidence(site,without_reference)==(False,False)


@pytest.mark.parametrize("mount",[0.,.08])
def test_shallow_witness_sees_raised_surface_beyond_the_floor_disk(mount):
    from pipeline.training.vision import camera_rays

    watch=FloorWatch([0.,0.,0.])
    site=np.array([2.18,1.20])
    bounds=np.array([[2.00,1.14,0.],[2.36,1.36,.05]])
    angle=np.deg2rad(15)
    rows,cols=np.indices((192,192))
    clear,occupied=[],[]
    for offset in (0.,-.15,.15):
        pose=dict(eye=[2.02+mount+offset,-.66,.27],right=[1.,0.,0.],look=[0.,np.cos(angle),-np.sin(angle)],fov=70.)
        eye,rays=camera_rays(pose,rows.ravel(),cols.ravel())
        ground=-eye[2]/np.minimum(rays[:,2],-.001)
        box=(bounds[:,None,:]-eye)/rays
        enter=np.min(box,axis=0).max(axis=1)
        leave=np.max(box,axis=0).min(axis=1)
        hit=(leave>=enter)&(enter>.1)
        for sample,distance in [(clear,ground),(occupied,np.where(hit,np.minimum(ground,enter),ground))]:
            depth=np.rint(1000*distance+110).clip(0,6000).astype(np.uint16).reshape(rows.shape)
            sample.append((pose,depth))

    assert watch.witness_patch_evidence(site,clear)==(True,False)
    assert watch.witness_patch_evidence(site,occupied)==(False,True)


@given(st.sampled_from([(.30,15,120),(1.10,43,50)]),st.floats(-.85,-.25),st.floats(-.05,.05))
def test_route_range_veto_requires_a_widespread_below_floor_measurement(camera,origin,lateral):
    from pipeline.training.vision import camera_rays

    floor=FloorWatch([0.,0.,0.])
    height,pitch,error=camera
    angle=np.deg2rad(pitch)
    pose=dict(eye=[2.02+lateral,origin,height],right=[1.,0.,0.],
              look=[0.,np.cos(angle),-np.sin(angle)],fov=70.)
    rows,cols=np.indices((192,192))
    _,rays=camera_rays(pose,rows.ravel(),cols.ravel())
    distance=-height/np.minimum(rays[:,2],-.001)
    valid=(distance>=.1)&(distance<=4.8)
    clean=np.where(valid,np.rint(1000*distance),0).astype(np.uint16).reshape(rows.shape)
    biased=np.where(clean>0,clean+error,0).astype(np.uint16)
    intermittent=clean.copy()
    intermittent[50:77,75:105]=biased[50:77,75:105]
    intermittent[100:115,80:95]=0

    assert floor.range_below_floor(pose,biased)
    assert not floor.range_below_floor(pose,clean)
    assert not floor.range_below_floor(pose,intermittent)


@given(st.floats(.016,.028),st.floats(.021,.033),st.floats(.70,.80))
def test_low_route_patch_uses_scanned_floor_and_requires_two_eyes(base,raised,y):
    from pipeline.training.vision import camera_rays

    plane=FloorWatch([0.,0.,0.])
    watch=FloorWatch(plane.plane,scan_surface=np.full(plane.points.shape[:2],base))
    pitch=np.deg2rad(29.)
    rows,cols=np.indices((192,192))
    clear,obstructed=[],[]
    for offset in (0.,-.15,.15):
        pose=dict(eye=[2.02+offset,-.61,.65],right=[1.,0.,0.],look=[0.,np.cos(pitch),-np.sin(pitch)],fov=70.)
        eye,rays=camera_rays(pose,rows.ravel(),cols.ravel())
        slope=np.minimum(rays[:,2],-.001)
        ground=(base-eye[2])/slope
        surface=(base+raised-eye[2])/slope
        hit=eye[:2]+surface[:,None]*rays[:,:2]
        middle=(np.abs(hit-[2.06,y])<[.13,.10]).all(axis=1)
        for views,distance in ((clear,ground),(obstructed,np.where(middle,surface,ground))):
            depth=np.rint(1000*distance).clip(100,5000).astype(np.uint16).reshape(rows.shape)
            views.append((pose,depth))

    assert not watch.raised_route_patch(clear,-.9,1.0)
    assert not watch.raised_route_patch(obstructed[:1]+clear[1:],-.9,1.0)
    assert not watch.raised_route_patch(obstructed,-.9,.15)
    assert watch.raised_route_patch(obstructed,-.9,1.0)


@pytest.mark.parametrize("fov",[68.,70.,71.])
@pytest.mark.parametrize("exposure",[.55,1.,1.3])
def test_floor_motion_and_exposure_do_not_hide_a_new_patch(fov,exposure):
    watch=FloorWatch([0.,0.,0.])
    watch.reference=render(watch,-.81,70)
    assert not watch.changed(render(watch,-.61,fov,exposure),-.85,.9)
    added=render(watch,-.61,fov,exposure,True)
    assert not watch.changed(added,-.85,.05)
    assert watch.changed(added,-.85,.9)
    assert watch.changed(added,.9,-.85)
    assert not watch.changed(watch.reference,-.85,.9)


@given(st.integers(0,42),st.integers(8,47),st.floats(.6,1.25))
def test_arbitrary_floor_changes_ignore_unobserved_regions(x,y,gain):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.full(watch.points.shape,100,dtype=np.float32)
    valid=np.ones(rgb.shape[:2],dtype=bool)
    old=FloorImage(rgb,valid)
    watch.reference=old
    now=FloorImage(rgb*gain,valid.copy())
    assert not watch.changed(now,-.7,1.1)
    region=np.s_[y:y+8,x:x+10]
    now.rgb[region]=[16,27,71]
    old.visible[region]=False
    assert not watch.changed(now,-.7,1.1)
    old.visible[region]=True
    now.visible[region]=False
    assert not watch.changed(now,-.7,1.1)
    now.visible[region]=True
    assert watch.changed(now,-.7,1.1)
    # Losing a patch after a positive sighting cannot clear the hold.
    now.visible[region]=False
    assert watch.changed(now,-.7,1.1)
    assert not watch.changed(old,-.7,1.1)


def test_a_longer_route_keeps_the_earlier_clear_reference():
    watch=FloorWatch([0.,0.,0.])
    clean=render(watch,-.81,70)
    watch.accept(clean)
    for step in range(6):
        image=render(watch,-.81+step*.02,70,1.15,True)
        assert not watch.changed(image,-.7,.05)
        watch.accept(image)
    assert watch.changed(image,-.7,.9)
    assert watch.pending and watch.changed(None,-.7,.9)
    assert not watch.changed(clean,-.7,.9)
    watch.accept(clean)
    assert not watch.pending


@given(st.integers(9, 54), st.integers(0, 40), st.floats(.75, 1.25))
def test_sighting_beyond_current_leg_preserves_floor_for_future_clearance(row, column, gain):
    watch = FloorWatch([0., 0., 0.])
    rgb = np.full(watch.points.shape, 110, dtype=np.float32)
    visible = np.ones(rgb.shape[:2], dtype=bool)
    clean = FloorImage(rgb, visible)
    watch.accept(clean)
    patch = np.s_[row:row+8, column:column+10]
    future = watch.points[patch][:, :, :2].reshape(-1, 2)
    current_stop = watch.y[row]-.46
    later_stop = watch.y[row+8]
    watch.protect_future_floor(future, -.6, current_stop)
    assert watch.deferred[patch].all()
    assert not (watch.deferred & watch.route_rows(-.6, current_stop)[:, None]).any()

    # Several individually plausible floor readings must not accumulate
    # into a new reference while the current short leg is still clear.
    for intensity in (95, 80, 65, 50):
        frame = FloorImage(rgb.copy(), visible)
        frame.rgb[patch] = intensity
        assert not watch.changed(frame, -.6, current_stop)
        watch.accept(frame)
        assert watch.reference is clean

    other_eye = FloorImage(rgb*gain, visible.copy())
    assert not watch.stereo_clear(frame, other_eye, current_stop, later_stop)
    other_eye.visible[patch] = False
    assert not watch.stereo_clear(clean, other_eye, current_stop, later_stop)
    other_eye.visible[patch] = True
    assert not watch.changed(clean, current_stop, later_stop)
    assert watch.stereo_clear(clean, other_eye, current_stop, later_stop)
    watch.accept(clean)
    assert not watch.deferred.any() and not watch.disputed.any()


@given(st.integers(10, 47), st.integers(2, 37), st.integers(30, 69))
def test_existing_stereo_dispute_can_clear_scattered_floor_edge_noise(row, column, amplitude):
    watch = FloorWatch([0., 0., 0.])
    rgb = np.full(watch.points.shape, 110, dtype=np.float32)
    visible = np.ones(rgb.shape[:2], dtype=bool)
    clean = FloorImage(rgb, visible)
    watch.accept(clean)
    patch = np.s_[row:row+8, column:column+12]
    coherent = FloorImage(rgb.copy(), visible)
    coherent.rgb[patch] += 55
    assert not watch.stereo_clear(coherent, clean, -.6, 1.25)
    assert watch.start_required[patch].all()

    rows, columns = np.indices((8, 12))
    edges = FloorImage(rgb.copy(), visible)
    shifted = (rows+columns)%3 == 0
    edges.rgb[patch] += (shifted*((-1)**rows)*amplitude)[..., None]
    missing = FloorImage(rgb, visible.copy())
    missing.visible[row:row+2, column:column+12] = False
    assert not watch.stereo_clear(edges, missing, -.6, 1.25)
    assert watch.stereo_clear(edges, clean, -.6, 1.25)
    watch.accept(edges)
    assert not watch.disputed.any()


@given(st.integers(0,105),st.integers(0,44),st.integers(0,48))
def test_vote_support_at_image_edges(i,j,n):
    changed=np.zeros((111,52),dtype=bool)
    patch=np.arange(48).reshape(6,8)<n
    changed[i:i+6,j:j+8]=patch
    assert np.array_equal(FloorWatch.patches(changed),changed & (n>=29))


@given(st.floats(.34,.60),st.integers(0,20),st.integers(10,40))
def test_shadow_requires_consistent_detail_in_both_views(ratio,x,y):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(17).uniform(80,200,watch.points.shape).astype(np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,valid))
    area=np.s_[y:y+16,x:x+19]
    dark=FloorImage(rgb.copy(),valid.copy())
    dark.rgb[area]*=ratio
    other=FloorImage(dark.rgb*.87,valid.copy())
    assert watch.changed(dark,-.8,1.)
    assert watch.shadow(dark,other,-.8,1.)
    assert not watch.shadow(dark,None,-.8,1.)
    assert not watch.shadow(dark,watch.reference,-.8,1.)
    other.visible[area]=False
    assert not watch.shadow(dark,other,-.8,1.)
    other.visible[area]=True
    other.rgb[area]=np.roll(other.rgb[area],3,axis=1)
    assert not watch.shadow(dark,other,-.8,1.)
    other.rgb[area]=52
    assert not watch.shadow(dark,other,-.8,1.)


def test_darkening_a_uniform_surface_has_no_stereo_texture_evidence():
    watch=FloorWatch([0.,0.,0.])
    rgb=np.full(watch.points.shape,155,dtype=np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,valid))
    flat=FloorImage(rgb.copy(),valid.copy())
    flat.rgb[12:34,14:36]*=.5
    assert watch.changed(flat,-.8,1.)
    assert not watch.shadow(flat,flat,-.8,1.)


@given(st.floats(.36,.60),st.integers(8,21),st.integers(12,32))
def test_surveyed_floor_distinguishes_startup_shadow_and_insert(ratio,x,y):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(19).uniform(85,210,watch.points.shape).astype(np.float32)
    visible=np.ones(rgb.shape[:2],bool)
    reference=FloorImage(rgb,visible)
    dark=FloorImage(rgb.copy(),visible)
    dark.rgb[y:y+18,x:x+22]*=ratio
    side=FloorImage(dark.rgb*.89,visible)
    assert watch.surveyed_color((reference,),reference,reference,-.8,1.)=="clear"
    assert watch.surveyed_color((reference,),dark,side,-.8,1.)=="shadow"
    watch.verified_region=watch.candidate_region
    changed=FloorImage(dark.rgb.copy(),visible)
    changed.rgb[y+5:y+12,x+5:x+15]=43
    other=FloorImage(changed.rgb*.89,visible)
    assert watch.surveyed_color((reference,changed),changed,other,-.8,1.)=="unverified"
    assert watch.reference is None and not watch.pending


@given(st.floats(.70,.75),st.floats(.25,.29),st.integers(8,21),st.integers(12,32))
def test_colored_shadow_requires_shared_floor_texture_and_dimming(red,blue,x,y):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(21).uniform(90,210,watch.points.shape).astype(np.float32)
    visible=np.ones(rgb.shape[:2],bool)
    reference=FloorImage(rgb,visible)
    area=np.s_[y:y+17,x:x+22]

    def tinted(channels):
        render=rgb.copy()
        render[area]*=channels
        return FloorImage(render,visible)

    center=tinted([red,.47,blue])
    side=FloorImage(center.rgb*.89,visible)
    assert watch.surveyed_color((reference,),center,side,-.8,1.)=="shadow"
    watch.verified_region=watch.candidate_region
    assert watch.surveyed_color((reference,),center,tinted([blue,.47,red]),-.8,1.)=="unverified"
    light=tinted([1.10,.47,blue])
    assert watch.surveyed_color((reference,),light,light,-.8,1.)=="unverified"
    center.rgb[y+6:y+13,x+6:x+16]=(31,22,16)
    side=FloorImage(center.rgb*.89,visible)
    assert watch.surveyed_color((reference,),center,side,-.8,1.)=="unverified"


@given(st.floats(.40,.65),st.floats(.70,.76),st.integers(6,19))
def test_colored_moving_boundary_needs_shared_tint_and_intact_texture(fraction,red,x):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(15).normal(125,14,watch.points.shape).astype(np.float32)
    visible=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,visible))
    tint=np.array([red,.47,.27])
    area=np.s_[12:32,x:x+26]
    edge=np.s_[12:32,x]
    def image(shade):
        sample=rgb.copy()
        sample[area]*=tint
        sample[edge]=rgb[edge]*(1-shade*(1-tint))
        return FloorImage(sample,visible)
    left,right=image(fraction),image(fraction+.12)
    assert watch.changed(image(1.),-.7,1.)
    assert watch.changed(left,-.7,1.)
    assert watch.shadow(left,right,-.7,1.)
    assert not watch.shadow(left,image(0.),-.7,1.)
    for view in (left,right):
        view.rgb[16:26,x+4:x+14]=[90,59,34]
    assert not watch.shadow(left,right,-.7,1.)


@given(st.integers(12,29),st.integers(10,30))
def test_wide_shadow_requires_two_complete_surveys_and_live_detail(y,x):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(37).uniform(90,190,watch.points.shape).astype(np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    center=FloorImage(rgb.copy(),valid.copy())
    center.rgb[12:30,10:31]*=[.74,.47,.27]
    side=FloorImage(center.rgb.copy(),valid.copy())
    reference=FloorImage(rgb,valid)
    watch.accept(reference)
    assert watch.changed(center,-.7,1.)
    watch.verified_region=watch.required.copy()
    eyes=np.array([[0.,i*.25,1.] for i in range(4)])
    atlas=vision_floor.FloorColorMap(eyes,np.stack([rgb]*4),np.stack([valid]*4))
    atlas.visible[:2,y,x]=False
    def corroborated():
        return watch.surveyed_texture(atlas,eyes[0],center,side,-.7,1.)
    assert corroborated()
    atlas.visible[2,y,x]=False
    assert not corroborated()
    atlas.visible[2,y,x]=True
    side.visible[y,x]=False
    assert not corroborated()
    side.visible[y,x]=True
    atlas.rgb[2]=np.roll(rgb,4,axis=0)
    assert not corroborated()
    atlas.rgb[2]=rgb
    for image in (center,side):
        image.rgb[15:26,13:25]=[100,65,36]
    assert not corroborated()
    assert watch.reference is reference and watch.pending


def test_floor_color_requires_matching_calibration_and_complete_arrays(tmp_path,monkeypatch):
    file=tmp_path/"floor.npz"
    monkeypatch.setattr(vision_floor,"floor_color_path",lambda: file)
    monkeypatch.setattr(vision_floor,"floor_color_key",lambda: "registered")
    load=vision_floor.scanned_floor_color
    eyes=np.array([[[2,-.8,1.1],[2,.4,1.1]],[[2,-.6,.3],[2,.4,.4]]])
    shape=(*eyes.shape[:2],len(vision_floor.ROW_CENTERS),len(vision_floor.COLUMN_CENTERS))
    visible=np.ones(shape,bool)
    rgb=np.zeros((*shape,3),np.float32)
    rgb[1,0]=137
    rgb[1,1]=119
    try:
        load.cache_clear()
        assert load("g1") is None
        for key, values in (("stale",rgb),("registered",rgb[:,:-1])):
            np.savez_compressed(file,key=key,eyes=eyes,rgb=values,visible=visible)
            load.cache_clear()
            assert load("g1") is None
        file.write_bytes(b"PK\x03\x04")
        load.cache_clear()
        assert load("g1") is None
        np.savez_compressed(file,key="registered",eyes=eyes,rgb=rgb,visible=visible)
        load.cache_clear()
        assert load("g1").nearest([2,-.8,1.1])[0].rgb.mean()==0
        assert load("go2").nearest([2,-.7,.29])[0].rgb.mean()==137
        assert load("go2").nearest([2,.3,.39])[0].rgb.mean()==119
    finally:
        load.cache_clear()


@given(st.integers(0,48),st.booleans())
def test_floor_reframe_needs_missing_prior_shadow_on_the_route(count,missing_left):
    watch=FloorWatch([0.,0.,0.])
    valid=np.ones(watch.points.shape[:2],bool)
    full=FloorImage(np.zeros_like(watch.points),valid)
    cropped=FloorImage(full.rgb,valid.copy())
    cropped.visible[20,:count]=False
    pair=(cropped,full) if missing_left else (full,cropped)
    watch.accept(full)
    watch.required=valid.copy()
    assert not watch.shadow_left_view(*pair,-.7,1.)
    watch.verified_region=valid.copy()
    assert not watch.shadow_left_view(full,None,-.7,1.)
    assert not watch.shadow_left_view(*pair,1.3,2.)
    assert watch.shadow_left_view(*pair,-.7,1.)==(count>=29)
    assert watch.reframed_coverage(*pair,-.7,1.)==(count==0)
    assert watch.reframed_coverage(*pair,1.3,2.)
    assert not watch.reframed_coverage(full,None,-.7,1.)
    assert watch.pending and watch.required.all()


def test_verified_shadow_can_leave_view_but_cannot_expand_into_a_new_patch():
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(54).uniform(90,210,watch.points.shape).astype(np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,valid))
    original=np.s_[10:30,10:30]
    dark=FloorImage(rgb.copy(),valid.copy())
    dark.rgb[original]*=.44
    assert watch.changed(dark,-.7,.95)
    assert watch.shadow(dark,dark,-.7,.95)
    watch.accept(dark)
    confirmed=watch.verified_region.copy()
    for x in (10,11):
        cropped=FloorImage(dark.rgb.copy(),valid.copy())
        cropped.visible[:24]=False
        cropped.visible[:,x+10:]=False
        assert watch.changed(cropped,-.7,.95)
        assert watch.shadow(cropped,cropped,-.7,.95)
        watch.accept(cropped)
        assert np.array_equal(watch.verified_region,confirmed)
    remote=FloorImage(rgb.copy(),valid.copy())
    remote.rgb[38:44,30:40]*=.44
    assert watch.changed(remote,-.7,.95)
    assert not watch.shadow(remote,remote,-.7,.95)


@given(st.integers(3,12),st.integers(8,30),st.floats(.36,.58))
def test_moving_shadow_needs_both_views_of_the_vacated_strip(shift,y,ratio):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(314).uniform(80,180,watch.points.shape).astype(np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,valid))
    def shadow_at(x):
        image=FloorImage(rgb.copy(),valid.copy())
        image.rgb[y:y+19,x:x+22]*=ratio
        return image
    first=shadow_at(6)
    second=shadow_at(6+shift)
    assert watch.changed(first,-.7,1.)
    assert watch.changed(second,-.7,1.)
    assert not watch.shadow(second,first,-.7,1.)
    side=shadow_at(6+shift)
    side.visible[y:y+19,6:6+shift]=False
    assert not watch.shadow(second,side,-.7,1.)
    assert watch.shadow(second,second,-.7,1.)
    assert watch.pending
    watch.accept(second)
    assert not watch.pending and np.array_equal(watch.reference.rgb,rgb)


@given(st.integers(12,30),st.integers(10,22),st.booleans())
def test_small_patch_can_erase_local_detail_inside_a_verified_shadow(x,y,left):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(271).uniform(70,150,watch.points.shape).astype(np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,valid))
    shadow=FloorImage(rgb.copy(),valid)
    shadow.rgb[9:34,9:41]*=.45
    assert watch.changed(shadow,-.7,1.) and watch.shadow(shadow,shadow,-.7,1.)
    watch.accept(shadow)
    muted=FloorImage(shadow.rgb.copy(),valid)
    muted.rgb[y:y+5,x:x+7]=49
    main,side=(muted,shadow) if left else (shadow,muted)
    assert watch.changed(main,-.7,1.)
    assert not watch.shadow(main,side,-.7,1.)
    assert watch.changed(shadow,-.7,1.) and watch.shadow(shadow,shadow,-.7,1.)


def test_a_second_change_cannot_be_forgotten_during_the_first_hold():
    watch=FloorWatch([0.,0.,0.])
    rgb=np.full(watch.points.shape,130,dtype=np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    watch.accept(FloorImage(rgb,valid))
    first=FloorImage(rgb.copy(),valid.copy())
    first.rgb[8:32,3:24]=30
    assert watch.changed(first,-.7,1.)
    first.rgb[13:20,35:44]=40
    assert watch.changed(first,-.7,1.)
    cleared=FloorImage(rgb.copy(),valid.copy())
    cleared.visible[13:20,35:44]=False
    assert watch.changed(cleared,-.7,1.)
    assert not watch.shadow(cleared,cleared,-.7,1.)
    assert not watch.changed(watch.reference,-.7,1.)


@given(st.integers(0,42),st.integers(5,43),st.floats(.65,1.35))
def test_startup_stereo_disagreement_needs_a_fresh_clear_view(x,y,gain):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.random.default_rng(78).uniform(65,155,watch.points.shape).astype(np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    center=FloorImage(rgb,valid)
    side=FloorImage(rgb*gain,valid.copy())
    assert not watch.stereo_clear(center,None,-.7,1.)
    assert watch.stereo_clear(center,side,-.7,1.)
    area=np.s_[y:y+8,x:x+10]
    side.rgb[area]=12
    assert not watch.stereo_clear(center,side,-.7,1.)
    assert watch.start_required is not None
    side.visible[area]=False
    assert not watch.stereo_clear(center,side,-.7,1.)
    side.rgb[area]=rgb[area]*gain
    assert not watch.stereo_clear(center,side,-.7,1.)
    side.visible[area]=True
    assert watch.stereo_clear(center,side,-.7,1.)
    assert watch.start_required is not None and watch.reference is None
    watch.accept(center)
    assert watch.start_required is None


@given(st.integers(0,39),st.integers(25,44),st.integers(1,6))
def test_stereo_dispute_outside_route_stays_untrusted_until_both_eyes_clear(x,y,steps):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.full(watch.points.shape,110,dtype=np.float32)
    visible=np.ones(rgb.shape[:2],bool)
    clean=FloorImage(rgb,visible)
    suspect=FloorImage(rgb.copy(),visible.copy())
    area=np.s_[y:y+8,x:x+12]
    suspect.rgb[area]=24
    assert watch.stereo_clear(suspect,clean,-.8,0.)
    watch.accept(suspect)
    for step in range(steps):
        assert not watch.reference.visible[area].any()
        assert not watch.changed(suspect,-.8+.02*step,0.)
        watch.accept(suspect)
    assert not watch.stereo_clear(suspect,clean,-.7,1.)
    hidden=FloorImage(rgb,visible.copy())
    hidden.visible[area]=False
    assert not watch.stereo_clear(clean,hidden,-.7,1.)
    assert watch.stereo_clear(clean,clean,-.7,1.)
    assert not watch.reference.visible[area].any()
    assert not watch.changed(clean,-.7,1.)
    watch.accept(clean)
    assert watch.reference.visible[area].all() and not watch.disputed.any()
    assert watch.changed(suspect,-.7,1.)


@pytest.mark.parametrize("left",[True,False])
def test_partial_extension_rechecks_caps_above_a_uniform_object_base(left):
    watch=FloorWatch([0.,0.,0.])
    rgb=np.full(watch.points.shape,125,dtype=np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    clean=FloorImage(rgb,valid)
    center=FloorImage(rgb.copy(),valid)
    right=FloorImage(rgb.copy(),valid.copy())
    # The flat base looks alike to both eyes. A higher part of the object
    # shows parallax, projected farther along the floor and farther out.
    base=np.s_[24:34,12:22] if left else np.s_[24:34,30:40]
    top=np.s_[40:50,1:11] if left else np.s_[40:50,41:51]
    center.rgb[base]=right.rgb[base]=30
    center.rgb[top]=0
    assert watch.stereo_clear(center,right,-.8,0.)
    watch.accept(center)
    assert not watch.reference.visible[base].any()
    assert not watch.stereo_clear(center,right,-.8,.28)
    right.visible[top]=False
    assert not watch.stereo_clear(clean,right,-.8,.28)
    assert watch.stereo_clear(clean,clean,-.8,.28)
    # A veto between this check and the next frame must not authorize
    # learning the suspect face from a different camera sample.
    watch.accept(FloorImage(rgb.copy(),valid.copy()))
    assert not watch.reference.visible[base].any() and watch.front.any()
    assert watch.stereo_clear(clean,clean,-.8,.28)
    watch.accept(clean)
    assert watch.reference.visible[24:29,base[1]].all()
    assert not watch.front.any()


@given(st.floats(.021,2.24),st.floats(-.25,.25),st.floats(.01,.35))
def test_new_stop_must_exclude_the_entire_measured_surface(y,offset,gap):
    watch=FloorWatch([0.,0.,0.])
    assert not watch.beyond_stop(-.91,.0)
    watch.remember_surface(np.array([[2.02+offset,y]]))
    # Inclusive safety boundary, including the leading edge of the first cell.
    assert not watch.beyond_stop(-.91,y-.40)
    assert not watch.beyond_stop(y-.40,-.91)
    if gap>.03:
        assert watch.beyond_stop(-.91,y-.40-gap)
    watch.remember_surface(np.array([[2.02,.04]]))
    assert not watch.beyond_stop(-.91,.0)


def test_deferred_obstacle_needs_fresh_stereo_when_it_reenters_the_route():
    watch=FloorWatch([0.,0.,0.])
    rgb=np.full(watch.points.shape,105,dtype=np.float32)
    valid=np.ones(rgb.shape[:2],bool)
    clean=FloorImage(rgb,valid)
    watch.accept(clean)
    area=np.s_[25:35,9:23]
    watch.remember_surface(watch.points[area][:,:,:2].reshape(-1,2))
    assert watch.beyond_stop(-.8,.01) and not watch.beyond_stop(-.8,.4)
    assert watch.stereo_clear(clean,clean,-.8,.01)
    watch.accept(clean,defer_from=watch.first_deferred_row(-.8,.01))
    footprint=watch.disputed.copy()
    assert footprint.any() and watch.reference is clean
    # After a dropout, the apparent silhouette can extend well beyond
    # the original depth returns. It must never enter the reference.
    leaked=FloorImage(rgb.copy(),valid.copy())
    leaked.rgb[36:54,8:24]=52
    for _ in range(4):
        assert not watch.changed(leaked,-.7,.01)
        watch.accept(leaked)
        assert watch.reference is clean
    assert watch.changed(leaked,-.7,1.)
    assert not watch.changed(clean,-.7,1.)
    side=FloorImage(rgb.copy(),valid.copy())
    side.visible[footprint]=False
    assert not watch.stereo_clear(clean,side,-.65,.4)
    assert not watch.stereo_clear(clean,None,-.65,.4)
    side.visible[footprint]=True
    side.rgb[footprint]=23
    assert not watch.stereo_clear(clean,side,-.65,.4)
    assert watch.stereo_clear(clean,clean,-.65,.4)
    watch.accept(clean)
    assert not watch.disputed.any() and watch.reference.visible[footprint].all()
