"""Small, valid bundles and the receiver facts they fit. No robot model, simulator or trained weights is needed."""
import copy
import hashlib
import json

import numpy as np

from pipeline.training import policy_bundle as B

NOW = 1_798_250_000
DAY = 86_400


def digest(data):
    return hashlib.sha256(data).hexdigest()


def profile(robot="g1"):
    """What a receiver knows about itself, in the layout that ``bundle_model.receiver_profile`` produces."""
    joints = [dict(name="manip_x",unit="m",low=-.92,high=.5,max_rate=.45),
              dict(name="wrist",unit="rad",low=-3.2,high=3.2,max_rate=6.28),
              dict(name="jaw",unit="m",low=0.,high=.053,max_rate=.12)]
    if robot=="so101":
        joints = [dict(name=n,unit="rad",low=-1.9,high=1.9,max_rate=3.) for n in ("shoulder_pan","shoulder_lift","gripper")]
    return dict(robot=dict(name=robot,rig=digest(robot.encode()),joints=joints),
                control=dict(rate_hz=20,write_hz=200,heartbeat_timeout_s=.15,max_arrival_age_s=.025,max_observation_age_s=.08,
                             fresh_frames=3),
                runtime=dict(python="3.12",numpy="2.5.5",torch="2.15.0",mujoco="4.1.0",code=digest(b"code")),
                task=dict(kinds=["hold"],station="kitchen"),
                scene=dict(revision=digest(b"room")),
                camera=dict(width=160,height=120,fx=85.7,fy=85.7,cx=79.5,cy=59.5,depth_min=.1,depth_max=4.,rate_hz=20,
                            detail_scale=4,T_base_camera=[0.,-.669,.743,.1,-1.,0.,0.,0.,0.,-.743,-.669,.46,0.,0.,0.,1.]))


def members(manifest, weights=None, scene=None, promotion=None):
    weights = weights or B.tensors_to_bytes({"0.head.weight":np.ones((2,3),np.float32)})
    return {"weights.safetensors":weights,
            "probe.safetensors":B.tensors_to_bytes({"scores":np.zeros(2,np.float32)}),
            "records/scene.json":B.canonical(dict(dict(standin=True,kind="calibrated-room",digest=manifest["scene"]["revision"]),**(scene or {}))),
            "records/promotion.json":B.canonical(dict(dict(standin=True,how="promoted",robot=manifest["robot"]["name"],
                                                           weights=dict(sha256=digest(b"trained"))),**(promotion or {})))}


def bundle(robot="g1", version=1, previous=None, *, facts=None, change=None, scene=None, promotion=None, weights=None):
    """Bytes of a bundle for ``robot``. ``previous`` is the bytes of the one it replaces. ``change`` edits the manifest."""
    manifest = dict(copy.deepcopy(facts or profile(robot)),format=1,simulation_only=True,name=f"grasp-{robot}",version=version,
                    created=NOW-DAY,expires=NOW+30*DAY)
    parts = members(manifest,weights,scene,promotion)
    manifest["model"] = dict(weights_sha256=digest(parts["weights.safetensors"]),source_sha256=digest(b"trained"),training={})
    manifest["scene"]["record"] = "records/scene.json"
    manifest["evidence"] = dict(promotion="records/promotion.json",sha256=digest(parts["records/promotion.json"]))
    manifest["previous"] = None if previous is None else dict(version=B.read(previous).manifest["version"],sha256=digest(previous))
    if change is not None:
        change(manifest)
    return B.pack(manifest,parts)


def rezip(data, edit):
    """Change the raw members of a bundle without fixing anything up. ``edit`` gets a list of (name, bytes) pairs."""
    import io
    import zipfile
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        rows = [(i.filename,z.read(i)) for i in z.infolist()]
    rows = edit(rows) or rows
    out = io.BytesIO()
    with zipfile.ZipFile(out,"w") as z:
        for name,body in rows:
            z.writestr(zipfile.ZipInfo(name),body)
    return out.getvalue()


def remanifest(data, edit):
    """Edit the manifest text of a finished bundle, as an attacker or a broken tool would."""
    def change(rows):
        return [(n,edit(json.loads(b)) if n=="manifest.json" else b) for n,b in rows]
    return rezip(data,change)
