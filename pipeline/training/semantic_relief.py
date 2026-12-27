"""Score contradictions on shaded relief of the observed depth proposal."""
import numpy as np

from . import semantic_competition, semantic_model, semantic_owl


MAX_DEPTH_STEP_M = .012
MIN_VALID_FRACTION = .5
LIGHT = np.array([-.4,-.5,-1.])
LIGHT /= np.linalg.norm(LIGHT)


def shade(candidate, depth, camera):
    transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    local = (candidate.grasp_cloud[0]-transform[:3,3])@transform[:3,:3]
    focal = np.array([camera["fx"],camera["fy"]])
    principal = np.array([camera["cx"],camera["cy"]])
    pixels = np.rint(local[:,:2]/local[:,2,None]*focal+principal).astype(int)
    h,w = candidate.crop.shape[:2]
    origin = np.clip(np.floor((pixels.min(axis=0)+pixels.max(axis=0))/2-[w/2,h/2]),
                     0,[depth.shape[1]-w,depth.shape[0]-h]).astype(int)
    xx,yy = (pixels-origin).T
    inside = (xx>=0)&(xx<w)&(yy>=0)&(yy<h)
    x,y = origin
    z = np.zeros((h,w))
    z[yy[inside],xx[inside]] = depth[y+yy[inside],x+xx[inside]]
    observed = np.isfinite(z)&(z>0.)
    z = np.where(observed,z,0.)
    v,u = np.indices(z.shape)
    points = np.stack(((u+x-principal[0])*z/focal[0],(v+y-principal[1])*z/focal[1],z),axis=-1)
    horizontal = observed[:,1:] & observed[:,:-1] & (np.abs(np.diff(z,axis=1))<=MAX_DEPTH_STEP_M)
    vertical = observed[1:,:] & observed[:-1,:] & (np.abs(np.diff(z,axis=0))<=MAX_DEPTH_STEP_M)
    dx,dy = np.zeros_like(points),np.zeros_like(points)
    edge_x = np.diff(points,axis=1)*horizontal[...,None]
    edge_y = np.diff(points,axis=0)*vertical[...,None]
    dx[:,:-1] += edge_x
    dx[:,1:] += edge_x
    dy[:-1,:] += edge_y
    dy[1:,:] += edge_y
    normals = np.cross(dy,dx)
    lengths = np.linalg.norm(normals,axis=-1)
    valid = observed & (lengths>0.)
    crop = np.full_like(candidate.crop,128)
    lighting = (normals[valid]/lengths[valid,None])@LIGHT
    crop[valid] = np.rint(64.+168.*np.clip(lighting,0.,1.))[:,None]
    return crop,int(valid.sum()),float(valid.sum()/len(pixels))


def corroborate(candidate, depth, camera, query, rivals, model, confirm, min_pixels):
    from .semantic_perception import MIN_RATIO

    def skip(reason, fraction=None):
        return dict(ran=False,reason=reason,valid_fraction=fraction)

    if candidate.grasp_cloud is None or not len(candidate.grasp_cloud[0]):
        return skip("no_depth_cloud")
    if not rivals or model is None:
        return skip("no_rivals")
    batch = getattr(getattr(confirm,"__self__",None),"scores_for_queries",None)
    if batch is None:
        return skip("no_batched_owl")
    crop,pixels,fraction = shade(candidate,depth,camera)
    if pixels<min_pixels or fraction<MIN_VALID_FRACTION:
        return skip("insufficient_normals",fraction)
    phrases = (query,*rivals[:semantic_competition.WIDE_RIVAL_LIMIT])
    features = model.images((((crop.shape[1],crop.shape[0]),crop.tobytes()),))
    with model.torch.inference_mode():
        logits = features @ model.text(phrases).T * model.model.logit_scale.exp() + model.model.logit_bias
        if logits.shape!=(1,len(phrases)*len(semantic_model.TEMPLATES)):
            return dict(ran=True,reason="invalid_scores",valid_fraction=fraction)
        siglip = logits.reshape(len(phrases),len(semantic_model.TEMPLATES)).mean(dim=-1)
        siglip = np.asarray(siglip.float().cpu(),dtype=float)
    owl = np.asarray(batch(crop,phrases),dtype=float)
    if (owl.shape!=(len(phrases),) or not np.isfinite(owl).all() or
            np.any((owl<0.)|(owl>1.)) or not np.isfinite(siglip).all()):
        return dict(ran=True,reason="invalid_scores",valid_fraction=fraction)
    gap = np.log(MIN_RATIO)
    winners = [i for i in range(1,len(phrases)) if siglip[i]-siglip[0]>=gap
               and owl[i]>=semantic_owl.STRONG_SCORE and owl[i]>=owl[0]+semantic_owl.STRONG_MARGIN]
    result = dict(ran=True,valid_fraction=fraction,request_siglip=float(siglip[0]),request_owl=float(owl[0]))
    best = max(winners or range(1,len(phrases)),key=lambda i:owl[i])
    return dict(result,reason="contradiction" if winners else "not_corroborated",
                prompt=phrases[best],siglip=float(siglip[best]),owl=float(owl[best]))
