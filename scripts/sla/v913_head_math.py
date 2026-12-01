"""Registered time representation/targets/retention, with frozen base and jaw."""
import numpy as np
import v97_pose_math as shared
import v913_motion as motion

FIELDS=('x','base_position','base_rotation','target_position','target_rotation','common_fit_mask','is_old')


def components(logits, representation):
    import jax.numpy as j
    dp=shared.radial_jax(logits[...,:3],shared.POSITION_BOUND_M)
    dr=shared.radial_jax(logits[...,3:6],shared.ROTATION_BOUND_RAD)
    if representation=='LOCAL_CUBIC8':
        P=j.asarray(motion.basis(True)[2],dp.dtype)
        dp=j.einsum('kl,...lc->...kc',P,dp);dr=j.einsum('kl,...lc->...kc',P,dr)
    elif representation!='POINTWISE':raise ValueError(representation)
    return dp,dr


def terms(position,rotation,tp,tr):
    import jax.numpy as j
    return j.stack([shared.huber_from_square(j.sum((position-tp)**2,axis=-1)/shared.POSITION_SCALE_M**2),
                    shared.huber_from_square(shared.rotation_square(rotation,tr)/shared.ROTATION_SCALE_RAD**2)],axis=-1)


def latent_loss(logits,bp,br,tp,tr,mask,is_old,*,representation,retention):
    import jax.numpy as j
    dp,dr=components(logits,representation);p=bp+j.einsum('...ij,...j->...i',br,dp);R=br@shared.exp_so3(dr)
    tp=j.where(mask[...,None],tp,bp);tr=j.where(mask[...,None,None],tr,br)
    t=terms(p,R,tp,tr);per=j.sum(j.where(mask[...,None],t,0),axis=-2)/j.maximum(j.sum(mask,axis=-1,keepdims=True),1)
    eligible=j.any(mask,axis=-1);main=j.sum(j.where(eligible[...,None],per,0))/j.maximum(j.sum(eligible),1)
    regularizer=terms(p,R,bp,br).mean(axis=-2).sum(axis=-1)
    keep=j.sum(j.where(is_old,regularizer,0))/j.maximum(j.sum(is_old),1)
    return main+retention*keep


def loss(params,x,bp,br,tp,tr,mask,is_old,*,representation,retention):
    return latent_loss(shared.head_logits(params,x),bp,br,tp,tr,mask,is_old,representation=representation,retention=retention)


def initialize(key,base6=False):
    import jax.numpy as j
    p=shared.initialize_head(key)
    if base6:p['w1']=j.concatenate([p['w1'],j.zeros((6,256),p['w1'].dtype)],axis=0)
    return p


def decode(base,logits,representation):
    from v96_f9_full_action_cpu import vector_decode
    from scripts.pi0292.eval_contract import matrix10
    from scipy.spatial.transform import Rotation
    z=np.asarray(logits,float).copy();z[:,6]=0
    if not np.any(z):return base.copy()
    dp=np.stack([vector_decode(q[:3],shared.POSITION_BOUND_M)for q in z])
    dr=np.stack([vector_decode(q[3:6],shared.ROTATION_BOUND_RAD)for q in z])
    if representation=='LOCAL_CUBIC8':P=motion.basis(True)[2];dp=P@dp;dr=P@dr
    elif representation!='POINTWISE':raise ValueError(representation)
    output=base.copy();T=matrix10(base)
    for k in range(40):
        if not np.any(dp[k])and not np.any(dr[k]):continue
        output[k,:3]+=T[k,:3,:3]@dp[k]
        output[k,3:9]=(T[k,:3,:3]@Rotation.from_rotvec(dr[k]).as_matrix())[:2,:3].reshape(6)
    assert np.array_equal(base[:,9],output[:,9])
    return output


def jaw_parameter_activity(p):
    return int(np.count_nonzero(np.asarray(p['w3']).reshape(256,40,7)[...,6])+np.count_nonzero(np.asarray(p['b3']).reshape(40,7)[...,6]))
