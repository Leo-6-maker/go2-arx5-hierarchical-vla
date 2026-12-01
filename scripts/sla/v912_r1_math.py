"""R1 motion-only learning on complete frozen F7-B; no calls on import."""
import numpy as np
import v97_pose_math as shared


def motion_logits(logits):
    import jax.numpy as j
    return j.concatenate([logits[...,:6],j.zeros_like(logits[...,6:])],axis=-1)


def loss(parameters,x,base_position,base_rotation,target_position,target_rotation,mask):
    return motion_loss(shared.head_logits(parameters,x),base_position,base_rotation,target_position,target_rotation,mask)


def motion_loss(raw_logits,base_position,base_rotation,target_position,target_rotation,mask):
    import jax.numpy as j
    logits=motion_logits(raw_logits)
    target_position=j.where(mask[...,None],target_position,base_position)
    target_rotation=j.where(mask[...,None,None],target_rotation,base_rotation)
    dp=shared.radial_jax(logits[...,:3],shared.POSITION_BOUND_M)
    dr=shared.radial_jax(logits[...,3:6],shared.ROTATION_BOUND_RAD)
    position=base_position+j.einsum('...ij,...j->...i',base_rotation,dp)
    rotation=base_rotation@shared.exp_so3(dr)
    terms=j.stack([shared.huber_from_square(j.sum((position-target_position)**2,axis=-1)/shared.POSITION_SCALE_M**2),
        shared.huber_from_square(shared.rotation_square(rotation,target_rotation)/shared.ROTATION_SCALE_RAD**2)],axis=-1)
    per_row=j.sum(j.where(mask[...,None],terms,0),axis=-2)/j.maximum(j.sum(mask,axis=-1,keepdims=True),1)
    eligible=j.any(mask,axis=-1)
    return j.sum(j.where(eligible[...,None],per_row,0))/j.maximum(j.sum(eligible),1)


def decode(base,logits):
    from v96_f9_full_action_cpu import decode as original
    z=np.asarray(logits,float).copy();z[:,6]=0.
    if not np.any(z):return np.asarray(base).copy()
    value=original(base,z)
    assert np.array_equal(value[:,9],base[:,9])
    return value


def jaw_parameter_activity(tree):
    return int(np.count_nonzero(np.asarray(tree['w3']).reshape(256,40,7)[...,6])+
        np.count_nonzero(np.asarray(tree['b3']).reshape(40,7)[...,6]))


FIELDS=('x','base_position','base_rotation','target_position','target_rotation','common_fit_mask')
