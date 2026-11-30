"""F9-J/M shared action/loss implementation. No training or model invocation on import."""
import numpy as np

POSITION_BOUND_M=.020
ROTATION_BOUND_RAD=float(np.deg2rad(5.))
JAW_BOUND_M=.010
POSITION_SCALE_M=.005
ROTATION_SCALE_RAD=float(np.deg2rad(1.))
JAW_SCALE_M=.005


def radial_jax(z,bound):
    import jax.numpy as j
    s=j.sum(z*z,axis=-1,keepdims=True);small=s<1e-6
    t=j.sqrt(j.where(small,j.ones_like(s),s))
    factor=j.where(small,1-s/3+2*s*s/15,j.tanh(t)/t)
    return bound*z*factor


def exp_so3(w):
    import jax.numpy as j
    x,y,z=j.moveaxis(w,-1,0);zero=j.zeros_like(x)
    K=j.stack([zero,-z,y,z,zero,-x,-y,x,zero],axis=-1).reshape(w.shape[:-1]+(3,3))
    s=j.sum(w*w,axis=-1);small=s<1e-4;t=j.sqrt(j.where(small,j.ones_like(s),s))
    sinc=j.where(small,1-s/6+s*s/120,j.sin(t)/t)
    cosc=j.where(small,.5-s/24+s*s/720,(1-j.cos(t))/(t*t))
    return j.eye(3)+sinc[...,None,None]*K+cosc[...,None,None]*(K@K)


def decode_jax(latents,base_position,base_rotation,base_width,*,motion):
    import jax.numpy as j
    z=latents if motion else j.concatenate([j.zeros_like(latents[...,:6]),latents[...,6:]],axis=-1)
    dp=radial_jax(z[...,:3],POSITION_BOUND_M);dw=radial_jax(z[...,3:6],ROTATION_BOUND_RAD)
    p=base_position+j.einsum('...ij,...j->...i',base_rotation,dp)
    R=base_rotation@exp_so3(dw);width=base_width+JAW_BOUND_M*j.tanh(z[...,6])
    return p,R,width


def rotation_square(R,target):
    import jax.numpy as j
    relative=j.swapaxes(R,-1,-2)@target
    x=j.clip((3-j.trace(relative,axis1=-2,axis2=-1))/2,0,2)
    small=x<1e-4
    safe=j.where(small,j.full_like(x,1e-4),x)
    angle=j.arccos(j.clip(1-safe,-1+1e-12,1-1e-12))
    return j.where(small,2*x+x*x/3+4*x*x*x/45,angle*angle)


def huber_from_square(s):
    import jax.numpy as j
    return j.where(s<=1,.5*s,j.sqrt(j.maximum(s,1))-.5)


def latent_loss(latents,base_position,base_rotation,base_width,target_position,target_rotation,target_width,mask,*,motion):
    """Same three physical losses in both arms; disabled motion has zero derivative."""
    import jax.numpy as j
    target_position=j.where(mask[...,None],target_position,base_position)
    target_rotation=j.where(mask[...,None,None],target_rotation,base_rotation)
    target_width=j.where(mask,target_width,base_width)
    p,R,width=decode_jax(latents,base_position,base_rotation,base_width,motion=motion)
    terms=j.stack([huber_from_square(j.sum((p-target_position)**2,axis=-1)/POSITION_SCALE_M**2),
                   huber_from_square(rotation_square(R,target_rotation)/ROTATION_SCALE_RAD**2),
                   huber_from_square(((width-target_width)/JAW_SCALE_M)**2)],axis=-1)
    per_row=j.sum(j.where(mask[...,None],terms,0),axis=-2)/j.maximum(j.sum(mask,axis=-1,keepdims=True),1)
    eligible=j.any(mask,axis=-1)
    return j.sum(j.where(eligible[...,None],per_row,0))/j.maximum(j.sum(eligible),1)


def initialize_head(key):
    """Future authorized entry only: fresh 736024 parameters, zero final output."""
    import jax
    import jax.numpy as j
    a,b=jax.random.split(key)
    return dict(w1=jax.random.normal(a,(2336,256),dtype=j.float32)/j.asarray(np.sqrt(2336),j.float32),b1=j.zeros(256,j.float32),
                w2=jax.random.normal(b,(256,256),dtype=j.float32)/16,b2=j.zeros(256,j.float32),
                w3=j.zeros((256,280),j.float32),b3=j.zeros(280,j.float32))


def head_logits(parameters,x):
    """Not called by CPU mathematical fixtures; real component calls need allocation."""
    import jax
    h=jax.nn.gelu(x@parameters['w1']+parameters['b1'])
    h=jax.nn.gelu(h@parameters['w2']+parameters['b2'])
    return (h@parameters['w3']+parameters['b3']).reshape(x.shape[:-1]+(40,7))


def mathematical_fixtures():
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    from scipy.spatial.transform import Rotation
    assert jax.default_backend()=='cpu'
    shape=(2,40);p=j.zeros(shape+(3,),j.float64);R=j.broadcast_to(j.eye(3),shape+(3,3));g=j.full(shape,.042)
    mask=j.broadcast_to(j.arange(40)<10,shape)
    target_p=p+j.array([.004,-.003,.002]);target_R=R@j.asarray(Rotation.from_rotvec([.003,-.002,.004]).as_matrix())
    target_g=g-.001;z=j.zeros(shape+(7,),j.float64)
    target_p=j.where(mask[...,None],target_p,j.nan);target_R=j.where(mask[...,None,None],target_R,j.nan);target_g=j.where(mask,target_g,j.nan)
    f=lambda q,m:latent_loss(q,p,R,g,target_p,target_R,target_g,mask,motion=m)
    lm,gm=jax.value_and_grad(lambda q:f(q,True))(z);lj,gj=jax.value_and_grad(lambda q:f(q,False))(z)
    assert j.isfinite(lm)and j.isfinite(lj)and j.isfinite(gm).all()and j.isfinite(gj).all()
    assert j.allclose(lm,lj)and j.count_nonzero(gj[...,:6])==0
    assert bool(j.all(j.max(j.abs(gm),axis=(0,1))>0))and j.allclose(gm[...,6],gj[...,6])
    exact=lambda q:latent_loss(q,p,R,g,p,R,g,mask,motion=True)
    l0,g0=jax.value_and_grad(exact)(z)
    assert l0==0 and j.isfinite(g0).all()and j.count_nonzero(g0)==0
    a=decode_jax(z,p,R,g,motion=True);b=decode_jax(z,p,R,g,motion=False)
    assert all(j.array_equal(x,y)for x,y in zip(a,b))
    result=dict(zero_origin_loss=float(l0),finite_zero_origin_latent_gradient=True,
        seven_active_M_latent_directions=True,J_motion_derivative_exact_zero=True,
        identical_initial_prediction_and_jaw_gradient=True,unsupported_NaN_targets_excluded=True,
        synthetic_M_loss=float(lm),synthetic_J_loss=float(lj),jax_backend=jax.default_backend(),
        real_head_initializations=0,real_head_network_calls=0,optimizer_updates=0,physics_ticks=0,
        not_real_H200_head_training_or_restore_qualification=True)
    return result


if __name__=='__main__':
    import json
    print(json.dumps(mathematical_fixtures()))
