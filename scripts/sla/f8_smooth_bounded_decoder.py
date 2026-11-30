"""V95 F8-S: one decoder factor, same head/data/full-H40 physical Huber and safety."""
import numpy as np

CLOSED=.002
OPEN=.044-.002
STROKE=.040
DELTA=.04*.05
# Largest power of two <= the minimum interior fraction of10550 TRAIN-supported labels.
EPSILON=2.**-9


def validate(base,previous,logits):
    a=np.asarray(base);p=np.asarray(previous);h=np.asarray(logits)
    if a.shape[-2:]!=(40,10)or p.shape!=a.shape[:-2]or h.shape!=a.shape[:-1]:
        raise ValueError('F7_FULL_H40_PREVIOUS_COMMAND_AND_LOGIT_SHAPES_REQUIRED')
    if not np.isfinite(a).all()or not np.isfinite(p).all()or not np.isfinite(h).all():
        raise ValueError('F7_FINITE_INPUTS_REQUIRED')
    if np.any(p<CLOSED)or np.any(p>OPEN):raise ValueError('F7_PREVIOUS_CONSUMED_COMMAND_OUT_OF_RANGE')


def sigmoid(x):
    x=np.asarray(x,np.float64);out=np.empty_like(x);positive=x>=0
    out[positive]=1/(1+np.exp(-x[positive]));exp=np.exp(x[~positive]);out[~positive]=exp/(1+exp)
    return out


def numpy_decode(base,previous,logits):
    validate(base,previous,logits)
    a=np.asarray(base);previous=np.asarray(previous,np.float64).copy();h=np.asarray(logits,np.float64)
    out=a.copy();widths=CLOSED+STROKE*a[...,9];values=[];saturation=[];projection=[]
    for k in range(40):
        lo=np.maximum(CLOSED,previous-DELTA);hi=np.minimum(OPEN,previous+DELTA);span=hi-lo
        if np.any(span<=0):raise ValueError('F8_NONEMPTY_CAUSAL_INTERVAL_REQUIRED')
        fraction=np.clip((widths[...,k]-lo)/span,EPSILON,1-EPSILON)
        z=np.log(fraction)-np.log1p(-fraction)+h[...,k]
        s=sigmoid(z);q=lo+span*s
        out[...,k,9]=(q-CLOSED)/STROKE
        values.append(q);saturation.append((s==0)|(s==1));projection.append(abs(lo+span*fraction-widths[...,k]))
        previous=q
    assert np.array_equal(out[...,:9],a[...,:9])
    return dict(physical_H40=out,width_m=np.stack(values,axis=-1),saturated=np.stack(saturation,axis=-1),
        base_projection_m=np.stack(projection,axis=-1),zero_head_is_raw_identity=False,
        saturation_definition='NUMERICAL_SIGMOID_ENDPOINT_NOT_ORIGINAL_STRICT_CLAMP')


def jax_widths(base_width_m,previous,logits):
    import jax
    import jax.numpy as jnp
    with jax.experimental.enable_x64():
        w=jnp.asarray(base_width_m,dtype=jnp.float64);prev=jnp.asarray(previous,dtype=jnp.float64)
        h=jnp.asarray(logits,dtype=jnp.float64)
        def step(prior,inputs):
            b,z=inputs;lo=jnp.maximum(CLOSED,prior-DELTA);hi=jnp.minimum(OPEN,prior+DELTA);span=hi-lo
            fraction=jnp.clip((b-lo)/span,EPSILON,1-EPSILON)
            s=jax.nn.sigmoid(jnp.log(fraction)-jnp.log1p(-fraction)+z)
            q=lo+span*s
            return q,q
        _,q=jax.lax.scan(step,prev,(jnp.moveaxis(w,-1,0),jnp.moveaxis(h,-1,0)))
        return jnp.moveaxis(q,0,-1)


def inverse_supported(base,previous,teacher_width_m,valid):
    a=np.asarray(base);p=np.asarray(previous,np.float64);y=np.asarray(teacher_width_m,np.float64);mask=np.asarray(valid,bool)
    if y.shape!=a.shape[:-1]or mask.shape!=y.shape:raise ValueError('F7_LABEL_MASK_SHAPE')
    validate(a,p,np.zeros_like(y))
    if np.any(mask[...,1:]&~mask[...,:-1]):raise ValueError('F7_TEACHER_SUPPORT_MUST_BE_PREFIX')
    h=np.zeros_like(y);prior=p.copy();source=CLOSED+STROKE*a[...,9]
    for k in range(40):
        use=mask[...,k];lo=np.maximum(CLOSED,prior-DELTA);hi=np.minimum(OPEN,prior+DELTA);span=hi-lo
        target=y[...,k];safe=np.where(use,target,lo+span*.5);fraction=(safe-lo)/span
        if np.any(use&(~np.isfinite(target)|(fraction<=0)|(fraction>=1))):
            raise ValueError('F8_INFINITE_OR_UNREPRESENTABLE_SUPPORTED_TEACHER_KNOT_K%d'%k)
        base_fraction=np.clip((source[...,k]-lo)/span,EPSILON,1-EPSILON)
        value=np.log(fraction)-np.log1p(-fraction)-np.log(base_fraction)+np.log1p(-base_fraction)
        h[...,k]=np.where(use,value,0.);prior=np.where(use,target,prior)
    replay=numpy_decode(a,p,h)['width_m'];error=float(abs(replay[mask]-y[mask]).max())if mask.any()else 0.
    if error>1e-12:raise ValueError('F8_SUPPORTED_TEACHER_INVERSE_NOT_EXACT')
    return dict(logits=h,maximum_supported_error_m=error,valid_points=int(mask.sum()))


def head_logits(parameters,x):
    import jax
    hidden=jax.nn.gelu(x@parameters['w1']+parameters['b1'])
    hidden=jax.nn.gelu(hidden@parameters['w2']+parameters['b2'])
    return hidden@parameters['w3']+parameters['b3']


def initialize_like_f6(key):
    import jax
    import f6_gripper_head
    with jax.experimental.disable_x64():
        parameters=f6_gripper_head.initialize(key)
    assert all(str(x.dtype)=='float32'for x in jax.tree.leaves(parameters))
    return parameters


def loss(parameters,x,base,teacher_width_m,valid,previous):
    import jax
    import jax.numpy as jnp
    h=head_logits(parameters,x)
    with jax.experimental.enable_x64():
        q=jax_widths(CLOSED+STROKE*base[...,9],previous,h)
        target=jnp.where(valid,teacher_width_m,0.)
        error=jnp.where(valid,(q-target)/.005,0.)
        huber=jnp.where(abs(error)<=1.,.5*error**2,abs(error)-.5)
        per_row=jnp.sum(huber,axis=-1)/jnp.maximum(1,jnp.sum(valid,axis=-1));eligible=jnp.any(valid,axis=-1)
        value=jnp.sum(jnp.where(eligible,per_row,0.))/jnp.maximum(1,jnp.sum(eligible))
    return value.astype(jnp.float32)
