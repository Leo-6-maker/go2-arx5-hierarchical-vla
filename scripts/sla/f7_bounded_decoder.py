"""V9.3 upper jaw parameterization; original EEF fields and safety gate remain separate."""
import numpy as np

CLOSED=.002
OPEN=.044-.002
STROKE=.040
DELTA=.04*.05


def validate(base,previous,logits):
    a=np.asarray(base);p=np.asarray(previous);h=np.asarray(logits)
    if a.shape[-2:]!=(40,10)or p.shape!=a.shape[:-2]or h.shape!=a.shape[:-1]:
        raise ValueError('F7_FULL_H40_PREVIOUS_COMMAND_AND_LOGIT_SHAPES_REQUIRED')
    if not np.isfinite(a).all()or not np.isfinite(p).all()or not np.isfinite(h).all():
        raise ValueError('F7_FINITE_INPUTS_REQUIRED')
    if np.any(p<CLOSED)or np.any(p>OPEN):raise ValueError('F7_PREVIOUS_CONSUMED_COMMAND_OUT_OF_RANGE')


def numpy_decode(base,previous,logits):
    validate(base,previous,logits)
    a=np.asarray(base);previous=np.asarray(previous,dtype=np.float64).copy();h=np.asarray(logits)
    out=a.copy();widths=CLOSED+STROKE*a[...,9];values=[];saturation=[];projection=[]
    for k in range(40):
        lo=np.maximum(CLOSED,previous-DELTA);hi=np.minimum(OPEN,previous+DELTA);span=hi-lo
        if np.any(span<0):raise ValueError('F7_EMPTY_CAUSAL_INTERVAL')
        projected=np.minimum(hi,np.maximum(lo,widths[...,k]))
        t=(projected-lo)/np.where(span>0,span,1.)+np.tanh(h[...,k])
        q=lo+span*np.clip(t,0.,1.)
        q=np.where(span==0,lo,q)
        # Preserve the mathematical zero-logit identity without an algebraic
        # roundtrip changing a feasible original command's float64 bits.
        identity=(h[...,k]==0)&(widths[...,k]>=lo)&(widths[...,k]<=hi)
        q=np.where(identity,widths[...,k],q)
        out[...,k,9]=np.where(identity,a[...,k,9],(q-CLOSED)/STROKE)
        values.append(q);saturation.append((t<=0)|(t>=1));projection.append(abs(projected-widths[...,k]))
        previous=q
    assert np.array_equal(out[...,:9],a[...,:9])
    return dict(physical_H40=out,width_m=np.stack(values,axis=-1),saturated=np.stack(saturation,axis=-1),
        base_projection_m=np.stack(projection,axis=-1))


def jax_widths(base_width_m,previous,logits):
    import jax
    import jax.numpy as jnp
    # Head-only training enables x64 at startup for consistent grad/JIT tracing.
    # Head initialization/features remain explicitly float32. Ordinary frozen
    # SLA inference keeps its old configuration and uses numpy_decode on host.
    with jax.experimental.enable_x64():
        w=jnp.asarray(base_width_m,dtype=jnp.float64);prev=jnp.asarray(previous,dtype=jnp.float64)
        h=jnp.asarray(logits,dtype=jnp.float64)
        def step(prior,inputs):
            b,z=inputs;lo=jnp.maximum(CLOSED,prior-DELTA);hi=jnp.minimum(OPEN,prior+DELTA);span=hi-lo
            projected=jnp.minimum(hi,jnp.maximum(lo,b))
            t=(projected-lo)/jnp.where(span>0,span,1.)+jnp.tanh(z)
            q=lo+span*jnp.clip(t,0.,1.);q=jnp.where(span==0,lo,q)
            exact=(z==0)&(b>=lo)&(b<=hi)
            q=q+jax.lax.stop_gradient(jnp.where(exact,b-q,0.))
            return q,q
        _,q=jax.lax.scan(step,prev,(jnp.moveaxis(w,-1,0),jnp.moveaxis(h,-1,0)))
        return jnp.moveaxis(q,0,-1)


def inverse_supported(base,previous,teacher_width_m,valid):
    a=np.asarray(base);p=np.asarray(previous,dtype=np.float64);y=np.asarray(teacher_width_m,dtype=np.float64);mask=np.asarray(valid,bool)
    if y.shape!=a.shape[:-1]or mask.shape!=y.shape:raise ValueError('F7_LABEL_MASK_SHAPE')
    validate(a,p,np.zeros_like(y))
    if np.any(mask[...,1:]&~mask[...,:-1]):raise ValueError('F7_TEACHER_SUPPORT_MUST_BE_PREFIX')
    logits=np.zeros_like(y);prior=p.copy();source=CLOSED+STROKE*a[...,9]
    for k in range(40):
        use=mask[...,k];lo=np.maximum(CLOSED,prior-DELTA);hi=np.minimum(OPEN,prior+DELTA);span=hi-lo
        label=y[...,k]
        if np.any(use&(~np.isfinite(label)|(label<lo)|(label>hi))):
            raise ValueError('F7_SUPPORTED_TEACHER_POINT_OUTSIDE_EXACT_CAUSAL_INTERVAL_K%d'%k)
        safe=np.where(use,label,lo);projected=np.minimum(hi,np.maximum(lo,source[...,k]))
        innovation=(safe-projected)/np.where(span>0,span,1.)
        if np.any(use&(abs(innovation)>=1)):
            raise ValueError('F7_TEACHER_REQUIRES_INFINITE_TANH_LOGIT_K%d'%k)
        logits[...,k]=np.where(use,np.arctanh(np.where(use,innovation,0.)),0.)
        prior=np.where(use,safe,prior)
    replay=numpy_decode(a,p,logits)['width_m']
    error=float(np.max(abs(replay[mask]-y[mask])))if mask.any()else 0.
    if error>1e-12:raise ValueError('F7_TEACHER_INVERSE_REPLAY_NOT_EXACT')
    return dict(logits=logits,maximum_supported_error_m=error,valid_points=int(mask.sum()))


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
