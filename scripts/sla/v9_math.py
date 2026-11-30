"""V9 loss, schedule and accumulation contracts; no implicit optimizer apply."""
import math
import numpy as np

BATCH=dict(target=64,robodojo=32,ville=16,libero=16)
HORIZON=dict(target=40,robodojo=50,ville=40,libero=10)
WEIGHTS={k:v/128 for k,v in BATCH.items()}
PEAK=dict(expert=1e-5,io=1e-5,vlm_lora=2e-6,alignment=5e-5)

def rates(step):
    if type(step)is not int or not 0<=step<4000:raise ValueError('Original4K update index required')
    t=step+1
    factor=t/200 if t<=200 else .1+.45*(1+math.cos(math.pi*(t-200)/3800))
    return{k:v*factor for k,v in PEAK.items()}

def canonical_actions(actions,support,*,xp):
    if actions.ndim!=3 or actions.shape[-1]!=32 or support.shape!=actions.shape[:-1]:raise ValueError('Native BxHx32/support required')
    return xp.where(support[...,None],actions,0.)

def flow_inputs(actions,support,noise,tau,*,xp):
    a=canonical_actions(actions,support,xp=xp)
    if noise.shape!=a.shape or tau.shape!=(a.shape[0],):raise ValueError('Per-logical-sample noise/time required')
    t=tau[:,None,None]
    return t*noise+(1-t)*a,noise-a

def fm_per_sample(prediction,target,support,*,xp):
    if prediction.shape!=target.shape or prediction.shape[:-1]!=support.shape or prediction.shape[-1]!=32:raise ValueError('Full32-channel native field loss')
    squared=xp.where(support[...,None],(prediction-target)**2,0.)
    return xp.sum(squared,axis=(-2,-1))/(32*xp.maximum(xp.sum(support,axis=-1),1))

def micro_coefficient(domain,count):
    if domain not in BATCH or type(count)is not int or not 0<count<=BATCH[domain]:raise ValueError('Real microbatch sample count required')
    return WEIGHTS[domain]*count/BATCH[domain]

def combine_micro_gradients(components):
    """Each component is (domain, actual_samples, tree) before global clip.

    Per-micro loss is a mean of samples. Weight by actual sample count and
    domain quota once. All128 logical samples must be accounted exactly once.
    """
    import jax
    visits={k:0 for k in BATCH};total=None
    for domain,count,gradient in components:
        coefficient=micro_coefficient(domain,count);visits[domain]+=count
        term=jax.tree.map(lambda x:coefficient*x,gradient)
        total=term if total is None else jax.tree.map(lambda x,y:x+y,total,term)
    if visits!=BATCH:raise ValueError('Missing/repeated domain samples')
    return total

def clip_global(tree,maximum=1.):
    import jax
    import jax.numpy as jnp
    norm=jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(jnp.float32)))for x in jax.tree.leaves(tree)))
    multiplier=jnp.minimum(1.,maximum/(norm+1e-12))
    return jax.tree.map(lambda x:x*multiplier,tree),norm,multiplier

def slot_key(seed,step,domain,stream,slot):
    import jax
    names=('augmentation','state_dropout','FM_noise','FM_tau','teacher')
    if domain not in BATCH or stream not in names or not 0<=slot<BATCH[domain] or not 0<=step<4000:raise ValueError('Declared independent RNG stream/slot')
    key=jax.random.PRNGKey(seed)
    for tag in(step,tuple(BATCH).index(domain),names.index(stream),slot):key=jax.random.fold_in(key,tag)
    return key

def flow_randomness(seed,step,domain,slots):
    import jax
    import jax.numpy as jnp
    h=HORIZON[domain]
    ids=jnp.asarray(tuple(slots),jnp.uint32)
    def keys(stream):
        # Fold the logical slot after the static seed/step/domain/stream prefix.
        prefix=jax.random.PRNGKey(seed)
        for tag in(step,tuple(BATCH).index(domain),('augmentation','state_dropout','FM_noise','FM_tau','teacher').index(stream)):
            prefix=jax.random.fold_in(prefix,tag)
        return jax.vmap(lambda i:jax.random.fold_in(prefix,i))(ids)
    noise=jax.vmap(lambda k:jax.random.normal(k,(h,32)))(keys('FM_noise'))
    tau=jax.vmap(lambda k:jax.random.beta(k,1.5,1.)*.999+.001)(keys('FM_tau'))
    return noise,tau
