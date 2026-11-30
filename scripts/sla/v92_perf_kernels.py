"""Prepared full-step V92 kernels; no import-time updates or automatic use.

Preserves B64, per-slot sealed keys, augmentation, masks, full32 FM, active
partitions, one global clip and original AdamW/EMA. Qualification is separate.
No whole VLM-prefix cache, mixed precision change or safety/output alteration.
"""
import dataclasses
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def host_payload(data,step):
    """RAM/host work only, safe for bounded two-batch background prefetch."""
    arrays,slots,_=data;indices=np.asarray(arrays['BANK2000'][step]).copy()
    assert indices.shape==(64,)and len(set(indices.tolist()))==64
    result=dict(state=np.asarray(arrays['state'][indices]),actions=np.asarray(arrays['actions'][indices]),
        support=np.asarray(arrays['support'][indices]),tokens=np.asarray(arrays['tokens'][:,indices]),
        token_masks=np.asarray(arrays['token_masks'][:,indices]),keys=np.asarray(arrays['RNG_KEYS2000'][step]),
        image={},image_mask={},image_padding_mask={})
    for key,slot in slots.items():
        active=slot['active'];result['image'][key]=np.asarray(arrays[key][indices])if active else np.full((64,*slot['shape']),slot['constant'],slot['dtype'])
        result['image_mask'][key]=np.full(64,active,bool)
        result['image_padding_mask'][key]=np.asarray(arrays[key+'_padding'][indices])if active else np.zeros((64,224,224),bool)
    return result,indices

class Prefetch:
    """Finite local reader pipeline, no resource/job dispatch or retry."""
    def __init__(self,data,steps,depth=2):
        assert depth in(2,3,4);self.data=data;self.steps=iter(steps);self.depth=depth
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='V92-host-reader');self.queue=[]
        self._fill()
    def _fill(self):
        while len(self.queue)<self.depth:
            try:step=next(self.steps)
            except StopIteration:break
            self.queue.append((step,self.pool.submit(host_payload,self.data,step)))
    def __iter__(self):return self
    def __next__(self):
        if not self.queue:raise StopIteration
        step,future=self.queue.pop(0);answer=future.result();self._fill();return step,*answer
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)

def make_preprocess():
    import jax,jax.numpy as jnp
    from openpi.models.model import Observation,preprocess_observation
    def prepare(p):
        key=p['keys'];drop=jax.vmap(lambda k:jax.random.bernoulli(k,.25))(key[:,1]);choice=drop.astype(jnp.int32)
        obs=Observation.from_dict(dict(image=p['image'],image_mask=p['image_mask'],image_padding_mask=p['image_padding_mask'],state=p['state'],
            tokenized_prompt=p['tokens'][choice,jnp.arange(64)],tokenized_prompt_mask=p['token_masks'][choice,jnp.arange(64)]))
        def augment(k,o):
            value=preprocess_observation(k,jax.tree.map(lambda x:x[None],o),train=True,sf_align=True)
            return jax.tree.map(lambda x:x[0],value)
        augmented=jax.vmap(augment)(key[:,0],obs);obs=dataclasses.replace(augmented,image_padding_mask=obs.image_padding_mask)
        noise=jax.vmap(lambda k:jax.random.normal(k,(40,32),dtype=jnp.float32))(key[:,2])
        tau=jax.vmap(lambda k:jax.random.beta(k,1.5,1.)*.999+.001)(key[:,3])
        return(obs,p['actions'],p['support'],noise,tau),drop
    return jax.jit(prepare)

def make_gradient(graph,microbatch,loss_function=None):
    import jax,jax.numpy as jnp
    from v91_sla_single_task import loss_and_grad
    assert microbatch in(8,16,32,64);count=64//microbatch
    lossfn=loss_and_grad(graph)if loss_function is None else jax.value_and_grad(loss_function,has_aux=True)
    def calculate(active,frozen,inputs):
        sliced=jax.tree.map(lambda x:x.reshape((count,microbatch,*x.shape[1:])),inputs)
        zeros=jax.tree.map(lambda x:jnp.zeros_like(x,dtype=jnp.float32),active)
        def body(carry,values):
            total,loss=carry
            if isinstance(values[0],dict)and 'images'in values[0]:
                from openpi.models.model import Observation
                values=(Observation(**values[0]),*values[1:])
            (value,_),gradient=lossfn(active,frozen,*values)
            total=jax.tree.map(lambda a,g:a+g.astype(jnp.float32)/count,total,gradient)
            return(total,loss+value/count),None
        if count==1:
            # A full B64 needs one real model call, not scan/carry machinery.
            (gradient,loss),_=body((zeros,jnp.array(0.,jnp.float32)),jax.tree.map(lambda x:x[0],sliced))
        else:
            (gradient,loss),_=jax.lax.scan(body,(zeros,jnp.array(0.,jnp.float32)),sliced)
        return gradient,loss
    return jax.jit(calculate)

def make_update(graph,tx,microbatch,loss_function=None,*,donate=False):
    import jax,jax.numpy as jnp,optax
    from v9_math import clip_global
    grad=make_gradient(graph,microbatch,loss_function)
    def update(active,frozen,optimizer,ema,inputs):
        gradient,loss=grad(active,frozen,inputs);gradient,norm,multiplier=clip_global(gradient,1.)
        group_norm={k:jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32)**2)for x in jax.tree.leaves(v)))for k,v in gradient.items()}
        updates,optimizer=tx.update(gradient,optimizer,active);active=optax.apply_updates(active,updates)
        ema=jax.tree.map(lambda old,new:.999*old+.001*new,ema,active)
        finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))for x in jax.tree.leaves((active,optimizer,ema,gradient))]))
        return active,optimizer,ema,dict(loss=loss,gradient_norm=norm,clip_multiplier=multiplier,group_gradient_norms=group_norm,all_finite=finite)
    # Never donate immutable frozen state. Caller must first clone independent
    # active/Adam/EMA branches and verify no buffer aliases.
    return jax.jit(update,donate_argnums=(0,2,3)if donate else())
