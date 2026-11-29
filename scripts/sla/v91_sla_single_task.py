"""SLA-base-only target20 standard-FM candidate; no import-time model loading.

Uses the pinned SLA upstream Pi0 inference/FM backbone. Its alignment-only
projector is not part of this course; every other official compatible leaf is
retained. No public replay, teacher alignment, auxiliary loss or failed parent.
Real H200 backward/update/restore is still an independent qualification gate.
"""
import dataclasses,hashlib,math
from pathlib import Path
import numpy as np
from v9_math import flow_inputs,fm_per_sample,flow_randomness

BASE_REPO='haofuly/SLA_base'
BASE_REV='5bbdf3012ab643554aa2eb83ddeae9ace3dce476'
UPSTREAM='db09d6141f58b113261aaba840a835df5883c2cc'
SEED=529910
BATCH=64
MICRO=8
STEPS=1000
IO_BLOCKS=frozenset(('action_in_proj','action_out_proj','time_mlp_in','time_mlp_out'))

def config():
    from v9_model_paths import model_config
    # Preserve the official SLA architecture flags, including its internal
    # pi05 tokenization flag. This does NOT load official pi0.5 base weights.
    return dataclasses.replace(model_config().model,action_horizon=40)

def filters(cfg):
    from flax import nnx
    import openpi.shared.nnx_utils as nx
    train=nnx.All(nnx.Param,nnx.Not(cfg.get_freeze_filter()),nnx.Not(nx.PathRegex('.*img.*')),
                  nnx.Not(lambda p,_:p[0]=='align_projector'))
    lora=nnx.All(train,lambda p,_:'lora'in'/'.join(map(str,p)).lower())
    io=nnx.All(train,lambda p,_:p[0]in IO_BLOCKS)
    expert=nnx.All(train,nnx.Not(lora),nnx.Not(io))
    return expert,io,lora

def rates(step):
    if type(step)is not int or not 0<=step<STEPS:raise ValueError('Registered SLA-only0..999 step required')
    t=step+1;factor=t/100 if t<=100 else .1+.45*(1+math.cos(math.pi*(t-100)/900))
    return dict(expert=1e-5*factor,io=1e-5*factor,vlm_lora=2e-6*factor)

def sample_rows(step,count):
    if not 0<=step<STEPS or count<64:raise ValueError('Registered target-only row cursor required')
    positions=np.arange(step*BATCH,(step+1)*BATCH);answer=np.empty(BATCH,np.int64)
    for epoch in np.unique(positions//count):
        select=positions//count==epoch
        permutation=np.random.default_rng(np.random.SeedSequence([SEED,int(epoch)])).permutation(count)
        answer[select]=permutation[positions[select]%count]
    return answer

def aggregate(components):
    import jax
    total=None;visits=0
    for count,tree in components:
        if not 0<count<=BATCH:raise ValueError('Real logical sample count required')
        part=jax.tree.map(lambda x:x*(count/BATCH),tree);visits+=count
        total=part if total is None else jax.tree.map(lambda x,y:x+y,total,part)
    if visits!=BATCH:raise ValueError('Exactly64 samples before one global clip/AdamW required')
    return total

def init_official(params_root,identity):
    import jax
    import jax.numpy as jnp
    from flax import nnx,traverse_util
    from openpi.models import pi0,model as model_lib
    if(identity['repo'],identity['revision'])!=(BASE_REPO,BASE_REV):raise ValueError('Official SLA-base only; no R4/failed endpoint')
    if Path(identity['verified_destination_root'])/'params'!=params_root:raise ValueError('Verified training-site asset binding required')
    cfg=config();policy=pi0.Pi0(cfg,rngs=nnx.Rngs(SEED));state=nnx.state(policy)
    reference=traverse_util.flatten_dict(state.to_pure_dict())
    official=traverse_util.flatten_dict(model_lib.restore_params(params_root,restore_type=np.ndarray))
    loaded={};provenance=[]
    for i,(path,template)in enumerate(reference.items()):
        name='/'.join(map(str,path));prior=official.get(path)
        if prior is not None and np.shape(prior)==np.shape(template):
            value=jnp.asarray(prior,dtype=template.dtype);origin='OFFICIAL_COMPATIBLE'
        elif'lora'in name.lower():
            suffix=name.lower().rsplit('/',1)[-1]
            if suffix in('lora_b','b')or suffix.endswith('_lora_b'):value=jnp.zeros_like(template)
            elif suffix in('lora_a','a')or suffix.endswith('_lora_a'):value=.01*jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(SEED),i),template.shape,template.dtype)
            else:raise ValueError('Unknown LoRA leaf '+name)
            origin='NEW_LORA_ONLY'
        else:raise ValueError('Missing/incompatible official backbone/Expert/IO '+name)
        array=np.asarray(value);assert np.isfinite(array).all()
        loaded[path]=value;provenance.append(dict(path=name,origin=origin,shape=list(array.shape),dtype=str(array.dtype),sha256=hashlib.sha256(array.tobytes()).hexdigest()))
    omitted=['/'.join(map(str,k))for k in official if k not in reference]
    assert all(p.startswith('align_projector/')for p in omitted),'Only inference-unused alignment projector may be omitted'
    state.replace_by_pure_dict(traverse_util.unflatten_dict(loaded));nnx.update(policy,state)
    graph,expert,io,lora,frozen=nnx.split(policy,*filters(cfg),...)
    return graph,dict(expert=expert,io=io,vlm_lora=lora),frozen,dict(source_repo=BASE_REPO,source_revision=BASE_REV,
        upstream=UPSTREAM,per_leaf=provenance,inference_unused_alignment_omitted=omitted,
        parent_Adam_or_EMA_loaded=False,domain_count=1,teacher_calls=0,qualification='NOT_YET_REAL_H200_QUALIFIED')

def loss_and_grad(graph):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import pi0
    def loss(active,frozen,obs,actions,support,noise,tau):
        with jax.default_matmul_precision('highest'):
            policy=nnx.merge(graph,active['expert'],active['io'],active['vlm_lora'],frozen)
            x,u=flow_inputs(actions,support,noise,tau,xp=jnp)
            prefix,pm,pa=policy.embed_prefix(obs);suffix,sm,sa,condition=policy.embed_suffix(obs,x,tau)
            valid=jnp.concatenate((pm,sm),axis=1);causal=jnp.concatenate((pa,sa),axis=0)
            (_,out),_=policy.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(valid,causal),
                positions=jnp.cumsum(valid,axis=1)-1,adarms_cond=[None,condition])
            velocity=policy.action_out_proj(out[:,-40:]);fm=fm_per_sample(velocity,u,support,xp=jnp).mean()
            return fm,dict(FM=fm)
    return jax.jit(jax.value_and_grad(loss,has_aux=True))
