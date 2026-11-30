"""Fresh-base native graphs and full-prefix FM/alignment gradient paths.

This module is a candidate implementation. Importing it loads no model and
applies no updates. Actual all-domain H200 qualification is separately required.
"""
import dataclasses,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from v9_math import HORIZON,flow_inputs,fm_per_sample

IO_BLOCKS=frozenset(('action_in_proj','action_out_proj','time_mlp_in','time_mlp_out'))

def model_config():
    from openpi.models.pi0_config import Pi0Config
    return SimpleNamespace(model=Pi0Config(pi05=True,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m',action_dim=32,action_horizon=50),
        vla_layers_align=12,vla_adapt_layers_align=True,vggt_layers_align=-1,vggt_adapt_layers_align=False,
        vggt_dim=1024,iSF_zscore=False,use_vlm_norm=True,align_loss_coeff=.5)

def leaf_hash(value):
    a=np.ascontiguousarray(value)
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())

def initialize_official_only(params_root,*,seed,verified_asset):
    """Load only released base parameters; no training-state loader is used.

    All compatible official leaves are retained. Only missing/incompatible new
    LoRA or alignment leaves can be deterministically initialized. Unexpected
    backbone/Expert/IO mismatch raises before any optimizer can be constructed.
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx,traverse_util
    from openpi.models import model as model_lib
    from openpi.models.pi0_align import Pi0Align
    import openpi.shared.nnx_utils as nx
    base=verified_asset['assets']['base']
    if base['repo']!='haofuly/SLA_base'or base['revision']!='5bbdf3012ab643554aa2eb83ddeae9ace3dce476'or Path(base['path'])/'params'!=params_root:
        raise ValueError('Exact current-SHA official base required; R4/failed endpoints are forbidden')
    cfg=model_config();policy=Pi0Align(cfg,rngs=nnx.Rngs(seed))
    fresh=nnx.state(policy);reference=traverse_util.flatten_dict(fresh.to_pure_dict())
    loaded=model_lib.restore_params(params_root,restore_type=np.ndarray)
    official=traverse_util.flatten_dict(loaded)
    choices={};provenance=[];new_index=0
    for key,template in reference.items():
        name='/'.join(map(str,key));prior=official.get(key)
        compatible=prior is not None and np.shape(prior)==np.shape(template)
        if compatible:
            value=jnp.asarray(prior,dtype=template.dtype);source='OFFICIAL_COMPATIBLE_LEAF'
        else:
            if not(name.startswith('align_projector/')or'lora'in name.lower()):
                raise ValueError('Unregistered official backbone/Expert/IO incompatibility: '+name)
            value=template;source='FRESH_MISSING_OR_INCOMPATIBLE_ALIGNMENT_OR_LORA'
            if'lora'in name.lower():
                lower=name.lower()
                if lower.endswith(('lora_b','lora_b/value','lora_b/weight'))or lower.rsplit('/',1)[-1]in('b','lora_b'):
                    value=jnp.zeros_like(template)
                elif lower.endswith(('lora_a','lora_a/value','lora_a/weight'))or lower.rsplit('/',1)[-1]in('a','lora_a'):
                    value=jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(seed),new_index),template.shape,template.dtype)*.01
                else:raise ValueError('New LoRA A/B naming needs explicit mapping: '+name)
            new_index+=1
        if not np.isfinite(np.asarray(value)).all():raise ValueError('Nonfinite initial leaf')
        choices[key]=value;provenance.append(dict(path=name,initialization=source,official=None if prior is None else leaf_hash(prior),loaded=leaf_hash(value)))
    unconsumed=[dict(path='/'.join(map(str,k)),identity=leaf_hash(v))for k,v in official.items()if k not in reference]
    if any(not r['path'].startswith('align_projector/')for r in unconsumed):
        raise ValueError('An official non-alignment tensor was silently omitted')
    fresh.replace_by_pure_dict(traverse_util.unflatten_dict(choices));nnx.update(policy,fresh)
    private=nnx.All(nnx.Param,lambda path,_:path[0]in IO_BLOCKS)
    trainable=nnx.All(nnx.Param,nnx.Not(cfg.model.get_freeze_filter()),nnx.Not(nx.PathRegex('.*img.*')))
    common=nnx.All(trainable,nnx.Not(private))
    graphs={}
    for domain,h in HORIZON.items():
        policy.action_horizon=h;graphs[domain]=nnx.graphdef(policy)
    policy.action_horizon=50
    _,shared,io,frozen=nnx.split(policy,common,private,...)
    flat_shared=shared.to_pure_dict()
    # One common state is used by every native graph; only protocol IO is copied.
    domains={d:jax.tree.map(lambda x:x,io)for d in HORIZON}
    return graphs,dict(common=shared,io=domains),frozen,dict(seed=seed,source='OFFICIAL_BASE_ONLY',
        base_manifest_sha256=base['manifest_sha256'],per_leaf=provenance,unconsumed_official_alignment=unconsumed,
        checkpoint_Adam_or_EMA_loaded=False,common_state_instances=1,private_IO_protocols=list(HORIZON),
        frozen_nonLoRA_VLM_and_SigLIP=True,full_H200_qualified=False)

def preprocess_matched(observation,augmentation_keys):
    """Per-logical-slot SF augmentation, shared by M0/C0 and teacher input.

    sf_align=True disables geometry crop/rotation. Color jitter is identical in
    both arms. Preserve the original letterbox masks omitted by upstream's
    returned Observation constructor; no change to any pixel's interpretation.
    """
    import jax
    from openpi.models import model as model_lib
    def one(key,obs):
        batched=jax.tree.map(lambda x:x[None],obs)
        processed=model_lib.preprocess_observation(key,batched,train=True,sf_align=True)
        return jax.tree.map(lambda x:x[0],processed)
    transformed=jax.vmap(one)(augmentation_keys,observation)
    return dataclasses.replace(transformed,image_padding_mask=observation.image_padding_mask)

def native_loss(graph,*,align_coefficient):
    """Differentiate actual full prefix, including VLM LoRA; never prefix-cache.

    Observation is already preprocessed once by the matched slot-key path.
    Invalid labels are canonicalized before noisy input construction. Action
    token attention is left identical to full-horizon deployment; only invalid
    time losses are masked. Active and padding FM channels remain32 total.
    """
    if align_coefficient not in(0.,.5):raise ValueError('First matched alignment factor only')
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import gemma,pi0
    def loss(active,frozen,obs,actions,support,noise,tau,align_targets,align_mask):
        with jax.default_matmul_precision('highest'):
            policy=nnx.merge(graph,active['common'],active['private'],frozen)
            x,u=flow_inputs(actions,support,noise,tau,xp=jnp)
            image_tokens=sum((im.shape[1]//14)*(im.shape[2]//14)for im in obs.images.values())
            prefix,pm,pa=policy.embed_prefix(obs);suffix,sm,sa,condition=policy.embed_suffix(obs,x,tau)
            valid=jnp.concatenate((pm,sm),axis=1);causal=jnp.concatenate((pa,sa),axis=0)
            capture=gemma.HiddenCaptureSpec(expert_index=0,layer_index=None,token_count=image_tokens)
            (_,out),_,vision=policy.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(valid,causal),positions=jnp.cumsum(valid,axis=1)-1,
                adarms_cond=[None,condition],hidden_capture=capture)
            velocity=policy.action_out_proj(out[:,-policy.action_horizon:])
            fm=fm_per_sample(velocity,u,support,xp=jnp).mean()
            spatial=policy.align_projector(vision,align_targets,align_mask)if align_coefficient else jnp.asarray(0.,jnp.float32)
            return fm+align_coefficient*spatial,dict(FM=fm,ALIGN=spatial)
    return jax.jit(jax.value_and_grad(loss,has_aux=True))
