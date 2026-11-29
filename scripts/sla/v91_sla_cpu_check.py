"""Real pinned SLA-only shape partitions and pure CPU math; no neural calls.

No checkpoint tensor restore or optimizer update. Does not qualify H200.
"""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write

def run(root):
    import jax
    import jax.numpy as jnp
    from flax import nnx,traverse_util
    from openpi.models import pi0,pi0_align,gemma
    from v91_sla_single_task import config,filters,rates,sample_rows,aggregate,SEED,flow_inputs,fm_per_sample,flow_randomness
    assert jax.default_backend()=='cpu'
    upstream=root.parent/'sla-v9-base-multisource-20261129-01/P1_ASSETS/UPSTREAM/SLA/src'
    for module in(pi0,pi0_align,gemma):assert Path(module.__file__).resolve().is_relative_to(upstream.resolve())
    checks=[]
    assert pi0_align.Pi0Align.sample_actions is pi0.Pi0.sample_actions
    assert pi0_align.Pi0Align.embed_prefix is pi0.Pi0.embed_prefix and pi0_align.Pi0Align.embed_suffix is pi0.Pi0.embed_suffix
    checks.append('Alignment-only projector is not in inference/prefix/suffix methods')
    cfg=config();assert cfg.action_horizon==40 and cfg.action_dim==32
    def structure(key):
        model=pi0.Pi0(cfg,rngs=nnx.Rngs(key));_,e,i,l,f=nnx.split(model,*filters(cfg),...)
        return dict(expert=e,io=i,vlm_lora=l,frozen=f)
    shapes=jax.eval_shape(structure,jax.random.PRNGKey(SEED));rows=[]
    for part,tree in shapes.items():
        for path,value in traverse_util.flatten_dict(tree.to_pure_dict()).items():
            rows.append(dict(part=part,path='/'.join(map(str,path)),shape=list(value.shape),dtype=str(value.dtype),parameters=int(np.prod(value.shape))))
    assert not any(r['path'].startswith('align_projector/')for r in rows)
    assert any(r['part']=='vlm_lora'for r in rows)and any(r['part']=='expert'for r in rows)
    assert not any(r['part']!='frozen'and'img'in r['path']for r in rows)
    checks.append('Single real upstream model graph; fullExpert+oneIO+VLM LoRA; frozenSigLIP/nonLoRA')
    noise,tau=flow_randomness(SEED,0,'target',range(64));support=np.ones((64,40),bool);support[::3,10:]=False
    action=jnp.zeros((64,40,32));xt,u=flow_inputs(action,jnp.asarray(support),noise,tau,xp=jnp)
    assert np.any(np.asarray(noise[:,:,7:])!=0)
    gradient=jax.grad(lambda p:fm_per_sample(p,u,jnp.asarray(support),xp=jnp).mean())(jnp.zeros_like(u))
    assert not np.asarray(gradient)[~support].any()and np.any(np.asarray(gradient)[:,:,7:])
    checks.append('All32 FM noise/loss channels; unsupported-time loss gradient zero')
    combined=aggregate([(8,dict(g=jnp.array(float(i))))for i in range(8)])
    assert abs(float(combined['g'])-3.5)<1e-7
    try:aggregate([(8,dict(g=jnp.ones(1)))]);raise AssertionError('Incomplete logical batch accepted')
    except ValueError:pass
    checks.append('64 real samples accumulated once, incomplete batch rejected')
    assert np.isclose(rates(99)['expert'],1e-5)and np.isclose(rates(999)['expert'],1e-6)
    assert np.isclose(rates(0)['expert'],1e-7)
    assert np.array_equal(sample_rows(22,1419),sample_rows(22,1419))and len(set(sample_rows(0,1419)))==64
    checks.append('100 warmup/1K cosine endpoint and deterministic uniform-window epoch cursor')
    out=root/'A_SLA_CPU';out.mkdir(mode=0o700)
    write(out/'ACTUAL.json',dict(status='SLA_BASE_ONLY_TARGET20_REAL_SHAPE_AND_CPU_MATH_PASS_NOT_GPU_QUALIFIED',
        code_sha256=sha(Path(__file__)),implementation_sha256=sha(Path(__file__).with_name('v91_sla_single_task.py')),
        parent='haofuly/SLA_base@5bbdf3012ab643554aa2eb83ddeae9ace3dce476',upstream='db09d6141f58b113261aaba840a835df5883c2cc',
        actual_source_modules=[dict(path=str(Path(m.__file__)),sha256=sha(Path(m.__file__)))for m in(pi0,pi0_align,gemma)],
        seed=SEED,effective_batch=64,microbatch_candidate=8,formal_steps_cap=1000,pi05_weight_comparison='DEFERRED_BY_USER',
        checks=checks,partitions={part:dict(leaves=sum(r['part']==part for r in rows),parameters=sum(r['parameters']for r in rows if r['part']==part))for part in shapes},
        layers=rows,checkpoint_weights_loaded=False,neural_policy_calls=0,optimizer_updates=0,physics_ticks=0))
    print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
