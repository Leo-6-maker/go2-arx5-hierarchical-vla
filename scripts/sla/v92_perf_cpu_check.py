"""CPU checks for staged F_PERF kernels; no actual neural-model update."""
import argparse,dataclasses,json,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write

def run(root):
    import jax,jax.numpy as jnp,optax
    from v92_fast_worker import load_data,batch,optimizer
    from v92_perf_kernels import Prefetch,host_payload,make_preprocess,make_gradient,make_update
    from v9_math import flow_inputs,fm_per_sample,clip_global
    assert jax.default_backend()=='cpu';out=root/'F_PERF_CPU_01';out.mkdir(mode=0o700)
    data=load_data(root);prepare=make_preprocess();payload,indices=host_payload(data,250)
    started=time.monotonic();inputs,drop=prepare(jax.device_put(payload));jax.block_until_ready(inputs)
    pieces=[batch(data,np.arange(i,i+8),250)for i in range(0,64,8)]
    old=jax.tree.map(lambda *v:jnp.concatenate(v,axis=0),*(p[:5]for p in pieces))
    errors=[float(np.max(np.abs(np.asarray(a).astype(float)-np.asarray(b).astype(float))))for a,b in zip(jax.tree.leaves(inputs),jax.tree.leaves(old),strict=True)]
    image_error=max(errors);keys_match=np.array_equal(np.asarray(drop),np.concatenate([p[6]for p in pieces]))
    assert np.array_equal(indices,np.concatenate([p[5]for p in pieces]))and keys_match
    prefetch=Prefetch(data,[250,251,252],depth=2)
    try:
        actual=[(step,int(ix[0]))for step,_,ix in prefetch]
    finally:prefetch.close()
    assert actual==[(step,int(data[0]['BANK2000'][step,0]))for step in(250,251,252)]
    # Small parameter trees exercise full32 masked FM/weighting, one clip and
    # real original AdamW/EMA algebra. These are NOT SLA model invocations.
    active={k:{'value':jnp.linspace(.05,.2,32)}for k in('expert','io','vlm_lora')}
    frozen={'marker':jnp.array([3.14159],jnp.float32)};before=np.asarray(frozen['marker']).tobytes()
    def loss(params,frozen,observation,actions,support,noise,tau):
        x,u=flow_inputs(actions,support,noise,tau,xp=jnp)
        weight=sum(v['value']for v in params.values())
        value=fm_per_sample(x*weight,u,support,xp=jnp).mean()
        return value,dict(FM=value)
    tx=optimizer();opt=tx.init(active);ema=jax.tree.map(lambda x:x,active)
    checks={};reference=None
    for micro in(8,16,32,64):
        grad=make_gradient(None,micro,loss);gradient,value=grad(active,frozen,inputs)
        update=make_update(None,tx,micro,loss);p,o,e,metrics=update(active,frozen,opt,ema,inputs);jax.block_until_ready((p,o,e))
        if reference is None:reference=(gradient,p,o,e,value)
        grad_error=max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))for a,b in zip(jax.tree.leaves(gradient),jax.tree.leaves(reference[0]),strict=True))
        update_error=max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))for a,b in zip(jax.tree.leaves(p),jax.tree.leaves(reference[1]),strict=True))
        assert bool(metrics['all_finite'])and grad_error<1e-5 and update_error<1e-7
        checks[str(micro)]=dict(toy_gradient_max_abs=grad_error,toy_parameter_update_max_abs=update_error,
            loss=float(value),global_clip_multiplier=float(metrics['clip_multiplier']),finite=bool(metrics['all_finite']))
    assert np.asarray(frozen['marker']).tobytes()==before
    write(out/'ACTUAL.json',dict(status='CPU_REAL_BATCH_PREPROCESS_AND_TOY_UPDATE_CONTRACT_PASS'if image_error<=1e-6 else'CPU_PREPROCESS_NUMERIC_DIFFERENCE_REQUIRES_REVIEW',
        real_logical_batch64=True,bank_step=250,actual_rows_SHA256=__import__('hashlib').sha256(indices.tobytes()).hexdigest(),
        max_preprocess_leaf_abs=image_error,all_state_dropout_and_rows_exact=keys_match,finite_prefetch_cursor_exact=True,
        toy_updates=checks,actual_neural_model_calls=0,actual_neural_optimizer_updates=0,physics_ticks=0,
        not_GPU_qualification=True,wall_s=time.monotonic()-started,kernel_source_sha256=sha(Path(__file__).with_name('v92_perf_kernels.py'))))
    print(out/'ACTUAL.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
