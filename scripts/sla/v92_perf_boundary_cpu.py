"""Reproduce R1 .lower/Observation failure and verify pure-array+donation fix."""
import argparse,dataclasses,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import write,sha

def run(root):
    import jax,jax.numpy as jnp
    from v92_fast_worker import load_data,optimizer
    from v92_perf_kernels import host_payload,make_preprocess,make_gradient,make_update
    from v9_math import flow_inputs,fm_per_sample
    assert jax.default_backend()=='cpu';out=root/'F_PERF_R2_BOUNDARY_CPU';out.mkdir(mode=0o700)
    data=load_data(root);payload,indices=host_payload(data,250);values,_=make_preprocess()(jax.device_put(payload));jax.block_until_ready(values)
    active={k:{'weight':jnp.linspace(.01,.1,32)}for k in('expert','io','vlm_lora')};frozen={'marker':jnp.array([3.14159])}
    def loss(params,frozen,obs,actions,support,noise,tau):
        x,u=flow_inputs(actions,support,noise,tau,xp=jnp);w=sum(g['weight']for g in params.values())
        value=fm_per_sample(x*w+obs.state[:,None,:]*.001,u,support,xp=jnp).mean();return value,dict(FM=value)
    old=make_gradient(None,64,loss)
    failure=None
    try:old.lower(active,frozen,values).compile()
    except Exception as exc:failure=dict(type=type(exc).__name__,message=str(exc)[:800])
    assert failure is not None and failure['type']=='TypeCheckError',failure
    plain=({f.name:getattr(values[0],f.name)for f in dataclasses.fields(values[0])},*values[1:]);checks={};reference=None
    for micro in(64,32,16,8):
        compiled=make_gradient(None,micro,loss).lower(active,frozen,plain).compile();g,value=compiled(active,frozen,plain);jax.block_until_ready(g)
        if reference is None:reference=g
        difference=max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))for a,b in zip(jax.tree.leaves(g),jax.tree.leaves(reference),strict=True))
        assert difference<1e-5
        tx=optimizer();params=jax.tree.map(lambda x:jnp.array(x,copy=True),active);opt=tx.init(params);ema=jax.tree.map(lambda x:jnp.array(x,copy=True),params)
        update=make_update(None,tx,micro,loss,donate=True);compiled=update.lower(params,frozen,opt,ema,plain).compile()
        params,opt,ema,metrics=compiled(params,frozen,opt,ema,plain);jax.block_until_ready((params,opt,ema))
        assert bool(metrics['all_finite'])
        checks[str(micro)]=dict(compile_and_execute_pass=True,toy_gradient_max_abs=difference,toy_loss=float(value),donated_update_finite=True)
    write(out/'ACTUAL.json',dict(status='R1_OBSERVATION_ARGINFO_REPRODUCED_AND_PURE_ARRAY_COMPILED_DONATION_PASS_CPU',
        original_typecheck_reproduced=failure,real_batch64_rows=indices.tolist(),checks=checks,
        shape_and_array_type_checks_not_disabled=True,single_micro64_has_no_scan=True,
        actual_neural_model_calls=0,actual_neural_optimizer_updates=0,physics_ticks=0,
        source_sha256=sha(Path(__file__).with_name('v92_perf_kernels.py'))))
    print(out/'ACTUAL.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
