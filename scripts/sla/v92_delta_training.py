"""F4 matched FM32 + one physical delta term; no import-time model effects."""
import dataclasses, hashlib, json, time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha
from v92_fast_worker import append
_PREPROCESS=None


def load_aux(root):
    folder=root/'F4_PHYSICAL_DELTA_DATA'
    proof=json.loads((folder/'ACTUAL.json').read_bytes())
    assert proof['status']=='PHYSICAL_DELTA_SINGLE_TERM_CANDIDATE_DATA_AND_UNITS_CPU_ONLY'
    for row in proof['members']: assert sha(folder/row['file'])==row['SHA256']
    return {p.stem:np.load(p,allow_pickle=False,mmap_mode='r')for p in folder.glob('*.npy')}


def make_inputs(data,aux,step,payload_rows=None):
    global _PREPROCESS
    import jax, jax.numpy as jnp
    from v92_perf_kernels import host_payload,make_preprocess
    payload,rows=host_payload(data,step)if payload_rows is None else payload_rows
    assert np.array_equal(rows,np.asarray(data[0]['BANK2000'][step]))
    if _PREPROCESS is None:_PREPROCESS=make_preprocess()
    values,drop=_PREPROCESS(jax.device_put(payload))
    fm=({f.name:getattr(values[0],f.name)for f in dataclasses.fields(values[0])},*values[1:])
    slots=np.asarray(aux['AUX_FM_SLOTS_2000'][step]);selected=rows[slots]
    assert slots.shape==(4,)and np.asarray(data[0]['support'][selected]).all()
    previous=np.asarray(aux['PREVIOUS_WIDTH'][selected]);expected=np.asarray(aux['LABEL_WIDTH'][selected])
    assert expected.shape==(4,40)and np.isfinite(expected).all()and np.isfinite(previous).all()
    key=jnp.asarray(payload['keys'][slots,4])
    noise=jax.vmap(lambda k:jax.random.normal(k,(40,32),dtype=jnp.float32))(key)
    observation=jax.tree.map(lambda x:x[slots],fm[0])
    inputs=dict(fm=fm,aux=(observation,noise,jax.device_put(previous),jax.device_put(expected)))
    jax.block_until_ready(inputs)
    evidence=dict(step=step,FM_rows=rows.tolist(),aux_rows=selected.tolist(),aux_FM_slots=slots.tolist(),
        slot_keys_SHA256=hashlib.sha256(payload['keys'].tobytes()).hexdigest(),
        FM_noise_SHA256=hashlib.sha256(np.asarray(fm[3]).tobytes()).hexdigest(),
        FM_tau_SHA256=hashlib.sha256(np.asarray(fm[4]).tobytes()).hexdigest(),
        state_dropout=np.asarray(drop).tolist(),aux_noise_SHA256=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest(),
        auxiliary_expected_width_SHA256=hashlib.sha256(expected.tobytes()).hexdigest(),
        auxiliary_previous_width_SHA256=hashlib.sha256(previous.tobytes()).hexdigest())
    return inputs,evidence


def update_function(graph,tx,quantiles,coefficient):
    import jax, jax.numpy as jnp,optax
    from openpi.models.model import Observation
    from v9_math import clip_global
    from v92_perf_kernels import make_gradient,make_update
    from v92_physical_delta_aux import auxiliary_loss
    assert coefficient in(0.,.1)
    if coefficient==0.:
        fast=make_update(graph,tx,64,donate=True)
        return jax.jit(lambda p,f,o,e,x:fast(p,f,o,e,x['fm']),donate_argnums=(0,2,3))
    fm_gradient=make_gradient(graph,64);aux_gradient,_=auxiliary_loss(graph,quantiles)
    def update(active,frozen,opt,ema,inputs):
        gradient,fm=fm_gradient(active,frozen,inputs['fm'])
        observation,noise,previous,expected=inputs['aux']
        (delta,detail),other=aux_gradient(active,frozen,Observation(**observation),noise,previous,expected)
        gradient=jax.tree.map(lambda g,a:g+coefficient*a,gradient,other)
        gradient,norm,multiplier=clip_global(gradient,1.)
        group={k:jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32)**2)for x in jax.tree.leaves(v)))for k,v in gradient.items()}
        updates,opt=tx.update(gradient,opt,active);active=optax.apply_updates(active,updates)
        ema=jax.tree.map(lambda a,b:.999*a+.001*b,ema,active)
        loss=fm+coefficient*delta
        finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(v))for v in jax.tree.leaves((active,opt,ema,gradient,loss,detail))]))
        return active,opt,ema,dict(loss=loss,FM=fm,physical_delta=delta,auxiliary=detail,
            gradient_norm=norm,clip_multiplier=multiplier,group_gradient_norms=group,all_finite=finite)
    return jax.jit(update,donate_argnums=(0,2,3))


def step(out,compiled,p,f,opt,ema,inputs,evidence,step,label,coefficient):
    import jax,os
    append(out/'ACTUAL_VISITS.jsonl',dict(label=label,coefficient=coefficient,**evidence))
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',logical_step=step,label=label,coefficient=coefficient,PID=os.getpid()))
    clock=time.monotonic();p,opt,ema,metrics=compiled(p,f,opt,ema,inputs)
    jax.block_until_ready((p,opt,ema,metrics))
    assert bool(metrics['all_finite'])and all(float(v)>0 for v in metrics['group_gradient_norms'].values())
    record=dict(kind='COMPLETE',logical_step=step,label=label,coefficient=coefficient,PID=os.getpid(),
        loss=float(metrics['loss']),gradient_norm=float(metrics['gradient_norm']),
        group_gradient_norms={k:float(v)for k,v in metrics['group_gradient_norms'].items()},
        wall_seconds=time.monotonic()-clock,real_FM_samples=64,auxiliary_model_trajectories=4 if coefficient else 0)
    if coefficient: record.update(FM=float(metrics['FM']),physical_delta=float(metrics['physical_delta']))
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',record)
    print('F4_REAL_UPDATE',json.dumps(record),flush=True)
    return p,opt,ema,record


def sampler_parity(graph,p,f,inputs,quantiles,output=None):
    import jax
    from flax import nnx
    from openpi.models.model import Observation
    from scipy.special import expit
    from scipy.spatial.transform import Rotation
    from v92_physical_delta_aux import sampler
    cached,_=sampler(graph);obs,noise,_,_=inputs['aux']
    @jax.jit
    def ordinary(p,f,obs,noise):
        model=nnx.merge(graph,p['expert'],p['io'],p['vlm_lora'],f)
        return model.sample_actions(jax.random.PRNGKey(0),Observation(**obs),num_steps=10,noise=noise)
    @jax.jit
    def differentiable(p,f,obs,noise):return cached(p,f,Observation(**obs),noise)
    values=[]
    for label,function in [('ORDINARY',ordinary),('DIFFERENTIABLE',differentiable)]:
        if output is not None:append(Path(output).parent/'SAMPLER_MODEL_CALLS.jsonl',dict(kind='START',label=label,trajectories=4))
        value=np.asarray(function(p,f,obs,noise))
        finite=value.shape==(4,40,32)and bool(np.isfinite(value).all())
        if output is not None:append(Path(output).parent/'SAMPLER_MODEL_CALLS.jsonl',dict(kind='COMPLETE',label=label,
            trajectories=4,finite=finite,normalized_SHA256=hashlib.sha256(value.tobytes()).hexdigest()))
        assert finite
        values.append(value)
    a,b=values
    assert a.shape==b.shape==(4,40,32)and np.isfinite(a).all()and np.isfinite(b).all()
    la,lb=[quantiles.unnormalize(x[...,:7])for x in(a,b)]
    if output is not None:
        with Path(output).open('xb')as stream:np.savez(stream,ordinary_normalized=a,cached_normalized=b,ordinary_latent7=la,cached_latent7=lb)
    xyz=float(np.linalg.norm(la[...,:3]-lb[...,:3],axis=-1).max())
    ra=Rotation.from_rotvec(la[...,3:6].reshape(-1,3));rb=Rotation.from_rotvec(lb[...,3:6].reshape(-1,3))
    angle=float(np.rad2deg((ra*rb.inv()).magnitude()).max())
    jaw=float(np.max(abs(.040*(expit(la[...,6])-expit(lb[...,6])))))
    return dict(normalized_max_abs=float(np.max(abs(a-b))),TCP_max_m=xyz,SO3_max_deg=angle,jaw_max_m=jaw,
        sampler_calls=2,trajectories=8,physical_parity_pass=xyz<=.0001 and angle<=.1 and jaw<=.00005,
        ordinary_and_cached_same_noise=True,ordinary_sampler_not_replaced=True)
