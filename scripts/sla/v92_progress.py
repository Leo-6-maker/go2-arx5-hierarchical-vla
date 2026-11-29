"""F5: original FM64 plus CLOSE P10 endpoint Huber; no import-time effects."""
import argparse,dataclasses,hashlib,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
_PREPROCESS=None
PLAN='89e03b01fc761acbb27999cf3aa83a591a1c7909'


def prepare(root,previous_folder):
    from v92_fast_worker import load_data
    from scipy.special import expit
    arrays,_,rows=load_data(root);out=root/'F5_PROGRESS_DATA';assert not out.exists()
    prior=json.loads((previous_folder/'ACTUAL.json').read_bytes())
    for member in prior['members']:assert sha(previous_folder/member['file'])==member['SHA256']
    previous=np.load(previous_folder/'PREVIOUS_WIDTH.npy',allow_pickle=False)
    widths=np.load(previous_folder/'LABEL_WIDTH.npy',allow_pickle=False)
    assert previous.shape==(1419,)and widths.shape==(1419,40)
    fixed=json.loads((root/'F0/PACKAGE/DIAG24.json').read_bytes())
    # Identify locked evaluation rows by original identity, never by model output.
    def collect(value):
        if isinstance(value,dict):
            if 'original_row'in value:yield int(value['original_row'])
            for v in value.values():yield from collect(v)
        elif isinstance(value,list):
            for v in value:yield from collect(v)
    protected=set(collect(fixed));assert len(protected)==24,(len(protected),fixed.keys())
    forbidden={i for i,row in enumerate(rows)if int(row['original_row'])in protected};assert len(forbidden)==24
    bank=np.asarray(arrays['BANK2000']);support=np.asarray(arrays['support']);slots=[];eligible=[]
    for indices in bank:
        selected=[i for i,row in enumerate(indices)if rows[int(row)]['group']=='CLOSE'];assert len(selected)==16
        slots.append(selected);eligible.append(support[indices[selected],:10].all(axis=1))
    slots=np.asarray(slots,np.int32);eligible=np.asarray(eligible,bool)
    selected=bank[np.arange(2000)[:,None],slots]
    endpoints=widths[:,9].astype(np.float32)
    assert np.isfinite(previous).all()and np.isfinite(endpoints[selected][eligible]).all()
    # Ineligible rows have zero loss/gradient, not a substituted supervision label.
    endpoints=np.where(np.isfinite(endpoints),endpoints,0.)
    calibration=[]
    for step in range(250,2000):
        if not(forbidden&set(bank[step].tolist()))and eligible[step].all():calibration.append(step)
        if len(calibration)==4:break
    assert len(calibration)==4,'Need four fixed24-disjoint real FM64 TRAIN calibration banks'
    extra=[]
    for group in ('APPROACH_DESCEND','CLOSE','LIFT','HOLD'):
        for family in ('F1','F2'):
            candidates=[i for i,r in enumerate(rows)if r['group']==group and r['family']==family and i not in forbidden and support[i,:10].all()]
            chosen=[];episodes=set()
            for i in candidates:
                if rows[i]['episode']not in episodes:chosen.append(i);episodes.add(rows[i]['episode'])
                if len(chosen)==3:break
            # Some HOLD families contain fewer than three eligible episodes.
            # Retain distinct rows/anchors and disclose actual episode coverage.
            chosen.extend(i for i in candidates if i not in chosen)
            chosen=chosen[:3];assert len(chosen)==3,(group,family)
            first_noise=len(extra)
            extra.extend(dict(local_row=i,original_row=rows[i]['original_row'],episode=rows[i]['episode'],group=group,family=family,support_points=int(support[i].sum()),
                noise_seed=530510,noise_id=10000+first_noise+j)for j,i in enumerate(chosen))
    assert len(extra)==24 and len({x['local_row']for x in extra})==24
    out.mkdir(mode=0o700)
    for name,value in [('PREVIOUS_WIDTH',previous),('TEACHER_ENDPOINT',endpoints),('CLOSE_SLOTS',slots),('ELIGIBLE',eligible)]:
        with(out/(name+'.npy')).open('xb')as f:np.save(f,value,allow_pickle=False)
    # Huber units: 1mm endpoint error => .02 and derivative40/m; 10mm =>1.5.
    huber=lambda e:np.where(abs(e)<=1,.5*e*e,abs(e)-.5)
    assert abs(float(huber(.001/.005))-.02)<1e-12 and float(huber(.010/.005))==1.5
    progress=((endpoints[selected]-previous[selected])-(endpoints[selected]-previous[selected]))/.005
    assert np.max(abs(progress[eligible]))==0.
    write(out/'ACTUAL.json',dict(status='F5_ALL16_CLOSE_SLOTS_REAL_P10_ENDPOINT_DATA_CPU_SEALED',plan=PLAN,
        original_F0_SHA256=sha(root/'F0/ACTUAL.json'),prior_qualified_label_receipt_SHA256=sha(previous_folder/'ACTUAL.json'),
        prior_real_consumption_context_SHA256=prior['previous_context_SHA256'],source_SHA256=sha(Path(__file__)),
        bank_steps=2000,FM_samples=64,aux_slots=16,aux_group_size=4,eligible_slots_per_bank=eligible.sum(axis=1).tolist(),
        calibration_banks=calibration,calibration_disjoint_fixed24=True,calibration_is_TRAIN_not_independent=True,
        calibration_rows=[bank[s].tolist()for s in calibration],extra24=extra,extra24_disjoint_fixed24=True,
        noise_stream='EXACT_ORIGINAL_BANK_SLOT_STREAM4_SAME_AS_F4; NO_NEW_FM_RNG',
        objective='MEAN_VALID_CLOSE_HUBER(((qhat9-prev)-(qteacher9-prev))/.005)',
        previous_is_real_consumed_command_not_new_actor_condition=True,endpoint_index=9,scale_m=.005,
        label_self_loss=0.,huber_1mm=.02,huber_10mm=1.5,
        lambda_candidates=[.03,.1,.3,1.],lambda_ratio_target=.25,lambda_median_range=[.1,.5],lambda_max_batch_ratio=1.,
        lambda_persistent_conflict_rule='BLOCK_IF_ALL4_RAW_FM_AUX_COSINES_NONPOSITIVE; EACH_SELECTED_ADAM_UPDATE_MUST_DESCEND_AUX',
        evaluation_noninferiority=dict(LIFT_TCP_projected_progress_m=.0001,LIFT_jaw_release_m=.00005,
            APPROACH_teacher_endpoint_error_m=.0001,APPROACH_correct_teacher_direction_required=True,
            justification='Original sampler parity physical tolerances0.1mmTCP/0.05mmjaw; no new nonjaw full gate violations; fixed before F5 outputs',
            HOLD_original_full_gate='6/6',same_raw_not_EMA=True),
        members=[dict(file=p.name,SHA256=sha(p),bytes=p.stat().st_size)for p in sorted(out.glob('*.npy'))],
        model_calls=0,optimizer_updates=0,physics_ticks=0))
    print(json.dumps(dict(status='F5_CPU_DATA_READY',calibration_banks=calibration,extra24=len(extra),eligible_min=int(eligible.sum(1).min()))))


def load_aux(root):
    folder=root/'F5_PROGRESS_DATA';proof=json.loads((folder/'ACTUAL.json').read_bytes())
    assert proof['status']=='F5_ALL16_CLOSE_SLOTS_REAL_P10_ENDPOINT_DATA_CPU_SEALED'
    for member in proof['members']:assert sha(folder/member['file'])==member['SHA256']
    return {p.stem:np.load(p,allow_pickle=False,mmap_mode='r')for p in folder.glob('*.npy')}


def make_inputs(data,aux,step,payload_rows=None):
    global _PREPROCESS
    import jax,jax.numpy as jnp
    from v92_perf_kernels import host_payload,make_preprocess
    payload,rows=host_payload(data,step)if payload_rows is None else payload_rows
    assert np.array_equal(rows,np.asarray(data[0]['BANK2000'][step]))
    if _PREPROCESS is None:_PREPROCESS=make_preprocess()
    values,drop=_PREPROCESS(jax.device_put(payload))
    fm=({f.name:getattr(values[0],f.name)for f in dataclasses.fields(values[0])},*values[1:])
    slots=np.asarray(aux['CLOSE_SLOTS'][step]);indices=rows[slots];valid=np.asarray(aux['ELIGIBLE'][step])
    noise=jax.vmap(lambda k:jax.random.normal(k,(40,32),dtype=jnp.float32))(jnp.asarray(payload['keys'][slots,4]))
    observation=jax.tree.map(lambda x:x[slots],fm[0]);previous=np.asarray(aux['PREVIOUS_WIDTH'][indices]);expected=np.asarray(aux['TEACHER_ENDPOINT'][indices])
    inputs=dict(fm=fm,aux=(observation,noise,jax.device_put(previous),jax.device_put(expected),jax.device_put(valid)))
    jax.block_until_ready(inputs)
    evidence=dict(step=step,FM_rows=rows.tolist(),aux_rows=indices.tolist(),aux_FM_slots=slots.tolist(),eligible=valid.tolist(),
        slot_keys_SHA256=hashlib.sha256(payload['keys'].tobytes()).hexdigest(),FM_noise_SHA256=hashlib.sha256(np.asarray(fm[3]).tobytes()).hexdigest(),
        FM_tau_SHA256=hashlib.sha256(np.asarray(fm[4]).tobytes()).hexdigest(),state_dropout=np.asarray(drop).tolist(),
        aux_noise_SHA256=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest(),auxiliary_previous_width_SHA256=hashlib.sha256(previous.tobytes()).hexdigest(),
        auxiliary_expected_endpoint_SHA256=hashlib.sha256(expected.tobytes()).hexdigest())
    return inputs,evidence


def make_aux_gradient(graph,quantiles):
    import jax,jax.numpy as jnp
    from openpi.models.model import Observation
    from v92_physical_delta_aux import sampler
    sample,_=sampler(graph);low,high=(jnp.asarray(getattr(quantiles,k),jnp.float32)for k in ('q01','q99'))
    def loss(p,f,obs,noise,previous,teacher,valid,denominator):
        normalized=sample(p,f,Observation(**obs),noise)
        latent=.5*(normalized[:,9,6]+1)*(high[6]-low[6]+1e-6)+low[6]
        predicted=.002+.040*jax.nn.sigmoid(latent)
        error=((predicted-previous)-(teacher-previous))/.005
        huber=jnp.where(abs(error)<=1,.5*error*error,abs(error)-.5)
        value=jnp.sum(jnp.where(valid,huber,0.))/denominator
        return value,dict(predicted=predicted,teacher=teacher,previous=previous,valid=valid,
            normalized_finite=jnp.all(jnp.isfinite(normalized)),saturated=(jax.nn.sigmoid(latent)<=1e-6)|(jax.nn.sigmoid(latent)>=1-1e-6))
    derivative=jax.value_and_grad(loss,has_aux=True)
    def calculate(p,f,inputs):
        grouped=jax.tree.map(lambda x:x.reshape((4,4,*x.shape[1:])),inputs)
        denominator=jnp.maximum(1.,jnp.sum(inputs[-1]))
        zeros=jax.tree.map(lambda x:jnp.zeros_like(x,dtype=jnp.float32),p)
        def body(carry,chunk):
            gradient,value=carry
            (v,detail),g=derivative(p,f,*chunk,denominator)
            return(jax.tree.map(lambda a,b:a+b.astype(jnp.float32),gradient,g),value+v),detail
        (gradient,value),detail=jax.lax.scan(body,(zeros,jnp.array(0.,jnp.float32)),grouped)
        return gradient,value,detail
    return jax.jit(calculate)


def update_function(graph,tx,quantiles,coefficient):
    import jax,jax.numpy as jnp,optax
    from v9_math import clip_global
    from v92_perf_kernels import make_gradient,make_update
    assert coefficient in(0.,.03,.1,.3,1.)
    if coefficient==0.:
        fast=make_update(graph,tx,64,donate=True)
        return jax.jit(lambda p,f,o,e,x:fast(p,f,o,e,x['fm']),donate_argnums=(0,2,3))
    fm_gradient=make_gradient(graph,64);other=make_aux_gradient(graph,quantiles)
    def update(p,f,o,e,inputs):
        g,fm=fm_gradient(p,f,inputs['fm']);a,progress,detail=other(p,f,inputs['aux'])
        g=jax.tree.map(lambda x,y:x+coefficient*y,g,a);g,norm,multiplier=clip_global(g,1.)
        group={k:jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32)**2)for x in jax.tree.leaves(v)))for k,v in g.items()}
        updates,o=tx.update(g,o,p);p=optax.apply_updates(p,updates);e=jax.tree.map(lambda x,y:.999*x+.001*y,e,p)
        finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))for x in jax.tree.leaves((p,o,e,g,fm,progress,detail))]))
        return p,o,e,dict(loss=fm+coefficient*progress,FM=fm,progress=progress,auxiliary=detail,
            gradient_norm=norm,clip_multiplier=multiplier,group_gradient_norms=group,all_finite=finite)
    return jax.jit(update,donate_argnums=(0,2,3))


def step(out,compiled,p,f,o,e,inputs,evidence,logical,label,coefficient):
    import jax,os,time
    from v92_fast_worker import append
    append(out/'ACTUAL_VISITS.jsonl',dict(label=label,coefficient=coefficient,**evidence))
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',dict(kind='START',logical_step=logical,label=label,coefficient=coefficient,PID=os.getpid()))
    start=time.monotonic();p,o,e,m=compiled(p,f,o,e,inputs);jax.block_until_ready((p,o,e,m))
    assert bool(m['all_finite'])and all(float(v)>0 for v in m['group_gradient_norms'].values())
    record=dict(kind='COMPLETE',logical_step=logical,label=label,coefficient=coefficient,PID=os.getpid(),loss=float(m['loss']),
        gradient_norm=float(m['gradient_norm']),clip_multiplier=float(m['clip_multiplier']),
        group_gradient_norms={k:float(v)for k,v in m['group_gradient_norms'].items()},wall_seconds=time.monotonic()-start,
        real_FM_samples=64,auxiliary_model_trajectories=16 if coefficient else 0,eligible_auxiliary_rows=int(np.asarray(inputs['aux'][-1]).sum())if coefficient else 0)
    if coefficient:record.update(FM=float(m['FM']),progress=float(m['progress']))
    append(out/'OPTIMIZER_INVOCATIONS.jsonl',record);print('F5_REAL_UPDATE',json.dumps(record),flush=True)
    return p,o,e,record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('previous_folder',type=Path)
    prepare(**vars(parser.parse_args()))
