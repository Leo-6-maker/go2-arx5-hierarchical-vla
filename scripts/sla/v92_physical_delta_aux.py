"""Prepared single-factor physical command-delta auxiliary; not training admission.

FM32, model inputs, all parameter partitions and execution gates stay original.
Only the second existing D5 width loss is a candidate objective. Width MSE/G7
are diagnostics, not additional weighted training terms. Full model/sampler/
gradient/recovery qualification must precede any formal use.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def sampler(graph):
    import jax, jax.numpy as jnp
    from flax import nnx
    from openpi.models import pi0
    from go2arx5_vla.sla_adapter import batch_v2
    from scripts.sla.mfree_c20_vectorfield_v3 import extracted_fields
    fields,source=extracted_fields(batch_v2,pi0)
    def sample(active,frozen,observation,noise):
        # The added objective targets the unchanged deployment sampler. The
        # original FM objective independently retains its original 'highest'.
        with jax.default_matmul_precision(None):
            policy=nnx.merge(graph,active['expert'],active['io'],active['vlm_lora'],frozen)
            prefix=fields['prefix_field'](policy,observation)
            def step(carry,_):
                x,tau=carry
                velocity=fields['cache_field'](policy,*prefix,x,tau)
                return(x+(-1./10)*velocity,tau+(-1./10)),None
            body=jax.checkpoint(step,prevent_cse=False)
            (value,_),_=jax.lax.scan(body,(noise,jnp.asarray(1.,jnp.float32)),None,length=10)
            return value
    return sample,source


def auxiliary_loss(graph,quantiles):
    import jax, jax.numpy as jnp
    from go2arx5_vla.sla_adapter import dense_g7_v6
    from go2arx5_vla.sla_adapter.grasp_supervision_d5 import width_losses
    sample,source=sampler(graph)
    low,high=(jnp.asarray(getattr(quantiles,k),jnp.float32)for k in('q01','q99'))
    def loss(active,frozen,observation,noise,previous_width,label_width):
        normalized=sample(active,frozen,observation,noise)
        latent=.5*(normalized[...,6]+1)*(high[6]-low[6]+1e-6)+low[6]
        width=.002+.040*jax.nn.sigmoid(latent)
        width_error,delta_error=width_losses(width,label_width,previous_width,xp=jnp)
        _,g7=dense_g7_v6.grip_speed_loss(normalized,low,high,previous_width,xp=jnp,sigmoid=jax.nn.sigmoid)
        return delta_error,dict(physical_width_MSE_diagnostic=width_error,
            physical_delta_MSE=delta_error,gripper=g7,all_finite=jnp.all(jnp.isfinite(normalized)))
    return jax.jit(jax.value_and_grad(loss,has_aux=True)),hashlib.sha256(source.encode()).hexdigest()


def prepare(root,output):
    """CPU-only derived view: four fullH40 rows from each original FM batch."""
    from scipy.special import expit
    from v92_fast_worker import load_data
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from go2arx5_vla.sla_adapter.grasp_supervision_d5 import width_losses
    import jax, jax.numpy as jnp
    assert jax.default_backend()=='cpu'and not output.exists()
    output.mkdir(mode=0o700)
    data=load_data(root);arrays,_,metadata=data
    context=root/'F4_PREVIOUS_COMMAND_INVENTORY_01/CAUSAL_CONTEXT.private.json'
    records=json.loads(context.read_bytes())['rows'];assert len(records)==1419
    for i,(record,row)in enumerate(zip(records,metadata,strict=True)):
        assert record['local_row']==i and record['original_row']==row['original_row']
        assert record['episode']==row['episode'] and record['anchor']==row['anchor']
        assert abs(record['query_native_s']-record['source_native_s']-.05)<1e-7
    previous=np.asarray([x['width_m']for x in records],np.float32)
    stats=json.loads((root/'F0/PACKAGE/STATISTICS.json').read_bytes())
    q=Quantiles(stats['roles']['actions']['q01'],stats['roles']['actions']['q99'])
    latent=q.unnormalize(np.asarray(arrays['actions'][...,:7]))
    width=(.002+.040*expit(latent[...,6])).astype(np.float32)
    supported=np.asarray(arrays['support']);width=np.where(supported,width,np.nan)
    bank=np.asarray(arrays['BANK2000']);slots=[]
    for step,indices in enumerate(bank):
        selected=[]
        for phase,family in(('CLOSE','F1'),('CLOSE','F2'),('LIFT','F1'),('LIFT','F2')):
            chosen=next(i for i,row in enumerate(indices)
                if metadata[int(row)]['group']==phase and metadata[int(row)]['family']==family and supported[int(row)].all())
            selected.append(chosen)
        assert len(set(selected))==4
        slots.append(selected)
    slots=np.asarray(slots,np.int32);selected=bank[np.arange(2000)[:,None],slots]
    assert np.isfinite(width[selected]).all()and supported[selected].all()
    for name,value in [('PREVIOUS_WIDTH.npy',previous),('LABEL_WIDTH.npy',width),('AUX_FM_SLOTS_2000.npy',slots)]:
        with(output/name).open('xb')as f:np.save(f,value,allow_pickle=False)
    # Analytical checks of the physical units and first-difference scaling.
    reference=jnp.linspace(.010,.030,40)[None];prev=jnp.asarray([.010])
    delta=lambda prediction:width_losses(prediction,reference,prev,xp=jnp)[1]
    perturbed=reference.at[0,0].add(.001)
    observed=float(delta(perturbed));gradient=np.asarray(jax.grad(delta)(perturbed))
    assert abs(observed-.0125)<1e-6 and abs(float(gradient[0,0])-25.)<1e-3
    unchanged=float(delta(reference));assert unchanged==0.
    real=np.asarray(width[selected[0]])
    _,matching=width_losses(real,real,previous[selected[0]],xp=np);assert float(matching)==0.
    write(output/'ACTUAL.json',dict(status='PHYSICAL_DELTA_SINGLE_TERM_CANDIDATE_DATA_AND_UNITS_CPU_ONLY',
        previous_context_SHA256=sha(context),F0_SHA256=sha(root/'F0/ACTUAL.json'),
        per_step_aux_rows=4,selection='FIRST_FULL40_CLOSE_F1_CLOSE_F2_LIFT_F1_LIFT_F2_FROM_SAME_FM64',
        samples_not_new_independent_demonstrations=True,
        aux_noise_stream='ORIGINAL_LOCKED_SLOT_STREAM4',state_dropout_and_augmentation='REUSE_SELECTED_FM_OBSERVATION',
        supported_fullH40_required=True,physical_command_width='0.002+0.040*sigmoid(existing_action_logit)',
        actual_previous_command_from_original_consumption=True,
        candidate_only_weighted_term='MEAN_SQUARED_PREDICTED_MINUS_TEACHER_PHYSICAL_DELTA_DIVIDED_BY_0.002M',
        width_MSE_and_G7_are_diagnostic_only=True,
        previous_cancels_in_delta_matching_not_new_neural_condition=True,
        analytical_single_point_1mm_error_expected=.0125,analytical_observed=observed,
        analytical_gradient_expected_per_m=25.,analytical_gradient_observed=float(gradient[0,0]),
        real_label_self_loss=float(matching),source_SHA256=sha(Path(__file__)),
        members=[dict(file=p.name,SHA256=sha(p),bytes=p.stat().st_size)for p in sorted(output.glob('*.npy'))],
        neural_model_calls=0,optimizer_updates=0,physics_ticks=0,
        full_sampler_field_parity='NOT_RUN',real_gradient_recovery_qualification='NOT_RUN',
        formal_training_admitted=False,coefficient_and_matched_training_registry='NOT_YET_SELECTED'))
    print(output/'ACTUAL.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    prepare(**vars(p.parse_args()))
