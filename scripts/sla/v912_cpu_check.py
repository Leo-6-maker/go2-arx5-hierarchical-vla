"""R1 gradient/causality/zero/roster checks, without a network invocation."""
import json
from pathlib import Path
import sys
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v911_study import write


def run(root):
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    import v912_r1_math as m
    import v97_pose_math as old
    assert jax.default_backend()=='cpu'
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');roster=read(pinned(b['evaluation_roster']))
    with np.load(pinned(b['dataset']))as f:a={k:f[k].copy()for k in f.files}
    visits=np.load(pinned(b['visits']));indices=visits[0]
    bp,br,tp,tr,mask=[j.asarray(a[n][indices])for n in ['base_position','base_rotation','target_position','target_rotation','common_fit_mask']]
    z=j.zeros((64,40,7),j.float64)
    value,grad=jax.value_and_grad(m.motion_loss)(z,bp,br,tp,tr,mask)
    assert j.isfinite(value)and j.isfinite(grad).all()and j.count_nonzero(grad[...,6])==0
    assert j.count_nonzero(grad[...,:6])>0
    def original(q):
        return old.latent_loss(m.motion_logits(q),bp,br,j.asarray(a['base_width'][indices]),tp,tr,j.asarray(a['target_width'][indices]),mask,motion=True)
    grad_old=jax.grad(original)(z)
    delta=float(j.max(j.abs(grad[...,:6]-grad_old[...,:6])))
    assert delta<1e-10 # Mathematical same motion gradient; not a serial/batched training gate.
    tpn=j.where(mask[...,None],tp,j.nan);trn=j.where(mask[...,None,None],tr,j.nan)
    vn,gn=jax.value_and_grad(m.motion_loss)(z,bp,br,tpn,trn,mask)
    assert j.isfinite(vn)and j.isfinite(gn).all()and j.all(gn[~mask]==0)
    with np.load(pinned(b['evaluation_cache']))as f:base=f['base'].copy()
    assert all(m.decode(x,np.zeros((40,7))).tobytes()==x.tobytes()for x in base)
    # Same fixed raw input/endpoint has one R1 call, even for a four-component
    # full composition. No synthetic call enters the real component journal.
    slots={(x['step'],x['id'])for x in roster['full_checks']};assert len(slots)==8
    planned=sum(136+3*sum(x['step']==step for x in roster['full_checks'])for step in [0,100,250])
    assert planned==432
    assert b['original_scorer']['path']and b['original_scorer']['sha256']=='6bf014ca9f13337943075fe33f37a5bb97014df06860b0b6be05b47fd0a48da3'
    assert read(pinned(b['user_allocation']))['actual_grant']
    write(root/'V912/R1_CPU_QUALIFICATION_ACTUAL.json',dict(schema='V912_R1_CPU_MECHANISM_QUALIFICATION',
        passed=True,real_frozen_first_batch_rows=indices.tolist(),finite_motion_loss=float(value),
        finite_motion_latent_gradient=True,disabled_jaw_latent_gradient_exact_zero=True,
        motion_gradient_difference_vs_original_constant_jaw_loss=delta,
        unsupported_NaN_targets_not_read=True,unsupported_motion_gradient_zero=True,
        real_B0_zero_raw_byte_identity_cases=136,four_component_composition_R1_slot_counted_once=True,
        fixed_components_max=432,original_scorer_presealed=True,original_19_missing_ACK_not_fabricated=True,
        new_network_initializations=0,new_model_calls=0,new_optimizer_updates=0,physics_ticks=0,
        not_H200_qualification_or_training_result=True,source_SHA256=sha(Path(__file__))))
    print('R1_CPU_MECHANISM_PASS_NO_HEAD_FORWARD',delta,planned,flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
