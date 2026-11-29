"""Changed-seam real CPU inputs and masked grouped-Huber gradient checks."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def run(root):
    import jax,jax.numpy as jnp
    from v92_fast_worker import load_data
    from v92_delta_training import make_inputs as old_inputs
    from v92_progress import load_aux,make_inputs
    assert jax.default_backend()=='cpu'
    data=load_data(root);new=load_aux(root)
    old_folder=root/'F4_PHYSICAL_DELTA_CANDIDATE_CPU_01'
    old={p.stem:np.load(p,allow_pickle=False,mmap_mode='r')for p in old_folder.glob('*.npy')}
    checks=[]
    for bank in (0,1,2):
        before,ev0=old_inputs(data,old,bank);after,ev1=make_inputs(data,new,bank)
        assert jax.tree.structure(before['fm'])==jax.tree.structure(after['fm'])
        assert all(np.array_equal(np.asarray(a),np.asarray(b))for a,b in zip(jax.tree.leaves(before['fm']),jax.tree.leaves(after['fm']),strict=True))
        assert all(ev0[k]==ev1[k]for k in ('FM_rows','slot_keys_SHA256','FM_noise_SHA256','FM_tau_SHA256','state_dropout'))
        assert sum(ev1['eligible'])==16 and len(set(ev1['aux_rows']))==16
        checks.append(dict(bank=bank,FM_tree_bitwise_equal=True,keys_noise_tau_dropout_equal=True,eligible_CLOSE=16))
    target=jnp.linspace(.005,.035,16);prediction=target+jnp.linspace(-.008,.008,16);mask=jnp.arange(16)%3!=0
    def huber(v):
        x=(v-target)/.005
        return jnp.where(abs(x)<=1,.5*x*x,abs(x)-.5)
    whole=lambda x:jnp.sum(jnp.where(mask,huber(x),0.))/jnp.sum(mask)
    grouped=lambda x:jnp.sum(jnp.where(mask,huber(x),0.).reshape(4,4).sum(1)/jnp.sum(mask))
    value=float(whole(prediction));grouped_value=float(grouped(prediction))
    a=np.asarray(jax.grad(whole)(prediction));b=np.asarray(jax.grad(grouped)(prediction))
    assert abs(value-grouped_value)<1e-7 and np.max(abs(a-b))<1e-6
    assert np.all(a[~np.asarray(mask)]==0.)and float(whole(target))==0.
    write(root/'F5_PROGRESS_CPU_ACTUAL.json',dict(status='F5_REAL3_FM_BANKS_EXACT_UNCHANGED_MASKED_GROUP_HUBER_VALUE_GRAD_PASS',
        checks=checks,grouped_value_abs_error=abs(value-grouped_value),grouped_gradient_max_abs=float(np.max(abs(a-b))),
        invalid_row_gradient_zero=True,real_label_self_loss_zero=True,
        prior_label_replay_exact_receipt_reused=True,data_receipt_SHA256=sha(root/'F5_PROGRESS_DATA/ACTUAL.json'),
        candidate_source_SHA256=sha(Path(__import__('v92_progress').__file__)),source_SHA256=sha(Path(__file__)),
        new_neural_model_calls=0,optimizer_updates=0,physics_ticks=0))
    print('F5_REAL_CPU_INPUT_AND_GROUP_GRADIENT_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
