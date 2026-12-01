"""Affected loss/operator checks on real cached latents; no network or optimizer."""
import argparse
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,pinned
from v913_cpu import write


def run(root):
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    import v913_head_math as m
    from v96_f9_full_action_cpu import vector_decode
    from scripts.pi0292.eval_contract import matrix10
    from v911_motion import apply
    assert jax.default_backend()=='cpu'
    b=read(root/'V913/PREPARED_02/CORE_BINDING.json');visits=np.load(pinned(b['visits']));checks=[]
    for method in b['methods']:
        if not method['eligible']:continue
        with np.load(pinned(method['dataset']))as f:a={k:f[k].copy()for k in f.files}
        idx=visits[0];bp,br,tp,tr,mask,old=[j.asarray(a[k][idx])for k in m.FIELDS[1:]]
        z=j.zeros((64,40,7),j.float64)
        fun=lambda z:m.latent_loss(z,bp,br,tp,tr,mask,old,representation=method['representation'],retention=method['retention_lambda'])
        loss,grad=jax.value_and_grad(fun)(z)
        assert j.isfinite(loss)and j.isfinite(grad).all()and j.count_nonzero(grad[...,6])==0 and j.count_nonzero(grad[...,:6])>0
        # Unsupported NaNs are excluded; full old40 regularizer remains valid.
        f2=lambda z:m.latent_loss(z,bp,br,j.where(mask[...,None],tp,j.nan),j.where(mask[...,None,None],tr,j.nan),mask,old,
               representation=method['representation'],retention=method['retention_lambda'])
        l2,g2=jax.value_and_grad(f2)(z);assert j.isfinite(l2)and j.isfinite(g2).all()
        checks.append(dict(role=method['id'],finite_loss=float(loss),finite_motion_gradient=True,jaw_gradient_exact_zero=True,
            unsupported_nan_safe=True,retention_lambda=method['retention_lambda']))
    with np.load(pinned(read(root/'V912/PREPARED_01/CORE_BINDING.json')['evaluation_cache']))as f:B=f['base'].copy()
    assert all(np.array_equal(m.decode(v,np.zeros((40,7)),'LOCAL_CUBIC8'),v)for v in B)
    with np.load(root/'V912/EVAL_STEP0100/ROW_360.npz')as f:z=f['logits'].copy();base=f['base_B0'].copy()
    dr=m.components(j.asarray(z,np.float64),'LOCAL_CUBIC8');from v913_motion import basis
    q=np.concatenate([basis(True)[2]@np.stack([vector_decode(v[:3],.020)for v in z]),
         basis(True)[2]@np.stack([vector_decode(v[3:6],np.deg2rad(5.))for v in z])],axis=-1)
    error=float(np.abs(np.concatenate([np.asarray(x)for x in dr],axis=-1)-q).max());assert error<1e-10
    assert not np.any(q[10:])
    assert np.array_equal(m.decode(base,np.zeros((40,7)),'POINTWISE'),base)
    try:apply(base,np.full((40,6),1.),1.,matrix10)
    except ValueError as e:assert str(e)=='MOTION_POSITION_SUPPORT_20MM'
    else:raise AssertionError('SUPPORT_GATE_NOT_ACTIVE')
    write(root/'V913/CPU_QUALIFICATION_ACTUAL.json',dict(passed=True,qualified_roles=[x['role']for x in checks],checks=checks,
        actual136_zero_byte_identity=True,local_numpy_JAX_max_difference=error,local_suffix_exact_zero=True,
        original_support_rejection_retained=True,head_calls=0,optimizer_updates=0,physics_ticks=0,
        engineering_H200_qual2_and_restore_still_required=True))
    print('V913_CPU_LOSS_OPERATOR_QUAL_PASS',checks,error,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
