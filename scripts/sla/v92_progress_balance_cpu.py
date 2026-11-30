"""Test the new gradient combination on CPU using existing observed geometry."""
import argparse, json, math
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write


def run(folder):
    import jax
    import jax.numpy as jnp
    from v92_progress_balance import combine, TARGET_RATIO
    assert jax.default_backend() == 'cpu'
    fn = jax.jit(combine)
    initial = json.loads((folder / 'F5_GRADIENT_LAMBDA_ACTUAL.json').read_bytes())['calibration']
    late = json.loads((folder / 'F5_POSTTRAIN_GRADIENT_ACTUAL.json').read_bytes())['results']
    cases = initial + late
    outputs = []
    for case in cases:
        nf, na, cosine = (case[k] for k in ['FM_norm', 'aux_norm', 'cosine'])
        fm = dict(expert=jnp.array([nf, 0.], jnp.float32))
        aux = dict(expert=jnp.array([na * cosine, na * math.sqrt(1. - cosine ** 2)], jnp.float32))
        g, m = fn(fm, aux)
        ratio = float(m['weighted_aux_FM_ratio'])
        assert ratio <= TARGET_RATIO + 1e-6 and float(m['combined_dot_FM']) > 0
        coefficient = min(1., TARGET_RATIO * nf / na)
        np.testing.assert_allclose(float(m['auxiliary_coefficient']), coefficient, rtol=2e-6)
        np.testing.assert_allclose(np.asarray(g['expert']), np.asarray(fm['expert']) + coefficient * np.asarray(aux['expert']), rtol=2e-6, atol=1e-7)
        outputs.append(dict(bank=case['bank'], step=case.get('step', 0), role=case.get('role', 'INITIAL'),
                            ratio=ratio, coefficient=float(m['auxiliary_coefficient'])))
    # One global ratio across groups; no hidden per-channel clipping.
    f = dict(expert=jnp.array([3.]), io=jnp.array([4.]))
    a = dict(expert=jnp.array([0.]), io=jnp.array([20.]))
    g, m = fn(f, a)
    np.testing.assert_allclose(float(m['auxiliary_coefficient']), .0625)
    np.testing.assert_allclose(np.asarray(g['io']), [5.25])
    z = dict(expert=jnp.zeros(2))
    u = dict(expert=jnp.array([1., 2.]))
    for fm, aux in [(z, u), (u, z), (z, z)]:
        got, met = fn(fm, aux)
        assert np.isfinite([float(x) for x in met.values()]).all()
        np.testing.assert_array_equal(np.asarray(got['expert']), np.asarray(fm['expert']))
    nonfinite = dict(expert=jnp.array([jnp.nan, 0.]))
    _, rejected = fn(u, nonfinite)
    assert not np.isfinite(float(rejected['auxiliary_norm']))
    # The candidate does not differentiate through the scaling rule.
    derivative = jax.grad(lambda x: combine(dict(expert=jnp.array([1.])), dict(expert=jnp.array([x])))[1]['auxiliary_coefficient'])(20.)
    assert float(derivative) == 0.
    result = dict(status='F5_BALANCE_GLOBAL_RATIO_COMBINATION_CPU_PASS_ENGINEERING_ONLY',
                  target_ratio=TARGET_RATIO, observed_geometries=len(outputs), rows=outputs,
                  single_global_coefficient=True, zero_norm_finite=True,
                  nonfinite_not_hidden=True, coefficient_stop_gradient=True,
                  unchanged_original_FM_aux_sampler_masks_and_labels=True,
                  scalar_geometry_not_real_model_gradient_or_behavior=True,
                  model_calls=0, optimizer_updates=0, physics_ticks=0,
                  source_SHA256=sha(Path(__file__)),
                  balance_source_SHA256=sha(Path(__import__('v92_progress_balance').__file__)))
    write(folder / 'F5_BALANCE_CPU_ACTUAL.json', result)
    print(json.dumps(dict(status=result['status'], observed_geometries=len(outputs), model_calls=0)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    run(**vars(p.parse_args()))
