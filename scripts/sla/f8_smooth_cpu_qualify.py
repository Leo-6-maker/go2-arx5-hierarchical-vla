"""F8-S mathematical qualification only; no MLP/model call or optimizer application."""
import argparse
import ast
import inspect
import json
from pathlib import Path
import numpy as np
import f7_bounded_decoder as old
import f8_smooth_bounded_decoder as new
from v95_p10_clip_diagnostic import read, write, sha


def run(root):
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    assert jax.default_backend() == 'cpu'
    source = root/'V93/D8_INPUTS_01'
    rows = read(source/'ROWS.json')[:360]
    with np.load(source/'CACHE.npz', allow_pickle=False) as f:
        a = {k: f[k][:360] for k in ['base', 'teacher', 'mask', 'previous']}
    train = np.array([r['head_train'] for r in rows], bool)
    assert train.sum() == 282
    margins = []
    for i in np.flatnonzero(train):
        prior = float(a['previous'][i])
        for k in np.flatnonzero(a['mask'][i]):
            lo, hi = max(new.CLOSED, prior-new.DELTA), min(new.OPEN, prior+new.DELTA)
            target = float(a['teacher'][i, k]);fraction = (target-lo)/(hi-lo)
            margins.append(min(fraction, 1-fraction));prior = target
    minimum = min(margins)
    derived = float(2.**np.floor(np.log2(minimum)))
    assert len(margins) == 10550 and derived == new.EPSILON
    # Only representation changes: architecture, initializer and physical loss AST exactly match.
    for name in ['head_logits', 'initialize_like_f6', 'loss']:
        assert ast.dump(ast.parse(inspect.getsource(getattr(old, name)))) == ast.dump(ast.parse(inspect.getsource(getattr(new, name))))
    inverse = new.inverse_supported(a['base'], a['previous'], a['teacher'].astype(np.float64), a['mask'])
    assert inverse['valid_points'] == 13230 and inverse['maximum_supported_error_m'] < 1e-12
    zero = np.zeros((360, 40), np.float64)
    dz = new.numpy_decode(a['base'], a['previous'], zero)
    oz = old.numpy_decode(a['base'], a['previous'], zero)
    assert np.array_equal(dz['physical_H40'][..., :9], a['base'][..., :9])
    width = dz['width_m']
    differences = np.diff(np.concatenate([a['previous'][:, None], width], axis=1), axis=1)
    assert np.max(abs(differences))/.05 <= .04+1e-12
    assert width.min() >= new.CLOSED and width.max() <= new.OPEN
    evaluate = jax.jit(new.jax_widths)
    raw = new.CLOSED+new.STROKE*a['base'][..., 9]
    jit = np.asarray(evaluate(raw, a['previous'], zero))
    assert np.max(abs(jit-width)) < 1e-12
    extreme_checks = []
    for z in [-1000., -50., 50., 1000.]:
        h = np.full_like(zero, z)
        np_value = new.numpy_decode(a['base'], a['previous'], h)['width_m']
        jax_value = np.asarray(evaluate(raw, a['previous'], h))
        speed = np.max(abs(np.diff(np.concatenate([a['previous'][:, None], np_value], axis=1), axis=1)))/.05
        assert np.isfinite(jax_value).all() and np_value.min() >= new.CLOSED and np_value.max() <= new.OPEN and speed <= .04+1e-12
        assert np.max(abs(np_value-jax_value)) < 1e-12
        extreme_checks.append(dict(logit=z, max_speed_m_s=float(speed), finite=True,
                                   finite_precision_endpoint_saturation_possible=bool(np.any((np_value == new.CLOSED)|(np_value == new.OPEN)))))
    diagnostic = read(root/'V95/P10_CLIP_DIAG_01/ACTUAL.json')
    fd = read(root/'V95/P10_CLIP_DIAG_01/FINITE_DIFFERENCE_REFINEMENT_ACTUAL.json')
    assert fd['status'].startswith('CONTINUOUS_FP64') and diagnostic['decision'].startswith('F8_S')
    lookup = {r['actor_id']: i for i, r in enumerate(rows)}
    inward = []
    for row in diagnostic['B250_nonclosing_CLOSE']:
        i = lookup[row['id']]
        def endpoint(h):
            return new.jax_widths(jnp.asarray(raw[i]), jnp.asarray(a['previous'][i]), h)[9]
        grad = np.asarray(jax.grad(endpoint)(jnp.zeros(40, jnp.float64)))
        assert np.isfinite(grad).all() and abs(grad[:10]).sum() > 0
        inward.append(dict(id=row['id'], new_zero_head_endpoint_inward_sensitivity_L1=float(abs(grad[:10]).sum()),
                           original_saved_F7_B_endpoint_sensitivity=0., not_a_new_network_prediction=True))
    # Unsupported suffix cannot leak through a causal recurrence into earlier supervised outputs.
    i = next(i for i in range(360) if a['mask'][i].sum() < 40)
    mask = jnp.asarray(a['mask'][i]);target = jnp.asarray(a['teacher'][i], jnp.float64)
    def masked_math(h):
        q = new.jax_widths(jnp.asarray(raw[i]), jnp.asarray(a['previous'][i]), h)
        error = jnp.where(mask, (q-jnp.where(mask, target, 0.))/.005, 0.)
        huber = jnp.where(abs(error) <= 1, .5*error**2, abs(error)-.5)
        return huber.sum()/mask.sum()
    mg = np.asarray(jax.grad(masked_math)(jnp.zeros(40, jnp.float64)))
    assert np.isfinite(mg).all() and np.all(mg[~a['mask'][i]] == 0)
    out = root/'V95/F8S_CPU_01'
    assert not out.exists();out.mkdir(mode=0o700)
    with (out/'TEACHER_INVERSE_LOGITS.npz').open('xb') as f:
        np.savez_compressed(f, logits=inverse['logits'])
    value = dict(status='F8_S_SINGLE_DECODER_FACTOR_CPU_MATH_PASS_NOT_H200_OR_FORMAL_QUALIFICATION',
        mechanism=sha(root/'V95/P10_CLIP_DIAG_01/ACTUAL.json'), finite_difference_refinement=sha(root/'V95/P10_CLIP_DIAG_01/FINITE_DIFFERENCE_REFINEMENT_ACTUAL.json'),
        selected_factor='SMOOTH_BOUNDED_DECODER_ONLY', P10_weighting_not_changed=True,
        original360_cache_and282_training=True, epsilon=new.EPSILON, epsilon_derivation='largest_binary_power_leq_training_minimum_teacher_interior_fraction',
        training_supported_knots=10550, training_minimum_interior_fraction=minimum, supported_teacher_knots=13230,
        maximum_teacher_inverse_error_m=inverse['maximum_supported_error_m'], no_label_clipping=True,
        inverse_logits_SHA256=sha(out/'TEACHER_INVERSE_LOGITS.npz'),
        original_architecture_initializer_and_full_H40_Huber_AST_exact=True, original_optimizer_sampling_and_LR_required=True,
        zero_head_raw_identity=False, max_zero_vs_original_zero_width_difference_m=float(abs(width-oz['width_m']).max()),
        max_zero_vs_raw_width_difference_m=float(abs(width-raw).max()),
        zero_mapping_new_numerical_sigmoid_saturation_not_old_strict_clip=True,
        numpy_JIT_width_max_error_m=float(abs(width-jit).max()), nonjaw_bitwise_exact=True,
        max_zero_reference_speed_m_s=float(abs(differences).max()/.05), extreme_checks=extreme_checks,
        inward_decoder_sensitivity=inward, masked_nan_suffix_pure_math_gradient_finite=True,
        unsupported_logits_math_grad_exact_zero=True,
        original_physical_working_stroke_G40_full_H40_first_seam_preserved=True,
        full_original_scientific_evaluation_not_waived=True, smooth_decoder_SHA256=sha(Path(new.__file__)),
        original_decoder_SHA256=sha(Path(old.__file__)), source_SHA256=sha(Path(__file__)),
        new_neural_network_calls=0, optimizer_updates=0, physics_ticks=0, formal_training_admitted=False)
    write(out/'ACTUAL.json', value)
    print(json.dumps(dict(status=value['status'], epsilon=new.EPSILON, teacher_points=13230,
                          inverse_max_m=value['maximum_teacher_inverse_error_m'],
                          zero_vs_old_max_mm=1000*value['max_zero_vs_original_zero_width_difference_m'],
                          min_inward_sensitivity=min(x['new_zero_head_endpoint_inward_sensitivity_L1']for x in inward),
                          new_network_calls=0)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
