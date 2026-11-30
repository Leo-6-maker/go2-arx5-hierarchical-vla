"""Synthetic architecture/units/autodiff checks; not an SLA GPU qualification."""
import argparse
import hashlib
import json
from pathlib import Path


def run(root):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import f6_gripper_head as head
    assert jax.default_backend() == 'cpu'
    key = jax.random.PRNGKey(530610)
    parameters = head.initialize(key)
    count = sum(x.size for x in jax.tree.leaves(parameters))
    assert count == 320808
    x = head.features(jnp.ones((2, 2048)), jnp.zeros((2, 40, 32)), jnp.zeros((2, 7)), jnp.zeros((2, 1)))
    base = jax.random.normal(key, (2, 40, 10)).at[..., 9].set(.5)
    zero = jax.jit(head.predict)(parameters, x, base)
    assert np.array_equal(np.asarray(zero), np.asarray(base))
    # A deliberately nonzero fixture tests the actual output seam, not merely
    # a zero head. No optimizer is invoked or frozen model loaded.
    nonzero = dict(parameters, b3=jnp.linspace(-.7, .7, 40))
    changed = jax.jit(head.predict)(nonzero, x, base)
    assert np.array_equal(np.asarray(changed[..., :9]), np.asarray(base[..., :9]))
    assert np.any(np.asarray(changed[..., 9]) != np.asarray(base[..., 9]))
    teacher = jnp.full((2, 40), .021)
    mask = jnp.ones((2, 40), bool).at[:, 10:].set(False)
    value, grad = jax.value_and_grad(head.loss)(parameters, x, base, teacher, mask)
    assert abs(float(value) - .02) < 1e-6
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grad))
    assert np.any(np.asarray(grad['w3']) != 0) and np.array_equal(np.asarray(grad['w1']), np.zeros_like(grad['w1']))
    poisoned = teacher.at[:, 10:].set(float('nan'))
    assert float(head.loss(parameters, x, base, poisoned, mask)) == float(value)
    # Explicit stop-gradient makes upstream/base-array gradients zero even if
    # a caller accidentally asks for them. Base parameters are never optimizer leaves.
    upstream = jax.grad(lambda b: head.loss(parameters, x, b, teacher, mask))(base)
    assert np.count_nonzero(np.asarray(upstream)) == 0
    measured = np.asarray(x).copy()
    actual_command = head.features(jnp.ones((2, 2048)), jnp.zeros((2, 40, 32)), jnp.zeros((2, 7)), jnp.ones((2, 1)))
    assert np.array_equal(measured[..., :-1], np.asarray(actual_command)[..., :-1])
    assert not np.array_equal(measured[..., -1], np.asarray(actual_command)[..., -1])
    result = dict(status='F6_ZERO_HEAD_BITWISE_MOTION_AND_MASK_UNITS_AUTODIFF_CPU_FIXTURES_PASS_NOT_GPU',
        parameters=count, input_features=head.INPUT_DIM, zero_head_full_H40_bitwise_identity=True,
        nonzero_head_nonjaw9_bitwise_identity=True, explicit_frozen_base_gradient_zero=True,
        zero_output_head_final_layer_has_nonzero_gradient=True,
        unsupported_NaN_labels_ignored=True, same_A_B_structure_except_control_channel=True,
        one_mm_error_Huber=.02, synthetic_fixture_only=True, actual_SLA_base_loaded=False,
        real_feature_extraction_not_exercised=True, optimizer_updates=0,
        SLA_model_calls=0, physical_integrations=0, formal_training_admitted=False,
        head_source_SHA256=hashlib.sha256(Path(head.__file__).read_bytes()).hexdigest(),
        check_source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out = root / 'F6/F6_HEAD_CPU_ACTUAL.json'
    with out.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
