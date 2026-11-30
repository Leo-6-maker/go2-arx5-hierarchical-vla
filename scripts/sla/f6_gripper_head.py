"""F6 proposal: zero-output head; frozen motion arrays never enter its optimizer."""
PREFIX_DIM = 2048
INPUT_DIM = PREFIX_DIM + 40 * 7 + 7 + 1
HIDDEN = 128
HORIZON = 40


def initialize(key):
    import jax
    import jax.numpy as jnp
    a, b = jax.random.split(key)
    return dict(w1=jax.random.normal(a, (INPUT_DIM, HIDDEN)) / INPUT_DIM**.5,
        b1=jnp.zeros(HIDDEN), w2=jax.random.normal(b, (HIDDEN, HIDDEN)) / HIDDEN**.5,
        b2=jnp.zeros(HIDDEN), w3=jnp.zeros((HIDDEN, HORIZON)), b3=jnp.zeros(HORIZON))


def features(prefix, normalized_base_H40, normalized_measured_state7, control_channel):
    import jax
    import jax.numpy as jnp
    assert prefix.shape[-1] == PREFIX_DIM
    assert normalized_base_H40.shape[-2:] == (40, 32)
    assert normalized_measured_state7.shape[-1] == 7 and control_channel.shape[-1] == 1
    # Deterministic per-row scaling, not a learned normalizer or validation fit.
    pooled = prefix / jnp.sqrt(jnp.mean(prefix**2, axis=-1, keepdims=True) + 1e-6)
    x = jnp.concatenate([pooled, normalized_base_H40[..., :7].reshape((*prefix.shape[:-1], 280)),
        normalized_measured_state7, control_channel], axis=-1)
    assert x.shape[-1] == INPUT_DIM
    return jax.lax.stop_gradient(x)


def predict(parameters, frozen_features, frozen_physical_H40):
    import jax
    import jax.numpy as jnp
    assert frozen_physical_H40.shape[-2:] == (40, 10)
    x = jax.lax.stop_gradient(frozen_features)
    base = jax.lax.stop_gradient(frozen_physical_H40)
    hidden = jax.nn.gelu(x @ parameters['w1'] + parameters['b1'])
    hidden = jax.nn.gelu(hidden @ parameters['w2'] + parameters['b2'])
    # <=40mm is the complete original working stroke, not a new safety gate.
    # The resulting absolute width may still be invalid: do not silently clamp
    # it. The unchanged downstream full-H40/first-seam gate must reject it.
    residual_fraction = jnp.tanh(hidden @ parameters['w3'] + parameters['b3'])
    return base.at[..., 9].add(residual_fraction)


def loss(parameters, x, base, teacher_command_width_m, valid):
    import jax.numpy as jnp
    predicted = predict(parameters, x, base)
    width = .002 + .040 * predicted[..., 9]
    target = jnp.where(valid, teacher_command_width_m, 0.)
    error = jnp.where(valid, (width - target) / .005, 0.)
    huber = jnp.where(abs(error) <= 1., .5 * error**2, abs(error) - .5)
    per_row = jnp.sum(huber, axis=-1) / jnp.maximum(1, jnp.sum(valid, axis=-1))
    eligible = jnp.any(valid, axis=-1)
    return jnp.sum(jnp.where(eligible, per_row, 0.)) / jnp.maximum(1, jnp.sum(eligible))


def make_prefix_extractor(graph):
    """Separate read-only prefix pass; charge it in addition to ordinary inference.

    Do not fuse this with Provider.infer: its original compiled output remains
    the exact frozen movement source. Call parity is qualified before caching.
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models.model import preprocess_observation

    def extract(active, frozen, observation):
        policy = nnx.merge(graph, active['expert'], active['io'], active['vlm_lora'], frozen)
        observation = preprocess_observation(None, observation, train=False)
        tokens, mask, _ = policy.embed_prefix(observation)
        mask = mask[..., None].astype(jnp.float32)
        prefix = jnp.sum(tokens.astype(jnp.float32) * mask, axis=1) / jnp.maximum(1., jnp.sum(mask, axis=1))
        assert prefix.shape[-1] == PREFIX_DIM
        return jax.lax.stop_gradient(prefix)
    return jax.jit(extract)
