"""Separate candidate A2/S2 suffix paths; no current learner/provider is changed."""

import numpy as np

from v71_condition_input import ConditionSpec, NEUTRAL_SCALAR_KEY, PROJECTION_KEYS


def condition_tokens(tokens, condition, projection, *, xp):
    if not (tokens.ndim == 3 and condition.ndim == 2 and condition.shape[0] == tokens.shape[0]
            and projection.shape == (condition.shape[1], tokens.shape[-1])):
        raise ValueError("Incompatible physical-condition projection")
    return tokens + xp.expand_dims((condition @ projection).astype(tokens.dtype), axis=1)


class Go2PhysicalCondition:
    def __init__(self, policy, condition, projection, *, domain="target"):
        if domain != "target" or not policy.pi05 or policy.action_horizon != 40 or policy.action_dim != 32:
            raise ValueError("A2/S2 are separate Go2 pi0.5 H40x32 branches")
        self._policy, self._condition, self._projection = policy, condition, projection

    def __getattr__(self, key):
        return getattr(self._policy, key)

    def embed_suffix(self, observation, noisy_actions, timestep):
        import jax.numpy as jnp

        tokens, padding, causal, time_condition = self._policy.embed_suffix(observation, noisy_actions, timestep)
        return condition_tokens(tokens, self._condition, self._projection, xp=jnp), padding, causal, time_condition

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        from openpi.models.pi0 import Pi0

        return Pi0.sample_actions(self, rng, observation, num_steps=num_steps, noise=noise)


def extend_target_io(parameters, spec):
    """Add one new zero projection, preserving the inherited neutral scalar leaf.

    New parameter/optimizer/checkpoint ABI is required. No old manifest is
    modified and no completed checkpoint is silently relabeled as this graph.
    """
    from flax import nnx
    import jax.numpy as jnp

    if not isinstance(spec, ConditionSpec):
        raise ValueError("A fixed TRAIN condition specification is required")
    target = parameters["target"]
    if any(key in target for key in PROJECTION_KEYS.values()):
        raise ValueError("Do not stack A2/S2 or initialize the same condition twice")
    if NEUTRAL_SCALAR_KEY in target:
        scalar = np.asarray(target[NEUTRAL_SCALAR_KEY].value)
        if scalar.shape != (1, 1024) or scalar.dtype != np.float32 or not np.isfinite(scalar).all() or scalar.any():
            raise ValueError("Only the unchanged neutral inherited scalar projection may be retained")
    leaf = nnx.Param(jnp.zeros((spec.dimension, 1024), dtype=jnp.float32)).to_state()
    return dict(parameters, target=nnx.State.merge(target, nnx.State({spec.projection_key: leaf})))


def conditioned_policy(graph, shared, target, frozen, condition, spec, *, domain="target"):
    from flax import nnx

    if domain != "target" or any(key in target for key in PROJECTION_KEYS.values() if key != spec.projection_key):
        raise ValueError("One condition kind and the original Go2 domain are required")
    if condition.ndim != 2 or condition.shape[1] != spec.dimension:
        raise ValueError("Wrong condition validity/feature dimension")
    separated, original = target.split(lambda path, _: path[0] in (NEUTRAL_SCALAR_KEY, spec.projection_key), ...)
    projection = separated[spec.projection_key].value
    if projection.shape != (spec.dimension, 1024):
        raise ValueError("The registered condition projection shape changed")
    policy = nnx.merge(graph, shared, original, frozen)
    return Go2PhysicalCondition(policy, condition, projection, domain=domain)


def target_flow_loss(graph, spec):
    import jax
    import jax.numpy as jnp
    from go2arx5_vla.sla_adapter.batch_v2 import error32

    def loss(active, frozen, observation, actions, noise, tau, support, condition):
        actions = jnp.where(support[..., None], actions, 0.)
        with jax.default_matmul_precision("highest"):
            policy = conditioned_policy(graph, active["shared"], active["private"], frozen, condition, spec)
            error = error32(policy, observation, actions, noise, tau)
        valid = jnp.where(support[..., None], error, 0.)
        return jnp.mean(jnp.sum(valid, axis=(-2, -1)) / (32*jnp.sum(support, axis=-1)))

    return jax.jit(jax.value_and_grad(loss))


def deployment_h40(graph, shared, target, frozen, observation, noise, condition, rng, spec):
    policy = conditioned_policy(graph, shared, target, frozen, condition, spec)
    return policy.sample_actions(rng, observation, num_steps=10, noise=noise)


def auxiliary_h40(graph, fields, spec, *, rematerialize=True):
    """Use the same suffix hook inside the original cached 10-step aux solver."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def sample(active, frozen, observation, noise, condition):
        with jax.default_matmul_precision("highest"):
            policy = conditioned_policy(graph, active["shared"], active["private"], frozen, condition, spec)
            prefix = fields["prefix_field"](policy, observation)

            def step(carry, _):
                value, tau = carry
                field = fields["cache_field"](policy, *prefix, value, tau)
                return (value + (-1./10)*field, tau + (-1./10)), None

            body = jax.checkpoint(step, prevent_cse=False) if rematerialize else step
            (value, _), _ = jax.lax.scan(body, (noise, jnp.asarray(1., jnp.float32)), xs=None, length=10)
            return value

    return sample


def target_auxiliary(graph, quantiles, spec):
    import jax
    import jax.numpy as jnp
    from go2arx5_vla.sla_adapter import batch_v2, dense_g7_v6
    from go2arx5_vla.sla_adapter.grasp_supervision_d5 import width_losses
    from openpi.models import pi0
    from scripts.sla.mfree_c20_vectorfield_v3 import extracted_fields

    fields, _ = extracted_fields(batch_v2, pi0)
    sample = auxiliary_h40(graph, fields, spec)
    lo, hi = (jnp.asarray(getattr(quantiles, key), jnp.float32) for key in ("q01", "q99"))

    def loss(active, frozen, observation, noise, previous_width, label_width, condition):
        prediction = sample(active, frozen, observation, noise, condition)
        g7, _ = dense_g7_v6.full_objective(prediction, lo, hi, previous_width, xp=jnp, sigmoid=jax.nn.sigmoid)
        latent = .5*(prediction[..., 6]+1)*(hi[6]-lo[6]+1e-6)+lo[6]
        physical_width = .002+.040*jax.nn.sigmoid(latent)
        width, _ = width_losses(physical_width, label_width, previous_width, xp=jnp)
        return g7+width

    return jax.jit(jax.value_and_grad(loss))
