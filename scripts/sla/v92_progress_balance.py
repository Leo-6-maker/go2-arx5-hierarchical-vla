"""Engineering-only global aux-gradient cap; original sampler and FM unchanged."""
TARGET_RATIO = .25


def tree_dot(a, b):
    import jax
    import jax.numpy as jnp
    return sum(jnp.vdot(x.astype(jnp.float32), y.astype(jnp.float32))
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def combine(fm, auxiliary):
    import jax
    import jax.numpy as jnp
    nf = jnp.sqrt(tree_dot(fm, fm))
    na = jnp.sqrt(tree_dot(auxiliary, auxiliary))
    dot = tree_dot(fm, auxiliary)
    coefficient = jax.lax.stop_gradient(jnp.minimum(1., TARGET_RATIO * nf / jnp.maximum(na, 1e-30)))
    combined = jax.tree.map(lambda x, y: x + coefficient * y, fm, auxiliary)
    return combined, dict(
        FM_norm=nf, auxiliary_norm=na, auxiliary_coefficient=coefficient,
        weighted_aux_FM_ratio=coefficient * na / jnp.maximum(nf, 1e-30),
        raw_aux_FM_cosine=dot / jnp.maximum(nf * na, 1e-30),
        combined_dot_FM=tree_dot(combined, fm))


def make_update(graph, tx, quantiles):
    import jax
    import jax.numpy as jnp
    import optax
    from v92_perf_kernels import make_gradient
    from v92_progress import make_aux_gradient
    from v9_math import clip_global
    fmgrad = make_gradient(graph, 64)
    auxgrad = make_aux_gradient(graph, quantiles)

    def update(parameters, frozen, optimizer, ema, inputs):
        fm, fm_loss = fmgrad(parameters, frozen, inputs['fm'])
        auxiliary, progress, detail = auxgrad(parameters, frozen, inputs['aux'])
        gradient, balance = combine(fm, auxiliary)
        gradient, norm, multiplier = clip_global(gradient, 1.)
        groups = {k: jnp.sqrt(tree_dot(v, v)) for k, v in gradient.items()}
        updates, optimizer = tx.update(gradient, optimizer, parameters)
        new = optax.apply_updates(parameters, updates)
        # Report the actual rounded parameter change, not only proposed Adam updates.
        delta = jax.tree.map(lambda a, b: a - b, new, parameters)
        projections = dict(actual_parameter_delta_FM_dot=tree_dot(delta, fm),
                           actual_parameter_delta_aux_dot=tree_dot(delta, auxiliary),
                           actual_parameter_delta_norm=jnp.sqrt(tree_dot(delta, delta)))
        ema = jax.tree.map(lambda a, b: .999 * a + .001 * b, ema, new)
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))
                                   for x in jax.tree.leaves((new, optimizer, ema, gradient,
                                                           fm_loss, progress, detail, balance, projections))]))
        return new, optimizer, ema, dict(
            loss=fm_loss + balance['auxiliary_coefficient'] * progress,
            FM=fm_loss, progress=progress, auxiliary=detail, **balance, **projections,
            gradient_norm=norm, clip_multiplier=multiplier,
            group_gradient_norms=groups, all_finite=finite)

    return jax.jit(update, donate_argnums=(0, 2, 3))
