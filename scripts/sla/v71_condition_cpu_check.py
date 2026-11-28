"""Synthetic CPU-only contract checks; never qualifies the real SLA model."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from v71_condition_input import A2_UNITS, S2_UNITS, ConditionSpec, encode, public_neutral, tracking_residual_from_world
from v71_condition_model_paths import Go2PhysicalCondition, condition_tokens


def run(jax_cpu=False):
    a2 = ConditionSpec("A2", (.05, .05, .05, .1, .1, .1), (0.,)*6, "a"*64)
    s2 = ConditionSpec("S2", (.1, .1, .1, .2, .2, .2, .044), (0.,)*7, "b"*64)
    n = 3
    evidence = dict(query_tick=np.array([100, 200, 300]), observation_tick=np.array([100, 200, 300]),
        episode=np.array(["one", "two", "three"]), source_episode=np.array(["one", "two", "three"]),
        frame=np.array(["one-mount", "two-mount", "three-mount"]), source_frame=np.array(["one-mount", "two-mount", "three-mount"]),
        reference_tick=np.array([100, 200, 300]), reference_observed_tick=np.array([100, 200, 300]),
        reference_bound_start_tick=np.array([75, 175, 275]), consumed_start_tick=np.array([75, 175, 275]),
        consumed_end_tick=np.array([100, 200, 300]), exact_receiver_knot=np.ones(n, dtype=bool),
        full_consumption=np.ones(n, dtype=bool), accepted_wire_sha256=np.array(["c"*64]*n), consumed_wire_sha256=np.array(["c"*64]*n))
    values = np.array([[.01, -.02, .03, .01, .02, .03], [.02, .03, -.01, .02, .03, .01], [0., 0., 0., 0., 0., 0.]])
    valid, kept = np.ones(n, dtype=bool), np.array([True, False, True])
    checks = []

    def passed(name, predicate):
        if not predicate:
            raise AssertionError(name)
        checks.append(name)

    def rejected(name, function):
        try:
            function()
        except (ValueError, KeyError):
            checks.append(name)
        else:
            raise AssertionError("Expected rejection: "+name)

    condition = encode(values, evidence, valid, kept, a2, units=A2_UNITS, treatment=True)
    neutral = encode(values, evidence, valid, kept, a2, units=A2_UNITS, treatment=False)
    passed("A2_dimension_six_plus_valid", condition.shape == (3, 7))
    passed("neutral_Control_all_zero", not neutral.any())
    passed("shared_state_dropout_masks_features_and_validity", not condition[1].any())
    passed("valid_zero_residual_differs_from_absent", condition[2, -1] == 1 and not condition[2, :-1].any())
    measured = np.c_[values, [.010, .020, .030]]
    continuous = encode(measured, evidence, valid, kept, s2, units=S2_UNITS, treatment=True)
    passed("S2_dimension_seven_plus_valid", continuous.shape == (3, 8))
    passed("A2_S2_have_separate_identity_keys", a2.projection_key != s2.projection_key and a2.sha256 != s2.sha256)
    span = measured.copy(); span[0, 1] = -.075277; span[2, 1] = -.066016
    unclipped = encode(span, evidence, valid, np.ones(3, dtype=bool), s2, units=S2_UNITS, treatment=True)
    passed("synthetic_9mm_same_token_example_remains_distinct", unclipped[0, 1] != unclipped[2, 1])
    large = values.copy(); large[0, 0] = 2.
    passed("fixed_scale_is_unclipped", encode(large, evidence, valid, kept, a2, units=A2_UNITS, treatment=True)[0, 0] == 40.)
    invalid = values.copy(); invalid[1] = np.nan
    passed("explicit_missing_row_is_zero", not encode(invalid, evidence, np.array([True, False, True]), kept,
        a2, units=A2_UNITS, treatment=True)[1].any())
    rejected("nonfinite_available_feature_rejected", lambda: encode(invalid, evidence, valid, kept, a2, units=A2_UNITS, treatment=False))
    rejected("wrong_units_rejected", lambda: encode(values, evidence, valid, kept, a2, units=("mm",)*6, treatment=True))
    rejected("public_source_cannot_use_Go2_branch", lambda: encode(values, evidence, valid, kept, a2, units=A2_UNITS, treatment=True, domain="robodojo"))
    passed("public_neutral_bookkeeping_has_no_condition", not public_neutral(3, a2, domain="libero").any())
    rejected("bad_physical_scale_rejected", lambda: ConditionSpec("A2", (0.,)*6, (0.,)*6, "a"*64))
    rejected("mutable_physical_scale_rejected", lambda: ConditionSpec("A2", [.05]*6, (0.,)*6, "a"*64))
    fraction = measured.copy(); fraction[0, 6] = .5
    rejected("S2_fraction_misdeclared_as_metres_rejected", lambda: encode(fraction, evidence, valid, kept, s2, units=S2_UNITS, treatment=True))
    for name, key, value in [
        ("cross_episode", "source_episode", "wrong"), ("cross_frame", "source_frame", "wrong"),
        ("future_observation", "observation_tick", 101), ("stale_observation", "observation_tick", 99),
        ("future_reference", "reference_tick", 101), ("stale_reference", "reference_tick", 99),
        ("future_receiver_observation", "reference_observed_tick", 101),
        ("future_bound_start", "reference_bound_start_tick", 101),
        ("partial_consumption", "full_consumption", False), ("inexact_knot", "exact_receiver_knot", False),
        ("wrong_preceding_interval", "consumed_start_tick", 76),
        ("wrong_consumed_wire", "consumed_wire_sha256", "d"*64),
    ]:
        bad = copy.deepcopy(evidence); bad[key][0] = value
        rejected(name+"_rejected_even_in_Control", lambda bad=bad: encode(values, bad, valid, kept, a2, units=A2_UNITS, treatment=False))
    transforms = np.tile(np.eye(4), (3, 1, 1)); ref = transforms.copy()
    ref[:, 0, 3] = .009
    residual = tracking_residual_from_world(ref, transforms, transforms)
    passed("rigid_identity_frame_residual_is_9mm", np.allclose(residual[:, 0], .009, rtol=0., atol=1e-15) and not residual[:, 1:].any())
    bad = transforms.copy(); bad[0, 0, 0] = 2.
    rejected("nonrigid_frame_rejected", lambda: tracking_residual_from_world(ref, transforms, bad))
    tokens = np.arange(3*40*16, dtype=np.float32).reshape(3, 40, 16)/100
    zero = np.zeros((7, 16), dtype=np.float32)
    passed("zero_projection_preserves_all_token_values", np.array_equal(condition_tokens(tokens, condition, zero, xp=np), tokens))
    injected = np.full((7, 16), .125, dtype=np.float32)
    changed = condition_tokens(tokens, condition, injected, xp=np)
    passed("nonzero_injection_changes_visible_and_preserves_dropped", not np.array_equal(changed[0], tokens[0]) and np.array_equal(changed[1], tokens[1]))
    passed("constant_valid_feature_is_not_a_learned_bias", np.array_equal(condition_tokens(tokens, neutral, injected, xp=np), tokens))
    class Policy:
        pi05, action_horizon, action_dim = True, 40, 32
    rejected("public_domain_model_wrapper_rejected", lambda: Go2PhysicalCondition(Policy(), condition, zero, domain="libero"))
    with tempfile.TemporaryDirectory(prefix="v71-condition-synthetic-") as folder:
        path = Path(folder)/"projection.npz"
        np.savez(path, projection=zero, spec_sha256=np.asarray(a2.sha256))
        with np.load(path, allow_pickle=False) as restored:
            passed("synthetic_projection_roundtrip_not_model_checkpoint", np.array_equal(restored["projection"], zero)
                and str(restored["spec_sha256"]) == a2.sha256)
    jax_report = dict(executed=False, reason="Optional CPU derivative fixture was not requested")
    if jax_cpu:
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            raise ValueError("Set JAX_PLATFORMS=cpu explicitly before this synthetic derivative fixture")
        import jax
        import jax.numpy as jnp
        if jax.default_backend() != "cpu":
            raise ValueError("This fixture must never run on an accelerator")
        c, t = jnp.asarray(condition), jnp.asarray(tokens)
        objective = lambda p: jnp.mean((condition_tokens(t, c, p, xp=jnp)-(t+1))**2)
        gradient = np.asarray(jax.grad(objective)(jnp.asarray(zero)))
        passed("synthetic_projection_gradient_finite_nonzero", np.isfinite(gradient).all() and np.linalg.norm(gradient) > 0)
        passed("synthetic_translation_and_rotation_features_have_gradient", (np.linalg.norm(gradient[:3], axis=1) > 0).all()
            and (np.linalg.norm(gradient[3:6], axis=1) > 0).all())
        jax_report = dict(executed=True, backend="cpu", gradient_norm=float(np.linalg.norm(gradient)), optimizer_updates=0,
            scope="TOY_TOKEN_PROJECTION_NOT_REAL_FM_DEPLOYMENT_AUX_MODEL")
    return dict(status="SYNTHETIC_CPU_CONDITION_CONTRACT_PASS", checks=checks, number_of_checks=len(checks),
        A2_fixture_spec=a2.record(), S2_fixture_spec=s2.record(), fixture_scales_are_not_registered_real_TRAIN_scales=True,
        jax_cpu=jax_report, unchanged_original_modules=True, actual_reader_integration=False,
        real_model_three_path_qualification=False, real_model_forwards=0, optimizer_updates=0, physics_integrations=0,
        native_admission=False, code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(__file__).with_name("v71_condition_input.py"), Path(__file__).with_name("v71_condition_model_paths.py"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jax-cpu", action="store_true")
    args = parser.parse_args()
    value = run(args.jax_cpu)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write("\n")
    print(args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())
