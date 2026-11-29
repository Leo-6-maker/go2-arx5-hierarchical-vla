"""Synthetic NumPy checks only; no SLA model, GPU, Adam update or simulation."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from v8_residual_adapter import (AdapterSpec, ParentIdentity, R4_PROVIDER_MANIFEST_SHA256, compose_vector_field, fresh_parameters,
    fresh_training_contract, load_cpu_adapter, parameter_fingerprint, public_passthrough,
    residual_vector_field, save_cpu_adapter, validate_gradient_policy, validate_trainable_partition)


def run():
    checks = []

    def passed(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def rejected(name, callback):
        try:
            callback()
        except (ValueError, KeyError, TypeError):
            checks.append(name)
        else:
            raise AssertionError("Expected rejection: "+name)

    spec = AdapterSpec(feature_dim=16, bottleneck=8)
    # Required real identity string only: no real R4 manifest/weight bytes are
    # read by this synthetic NumPy fixture.
    parent = ParentIdentity("R4-200", R4_PROVIDER_MANIFEST_SHA256)
    parameters = fresh_parameters(spec, seed=529800)
    optimizer = dict(algorithm="AdamW", initial_count=0, restore_source=None,
                     parameter_namespace="residual_adapter", includes_base_state=False)
    contract = fresh_training_contract(parent, spec, parameters, initialization_seed=529800, optimizer=optimizer)
    passed("full_R4_partition_freeze_declared", contract["frozen_parent_partitions"] == ["shared_expert", "domain_io", "vlm", "vlm_lora"])
    passed("parent_pinned_to_protected_R4_manifest_string", contract["parent_manifest_sha256"] == R4_PROVIDER_MANIFEST_SHA256
        and not contract["real_parent_manifest_readback"] and not contract["actual_parent_payload_verified"])
    passed("checkpoint_schedule_25_50_100_250", contract["checkpoint_steps"] == [25, 50, 100, 250])
    passed("no_new_training_allocation_or_native_admission", contract["engineering_allocation"] == contract["formal_allocation"] == 0 and not contract["native_admission"])
    passed("default_real_width_is_small", AdapterSpec().parameter_count == 66055)
    default_spec = AdapterSpec()
    default_parameters = fresh_parameters(default_spec, seed=529800)
    default_features = np.zeros((1, 40, 1024), np.float32)
    default_field = np.arange(40*32, dtype=np.float32).reshape(1, 40, 32)/np.float32(100)
    default_residual = residual_vector_field(default_parameters, default_features, np.ones((1, 40), bool),
        default_spec, path="FM", training=True)
    passed("default_1024_by_64_adapter_shape_and_step0_identity", default_residual.shape == (1, 40, 32)
        and compose_vector_field(default_field, default_residual, default_spec).tobytes() == default_field.tobytes())
    passed("fresh_initialization_reproducible", parameter_fingerprint(parameters) == parameter_fingerprint(fresh_parameters(spec, seed=529800)))
    passed("fresh_hidden_initialization_changes_with_seed", parameter_fingerprint(parameters) != parameter_fingerprint(fresh_parameters(spec, seed=529801)))
    passed("final_output_initialized_exact_zero", not parameters["output_weight"].any() and not parameters["output_bias"].any())
    rng = np.random.default_rng(8)
    features = rng.standard_normal((3, 40, 16)).astype(np.float32)
    base = rng.standard_normal((3, 40, 32)).astype(np.float32)
    base[0, 0, 0] = np.float32(-0.)
    full = np.ones((3, 40), bool)
    for path in ("FM", "DEPLOYMENT", "AUXILIARY"):
        delta = residual_vector_field(parameters, features, full, spec, path=path, training=path != "DEPLOYMENT")
        result = compose_vector_field(base, delta, spec)
        passed("synthetic_"+path+"_step0_bytes_equal", result.tobytes() == base.tobytes())
        passed("synthetic_"+path+"_padding_residual_zero", not delta[..., 7:].any())
    partial = full.copy(); partial[:, 33:] = False
    modified = {k: v.copy() for k, v in parameters.items()}
    modified["output_weight"][:] = np.float32(.03)
    modified["output_bias"][:] = np.arange(7, dtype=np.float32)*np.float32(.01)
    delta = residual_vector_field(modified, features, partial, spec, path="FM", training=True)
    result = compose_vector_field(base, delta, spec)
    passed("only_real_seven_FM_channels_receive_delta", delta[..., :7].any() and not delta[..., 7:].any())
    passed("all_25_parent_padding_velocity_channels_preserved", result[..., 7:].tobytes() == base[..., 7:].tobytes())
    passed("invalid_tail_leaves_parent_function_unchanged", result[:, 33:].tobytes() == base[:, 33:].tobytes())
    passed("input_parent_velocity_not_mutated", base[0, 0, 0].tobytes() == np.float32(-0.).tobytes())
    passed("residual_is_velocity_not_ignored", not np.array_equal(result[..., :7], base[..., :7]))
    rejected("partial_deployment_H40_rejected", lambda: residual_vector_field(parameters, features, partial, spec, path="DEPLOYMENT", training=False))
    rejected("partial_auxiliary_H40_rejected", lambda: residual_vector_field(parameters, features, partial, spec, path="AUXILIARY", training=True))
    short = full.copy(); short[0, 0] = False
    rejected("missing_actual_P10_support_rejected", lambda: residual_vector_field(parameters, features, short, spec, path="FM", training=True))
    rejected("post_action_offset_path_rejected", lambda: residual_vector_field(parameters, features, full, spec, path="POST_ACTION", training=False))
    bad = delta.copy(); bad[0, 0, 31] = 1
    rejected("padding_intervention_rejected", lambda: compose_vector_field(base, bad, spec))
    rejected("new_privileged_feature_rejected", lambda: residual_vector_field(parameters, features, full, spec, path="FM", training=True, feature_sources=("rgb", "object_ground_truth")))
    rejected("A2_not_silently_added", lambda: residual_vector_field(parameters, features, full, spec, path="FM", training=True, feature_sources=("accepted_reference_residual",)))
    rejected("wrong_horizon_rejected", lambda: AdapterSpec(horizon=50))
    rejected("public_domain_adapter_call_rejected", lambda: residual_vector_field(parameters, features, full, spec, path="FM", training=True, domain="robodojo"))
    for domain, horizon in (("robodojo", 50), ("libero", 10), ("ville", 40)):
        public = rng.standard_normal((2, horizon, 32)).astype(np.float32)
        passed(domain+"_bypasses_adapter_exactly", public_passthrough(public, domain=domain).tobytes() == public.tobytes())
    keep = np.array([True, False, True])
    rejected("undeclared_dropout_rejected", lambda: residual_vector_field(modified, features, full, spec, path="FM", training=True, dropout_keep=keep))
    dropout_spec = AdapterSpec(feature_dim=16, bottleneck=8, branch_dropout_rate=.25)
    dropped = residual_vector_field(modified, features, full, dropout_spec, path="FM", training=True, dropout_keep=keep)
    passed("registered_logical_dropout_masks_entire_residual", not dropped[1].any() and dropped[0].any())
    passed("same_explicit_dropout_mask_repeats_exactly", np.array_equal(dropped, residual_vector_field(modified, features, full, dropout_spec, path="FM", training=True, dropout_keep=keep)))
    rejected("training_dropout_without_explicit_mask_rejected", lambda: residual_vector_field(modified, features, full, dropout_spec, path="FM", training=True))
    rejected("inference_dropout_rejected", lambda: residual_vector_field(modified, features, full, dropout_spec, path="DEPLOYMENT", training=False, dropout_keep=keep))
    invalid_features = features.copy(); invalid_features[0, 0, 0] = np.nan
    rejected("nonfinite_features_not_hidden_by_zero_output", lambda: residual_vector_field(parameters, invalid_features, full, spec, path="FM", training=True))
    validate_trainable_partition({"residual_adapter": parameters}, spec, parent_arrays=(base,))
    rejected("base_IO_not_allowed_in_trainable_scope", lambda: validate_trainable_partition({"residual_adapter": parameters, "domain_io": {}}, spec))
    rejected("parent_storage_alias_rejected", lambda: validate_trainable_partition({"residual_adapter": parameters}, spec, parent_arrays=(parameters["input_weight"],)))
    rejected("V65_parent_rejected", lambda: ParentIdentity("V65-3000", "a"*64))
    rejected("FE_parent_rejected", lambda: ParentIdentity("FROZEN_EXPERT5000", "a"*64))
    rejected("wrong_valid_SHA_cannot_be_relabeled_R4", lambda: ParentIdentity("R4-200", "b"*64))
    rejected("inherited_adapter_parameters_rejected_at_fresh_start", lambda: fresh_training_contract(parent, spec, modified, initialization_seed=529800, optimizer=optimizer))
    for name, change in (("old_Adam_count", dict(initial_count=26)), ("old_Adam_restore", dict(restore_source="FE5000")),
                         ("base_Adam_included", dict(includes_base_state=True)), ("wrong_parameter_namespace", dict(parameter_namespace="target"))):
        bad_optimizer = dict(optimizer, **change)
        rejected(name+"_rejected", lambda bad_optimizer=bad_optimizer: fresh_training_contract(parent, spec, parameters, initialization_seed=529800, optimizer=bad_optimizer))
    validate_gradient_policy(freeze_base_parameters=True, detach_base_input_path=False)
    rejected("base_output_detach_rejected", lambda: validate_gradient_policy(freeze_base_parameters=True, detach_base_input_path=True))
    rejected("base_weight_training_rejected", lambda: validate_gradient_policy(freeze_base_parameters=False, detach_base_input_path=False))
    # Pure scalar finite-difference fixture: fixed base coefficient a still
    # contributes its input Jacobian when a residual changes an earlier x_t.
    a, beta, dt, x0 = .7, .13, .1, 1.4
    def two_steps(b):
        x = x0
        for _ in range(2):
            x = x-dt*(a*x+b*x)
        return x
    numerical = (two_steps(beta+1e-6)-two_steps(beta-1e-6))/2e-6
    expected = -2*dt*x0*(1-dt*(a+beta))
    detached_base = -dt*x0*(1-dt*beta)-dt*x0*(1-dt*(a+beta))
    passed("toy_two_step_base_input_chain_rule_retained", abs(numerical-expected)<1e-9)
    passed("toy_detaching_base_input_has_different_gradient", abs(numerical-detached_base)>1e-3)
    parent_before = base.tobytes(); frozen_before = parameter_fingerprint(parameters)
    with TemporaryDirectory(prefix="v8-adapter-cpu-only-") as directory:
        path = Path(directory)/"ADAPTER.npz"
        metadata = save_cpu_adapter(path, parent, spec, modified)
        restored, readback = load_cpu_adapter(path, parent, spec)
        passed("adapter_only_roundtrip_is_exact", parameter_fingerprint(restored) == parameter_fingerprint(modified))
        passed("adapter_file_cannot_claim_full_training_restore", not metadata["full_training_state"] and not readback["Adam_state_present"])
        wrong_parent_path = Path(directory)/"WRONG_PARENT_ADAPTER.npz"
        wrong_metadata = dict(metadata, parent_manifest_sha256="b"*64)
        with wrong_parent_path.open("xb") as stream:
            np.savez(stream, metadata=np.asarray(json.dumps(wrong_metadata, sort_keys=True)), **modified)
        rejected("wrong_frozen_parent_restore_rejected", lambda: load_cpu_adapter(wrong_parent_path, parent, spec))
    passed("all_parent_and_initial_adapter_arrays_unchanged", base.tobytes() == parent_before and parameter_fingerprint(parameters) == frozen_before)
    return dict(status="V8_SYNTHETIC_NUMPY_RESIDUAL_CONTRACT_PASS", checks=checks, number_of_checks=len(checks),
        python=sys.version.split()[0], numpy=np.__version__, tested_feature_dim=16, tested_bottleneck=8,
        proposed_default_parameter_count=AdapterSpec().parameter_count, contract=contract,
        input_Jacobian_check="SCALAR_TWO_STEP_FINITE_DIFFERENCE_NOT_REAL_SLA_AUTODIFF",
        residual_padding_exact_zero=True, base_padding_velocity_preserved=True,
        actual_R4_weights_loaded=False, actual_SLA_paths_integrated=False, real_model_FM_deployment_aux_qualified=False,
        actual_optimizer_initialized=False, optimizer_updates=0, real_SLA_model_forwards=0, GPU_jobs=0, PBS_jobs=0,
        native_integrations=0, native_admission=False,
        files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (Path(__file__), Path(__file__).with_name("v8_residual_adapter.py"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
