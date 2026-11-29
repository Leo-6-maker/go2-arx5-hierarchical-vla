"""CPU contract for a fresh Go2 vector-field residual beside fully frozen R4.

This is not a connected SLA model, optimizer, sampler, or safety controller.
The intended real hook is the *current* R4 action-token feature tensor before
its unchanged output head.  All R4 weights stay fixed, but the real autodiff
implementation must retain the base function's Jacobian with respect to x_t:
features/base outputs must not be detached or cached across denoising steps.

The adapter returns a normalized FM velocity correction, not an action-space
offset.  Its 25 padding channels are exactly zero.  Composition preserves the
base velocity's padding channels: an FM padding-channel velocity need not be
zero while denoising, and forcibly zeroing it would change the parent function.
"""

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import numpy as np


SCHEMA = "SLA_V8_R4_FRESH_VECTOR_FIELD_RESIDUAL_CPU_CONTRACT_V1"
PARAMETER_NAMESPACE = "residual_adapter"
FROZEN_PARTITIONS = ("shared_expert", "domain_io", "vlm", "vlm_lora")
PARAMETER_NAMES = frozenset(("input_weight", "input_bias", "output_weight", "output_bias"))
PATHS = frozenset(("FM", "DEPLOYMENT", "AUXILIARY"))
PUBLIC_DOMAINS = frozenset(("robodojo", "libero", "ville"))
ALLOWED_FEATURE_SOURCES = frozenset(("rgb", "language", "original_state_tokens", "current_noisy_actions", "current_fm_time"))
REQUIRED_CHECKPOINT_STEPS = (25, 50, 100, 250)
R4_PROVIDER_MANIFEST_SHA256 = "e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e"


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(x in "0123456789abcdef" for x in value)


@dataclass(frozen=True)
class ParentIdentity:
    model: str
    manifest_sha256: str

    def __post_init__(self):
        # This checks only the required identity string. A real loader must
        # separately pin the manifest bytes and every declared parent payload;
        # the constructor is not model custody or a GPU qualification receipt.
        if (self.model != "R4-200" or not _sha(self.manifest_sha256)
                or self.manifest_sha256 != R4_PROVIDER_MANIFEST_SHA256):
            raise ValueError("V8 requires the protected R4-200 provider manifest, not a relabeled later endpoint")


@dataclass(frozen=True)
class AdapterSpec:
    feature_dim: int = 1024
    bottleneck: int = 64
    horizon: int = 40
    action_dim: int = 32
    active_channels: int = 7
    executed_prefix: int = 10
    branch_dropout_rate: float = 0.

    def __post_init__(self):
        if not (type(self.feature_dim) is int and type(self.bottleneck) is int
                and self.feature_dim > 0 and self.bottleneck > 0
                and (self.horizon, self.action_dim, self.active_channels, self.executed_prefix) == (40, 32, 7, 10)
                and np.isfinite(self.branch_dropout_rate) and 0 <= self.branch_dropout_rate < 1):
            raise ValueError("Keep the Go2 H40/P10 and 7-of-32 action contract")

    @property
    def shapes(self):
        return dict(input_weight=(self.feature_dim, self.bottleneck), input_bias=(self.bottleneck,),
                    output_weight=(self.bottleneck, 7), output_bias=(7,))

    @property
    def parameter_count(self):
        return sum(int(np.prod(shape)) for shape in self.shapes.values())

    def record(self):
        return dict(feature_dim=self.feature_dim, bottleneck=self.bottleneck, horizon=40, action_dim=32,
            active_channels=7, executed_prefix=10, activation="tanh", dtype="float32",
            branch_dropout_rate=float(self.branch_dropout_rate), parameter_count=self.parameter_count,
            residual_space="ORIGINAL_NORMALIZED_FM_VECTOR_FIELD", direct_action_offset=False,
            input_features="R4_CURRENT_ACTION_TOKENS_BEFORE_UNCHANGED_OUTPUT_HEAD",
            additional_A2_C1_C2_S2_inputs=False)


def validate_parameters(parameters, spec):
    if not isinstance(parameters, Mapping) or set(parameters) != PARAMETER_NAMES:
        raise ValueError("Only the fresh adapter's four leaves may be trainable")
    for name, shape in spec.shapes.items():
        a = np.asarray(parameters[name])
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Adapter leaf shape, dtype, or finite-value contract changed: "+name)


def parameter_fingerprint(parameters):
    h = hashlib.sha256()
    for key in sorted(parameters):
        a = np.ascontiguousarray(parameters[key])
        h.update(key.encode()); h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def fresh_parameters(spec, *, seed):
    """Fresh CPU initialization; a real model engine must pin/verify its mapping."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use one explicit fresh adapter initialization seed")
    rng = np.random.default_rng(seed)
    parameters = dict(
        input_weight=(rng.standard_normal(spec.shapes["input_weight"])/np.sqrt(spec.feature_dim)).astype(np.float32),
        input_bias=np.zeros(spec.shapes["input_bias"], np.float32),
        output_weight=np.zeros(spec.shapes["output_weight"], np.float32),
        output_bias=np.zeros(spec.shapes["output_bias"], np.float32))
    validate_parameters(parameters, spec)
    return parameters


def fresh_training_contract(parent, spec, parameters, *, initialization_seed, optimizer):
    """Validate initialization provenance without creating or running an optimizer.

    `optimizer` describes a proposed fresh Adam/AdamW instance, not a receipt
    that such an instance has been initialized, restored, or qualified.
    """
    if not isinstance(parent, ParentIdentity) or not isinstance(spec, AdapterSpec):
        raise ValueError("Pin the parent identity and adapter architecture first")
    validate_parameters(parameters, spec)
    expected = fresh_parameters(spec, seed=initialization_seed)
    if parameter_fingerprint(expected) != parameter_fingerprint(parameters):
        raise ValueError("Do not inherit an adapter or training state from an earlier model")
    required = dict(algorithm=optimizer.get("algorithm"), initial_count=0, restore_source=None,
                    parameter_namespace=PARAMETER_NAMESPACE, includes_base_state=False)
    if optimizer.get("algorithm") not in ("Adam", "AdamW") or dict(optimizer) != required:
        raise ValueError("A separate fresh Adam state for adapter leaves only is required")
    return dict(schema=SCHEMA, parent_model=parent.model, parent_manifest_sha256=parent.manifest_sha256,
        frozen_parent_partitions=list(FROZEN_PARTITIONS), trainable_namespace=PARAMETER_NAMESPACE,
        adapter=spec.record(), adapter_initialization_seed=initialization_seed,
        initial_adapter_parameters_sha256=parameter_fingerprint(parameters), proposed_optimizer=required,
        base_weight_decay_and_Adam_updates=False, keep_base_input_Jacobian=True,
        detach_base_outputs_or_current_action_features=False, recompute_base_for_each_current_x_t=True,
        checkpoint_steps=list(REQUIRED_CHECKPOINT_STEPS), initial_step=0,
        downstream_required="ORIGINAL_COMPLETE_H40_L1_G7_40MM_S_WBC_AND_ALL_SAFETY_GATES",
        CPU_contract_only=True, real_FM_deployment_aux_qualified=False, native_admission=False,
        parent_identity_check="EXPECTED_MANIFEST_STRING_ONLY", real_parent_manifest_readback=False,
        actual_parent_payload_verified=False,
        engineering_allocation=0, formal_allocation=0, optimizer_updates=0)


def validate_trainable_partition(trainable, spec, *, parent_arrays=()):
    if not isinstance(trainable, Mapping) or set(trainable) != {PARAMETER_NAMESPACE}:
        raise ValueError("R4 Shared Expert, Domain IO, VLM and LoRA cannot enter V8 Adam")
    validate_parameters(trainable[PARAMETER_NAMESPACE], spec)
    for parent in parent_arrays:
        for leaf in trainable[PARAMETER_NAMESPACE].values():
            if np.shares_memory(np.asarray(parent), np.asarray(leaf)):
                raise ValueError("Adapter parameters alias frozen parent storage")


def validate_gradient_policy(*, freeze_base_parameters, detach_base_input_path):
    if freeze_base_parameters is not True or detach_base_input_path is not False:
        raise ValueError("Freeze base weights, while preserving the base input Jacobian through every FM step")


def _array(value, shape, dtype, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
        raise ValueError("Invalid "+label)
    return a


def residual_vector_field(parameters, base_action_features, valid_h40, spec, *, path, training,
                          dropout_keep=None, domain="target", feature_sources=ALLOWED_FEATURE_SOURCES):
    """Return only the adapter's 32D velocity correction, with zero padding.

    The default first experiment has branch dropout zero. A nonzero registered
    rate needs an explicit logical-slot mask; this function draws no RNG and
    does not change the original model's state dropout or observation tokens.
    """
    if domain != "target" or path not in PATHS or type(training) is not bool:
        raise ValueError("Only the declared Go2 vector-field path uses this adapter")
    if not frozenset(feature_sources).issubset(ALLOWED_FEATURE_SOURCES):
        raise ValueError("No privileged, projected-goal or new control-state features in the base Adapter experiment")
    validate_parameters(parameters, spec)
    features = np.asarray(base_action_features)
    if features.ndim != 3 or not len(features):
        raise ValueError("Expected a nonempty current R4 action-token feature batch")
    batch = len(features)
    features = _array(features, (batch, 40, spec.feature_dim), np.dtype(np.float32), "current R4 action features")
    valid = _array(valid_h40, (batch, 40), np.dtype(bool), "original H40 support mask")
    if not valid[:, :10].all() or path in ("DEPLOYMENT", "AUXILIARY") and not valid.all():
        raise ValueError("Keep actual P10 support and complete deployment/aux H40")
    if path == "DEPLOYMENT" and training:
        raise ValueError("Deployment cannot activate training dropout")
    if dropout_keep is None:
        if training and spec.branch_dropout_rate:
            raise ValueError("A registered dropout branch requires an explicit paired logical-slot mask")
        keep = np.ones(batch, bool)
    else:
        keep = _array(dropout_keep, (batch,), np.dtype(bool), "adapter dropout logical-slot mask")
    if (not training or spec.branch_dropout_rate == 0) and not keep.all():
        raise ValueError("Do not silently add dropout to inference or the zero-dropout base experiment")
    with np.errstate(over="ignore", invalid="ignore"):
        preactivation = features @ parameters["input_weight"] + parameters["input_bias"]
        hidden = np.tanh(preactivation)
        active = hidden @ parameters["output_weight"] + parameters["output_bias"]
    if not np.isfinite(preactivation).all() or not np.isfinite(active).all():
        raise ValueError("Nonfinite Adapter activation; do not sanitize with clipping or a safety bypass")
    visible = valid & keep[:, None]
    if training and spec.branch_dropout_rate:
        active = active / np.float32(1-spec.branch_dropout_rate)
    result = np.zeros((batch, 40, 32), np.float32)
    result[..., :7] = np.where(visible[..., None], active, np.float32(0))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Adapter vector field")
    return result


def compose_vector_field(parent_velocity, residual, spec):
    """Preserve the original field wherever the residual has no active change."""
    base = np.asarray(parent_velocity)
    if base.ndim != 3 or not len(base):
        raise ValueError("Expected the current base normalized FM velocity")
    base = _array(base, (len(base), 40, 32), np.dtype(np.float32), "base FM velocity")
    delta = _array(residual, base.shape, np.dtype(np.float32), "residual FM velocity")
    if np.count_nonzero(delta[..., 7:]):
        raise ValueError("The Adapter cannot change the 25 padded FM channels")
    result = base.copy()
    changed = np.any(delta[..., :7] != 0, axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        result[..., :7][changed] = base[..., :7][changed] + delta[..., :7][changed]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite composed field")
    # No action offset, goal projection, fixed height compensation, width clamp,
    # chunk truncation or accepted-reference mutation is performed here.
    return result


def public_passthrough(parent_velocity, *, domain):
    if domain not in PUBLIC_DOMAINS:
        raise ValueError("Use the explicit target branch for Go2")
    base = np.asarray(parent_velocity)
    if base.ndim != 3 or base.shape[-1] != 32 or base.dtype != np.float32 or not np.isfinite(base).all():
        raise ValueError("Invalid original public-domain field")
    return base.copy()


def save_cpu_adapter(path, parent, spec, parameters):
    """Adapter-only CPU round trip; not a complete resumable training checkpoint."""
    validate_parameters(parameters, spec)
    metadata = dict(schema=SCHEMA, parent_model=parent.model, parent_manifest_sha256=parent.manifest_sha256,
                    spec=spec.record(), adapter_sha256=parameter_fingerprint(parameters),
                    full_training_state=False, Adam_state_present=False, native_admission=False)
    with path.open("xb") as stream:
        np.savez(stream, metadata=np.asarray(json.dumps(metadata, sort_keys=True)), **parameters)
    return metadata


def load_cpu_adapter(path, parent, spec):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != PARAMETER_NAMES | {"metadata"}:
            raise ValueError("Unknown inherited state in Adapter-only file")
        metadata = json.loads(str(archive["metadata"]))
        parameters = {k: archive[k].copy() for k in PARAMETER_NAMES}
    validate_parameters(parameters, spec)
    if not (metadata["schema"] == SCHEMA and metadata["parent_model"] == parent.model
            and metadata["parent_manifest_sha256"] == parent.manifest_sha256 and metadata["spec"] == spec.record()
            and metadata["adapter_sha256"] == parameter_fingerprint(parameters)
            and not metadata["full_training_state"] and not metadata["Adam_state_present"]):
        raise ValueError("Adapter parent/architecture/content identity mismatch")
    return parameters, metadata
