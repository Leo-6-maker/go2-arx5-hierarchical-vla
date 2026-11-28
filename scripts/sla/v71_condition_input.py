"""Host-only A2/S2 side inputs; original observation tokens and codecs stay untouched.

These are candidate interfaces, not model or native qualification. Physical scales
must be fixed from TRAIN and bound by a source hash before preparing any batch.
"""

from dataclasses import dataclass
import hashlib
import json

import numpy as np


A2_UNITS = ("m", "m", "m", "rad", "rad", "rad")
S2_UNITS = (*A2_UNITS, "m")
FEATURES = {
    "A2": ("accepted_minus_actual_x", "accepted_minus_actual_y", "accepted_minus_actual_z",
           "accepted_minus_actual_rotvec_x", "accepted_minus_actual_rotvec_y", "accepted_minus_actual_rotvec_z"),
    "S2": ("measured_x", "measured_y", "measured_z", "measured_rotvec_x", "measured_rotvec_y", "measured_rotvec_z",
           "measured_jaw_width"),
}
PROJECTION_KEYS = {"A2": "accepted_tracking_residual_projection", "S2": "continuous_physical_state_projection"}
NEUTRAL_SCALAR_KEY = "previous_executed_gripper_projection"
PUBLIC_DOMAINS = ("robodojo", "libero", "ville")


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class ConditionSpec:
    kind: str
    scale: tuple
    center: tuple
    source_train_sha256: str
    frame_convention: str = "episode_fixed_mount"

    def __post_init__(self):
        if self.kind not in FEATURES or self.frame_convention != "episode_fixed_mount" or not _hash(self.source_train_sha256):
            raise ValueError("An A2/S2 TRAIN-bound fixed-mount specification is required")
        if not isinstance(self.scale, tuple) or not isinstance(self.center, tuple):
            raise ValueError("Keep scale and center immutable tuples")
        n = len(FEATURES[self.kind])
        if len(self.scale) != n or len(self.center) != n:
            raise ValueError("Wrong physical scale dimension")
        scale, center = np.asarray(self.scale, dtype=np.float64), np.asarray(self.center, dtype=np.float64)
        if not np.isfinite(scale).all() or not (scale > 0).all() or not np.isfinite(center).all():
            raise ValueError("Physical scale must be finite and positive")
        if self.kind == "A2" and center.any():
            raise ValueError("A2 zero means zero physical tracking residual")

    @property
    def dimension(self):
        return len(self.scale) + 1

    @property
    def projection_key(self):
        return PROJECTION_KEYS[self.kind]

    @property
    def units(self):
        return A2_UNITS if self.kind == "A2" else S2_UNITS

    def record(self):
        return dict(kind=self.kind, features=[*FEATURES[self.kind], "visible_valid"],
                    units=[*self.units, "boolean"], scale=list(self.scale), center=list(self.center),
                    source_train_sha256=self.source_train_sha256, frame_convention=self.frame_convention,
                    unclipped=True, projection_key=self.projection_key, projection_shape=[self.dimension, 1024],
                    state_tokens_changed=False, action_statistics_changed=False)

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.record(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _vector(value, n, *, category):
    x = np.asarray(value)
    if x.shape != (n,):
        raise ValueError("Side-input metadata must have one entry per logical sample")
    accepted = {"bool": x.dtype == np.bool_, "int": np.issubdtype(x.dtype, np.integer),
                "text": x.dtype.kind in "US"}[category]
    if not accepted:
        raise ValueError("Side-input metadata type changed")
    return x


def _base_evidence(evidence, valid):
    n = len(valid)
    query = _vector(evidence["query_tick"], n, category="int")
    observed = _vector(evidence["observation_tick"], n, category="int")
    episode = _vector(evidence["episode"], n, category="text")
    source = _vector(evidence["source_episode"], n, category="text")
    frame = _vector(evidence["frame"], n, category="text")
    source_frame = _vector(evidence["source_frame"], n, category="text")
    if (query < 0).any() or not ((episode != "") & (frame != "")).all():
        raise ValueError("Missing current episode/frame or invalid query tick")
    if not ((observed[valid] == query[valid]).all() and (source[valid] == episode[valid]).all()
            and (source_frame[valid] == frame[valid]).all()):
        raise ValueError("Stale/future observation or cross-episode/frame context")
    return query


def _tracking_evidence(evidence, valid):
    n = len(valid)
    query = _base_evidence(evidence, valid)
    values = {key: _vector(evidence[key], n, category="int") for key in
              ("reference_tick", "reference_observed_tick", "reference_bound_start_tick", "consumed_start_tick", "consumed_end_tick")}
    exact = _vector(evidence["exact_receiver_knot"], n, category="bool")
    consumed = _vector(evidence["full_consumption"], n, category="bool")
    wire = _vector(evidence["accepted_wire_sha256"], n, category="text")
    actual_wire = _vector(evidence["consumed_wire_sha256"], n, category="text")
    if not ((values["consumed_start_tick"][valid] >= 0).all()
            and (values["consumed_start_tick"][valid] + 25 == query[valid]).all()
            and (values["consumed_end_tick"][valid] == query[valid]).all()
            and (values["reference_tick"][valid] == query[valid]).all()
            and (values["reference_observed_tick"][valid] >= 0).all()
            and (values["reference_observed_tick"][valid] <= query[valid]).all()
            and (values["reference_bound_start_tick"][valid] >= 0).all()
            and (values["reference_bound_start_tick"][valid] <= query[valid]).all()
            and exact[valid].all() and consumed[valid].all()
            and (wire[valid] == actual_wire[valid]).all() and all(_hash(str(h)) for h in wire[valid])):
        raise ValueError("A2 requires the exact causal knot and preceding fully consumed 25-tick wire")


def encode(values, evidence, valid, state_kept, spec, *, units, treatment, domain="target"):
    """Return [physical feature / fixed scale, visible-valid], without clipping.

    Validation precedes treatment/state dropout. A malformed available context
    therefore cannot hide behind the neutral Control or a dropped state. Missing
    rows must explicitly set valid=False and are masked, including NaN sentinels.
    """
    if domain != "target" or not isinstance(spec, ConditionSpec) or tuple(units) != spec.units:
        raise ValueError("Only the declared Go2 physical-unit side input may reach this branch")
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(spec.scale) or not len(x):
        raise ValueError("Wrong A2/S2 physical feature shape")
    valid = _vector(valid, len(x), category="bool")
    kept = _vector(state_kept, len(x), category="bool")
    if not isinstance(treatment, (bool, np.bool_)):
        raise ValueError("Condition arm must be explicit")
    if not np.isfinite(x[valid]).all():
        raise ValueError("A valid condition contains nonfinite physical measurements")
    if spec.kind == "A2":
        _tracking_evidence(evidence, valid)
    else:
        _base_evidence(evidence, valid)
        if not ((x[valid, 6] >= 0).all() and (x[valid, 6] <= .044+1e-12).all()):
            raise ValueError("S2 uses measured jaw width in metres, not command/logit/fraction")
    visible = valid & kept if treatment else np.zeros_like(valid)
    out = np.zeros((len(x), spec.dimension), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        out[visible, :-1] = ((x[visible]-np.asarray(spec.center))/np.asarray(spec.scale)).astype(np.float32)
    out[:, -1] = visible.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Fixed physical scaling overflowed float32; do not clip silently")
    return out


def public_neutral(batch_size, spec, *, domain):
    """For explicit bookkeeping only; public-source model paths remain original."""
    if domain not in PUBLIC_DOMAINS or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Invalid public-domain neutral request")
    return np.zeros((batch_size, spec.dimension), dtype=np.float32)


def physical_state_from_eef10(state_eef10, T_policy_from_mount):
    """Use the existing state codec, then express measured jaw fraction in metres.

    This helper does not replace the normal token observation path. The state
    channel is measured fraction over 44 mm, distinct from command 2+40 mm.
    """
    from go2arx5_vla.sla_adapter.codec_v1 import Codec

    states = np.asarray(state_eef10)
    if states.ndim != 2 or states.shape[1] != 10 or not np.isfinite(states).all():
        raise ValueError("Expected finite original EEF10 observations")
    codec = Codec(T_policy_from_mount)
    physical = np.asarray([codec.encode(s, np.broadcast_to(s, (40, 10)).copy())[0] for s in states], dtype=np.float64)
    physical[:, 6] *= .044
    return physical


def tracking_residual_from_world(accepted_world, actual_world, world_from_mount):
    """Derive XYZ metres and SO(3) log radians using the existing SciPy route.

    The separate evidence validator must bind these matrices to the current
    actual observation and exact accepted knot. This is not selected-policy GT.
    """
    from scipy.spatial.transform import Rotation

    reference, actual, mount = map(lambda x: np.asarray(x, dtype=np.float64),
                                    (accepted_world, actual_world, world_from_mount))
    if reference.ndim != 3 or reference.shape[1:] != (4, 4) or actual.shape != reference.shape or mount.shape != reference.shape:
        raise ValueError("Expected one rigid world transform per condition row")
    for poses in (reference, actual, mount):
        r = poses[:, :3, :3]
        if not (np.isfinite(poses).all() and np.allclose(poses[:, 3], [0., 0., 0., 1.], rtol=0., atol=1e-9)
                and np.allclose(np.swapaxes(r, -1, -2) @ r, np.eye(3), rtol=0., atol=1e-6)
                and np.allclose(np.linalg.det(r), 1., rtol=0., atol=1e-6)):
            raise ValueError("Non-rigid or nonfinite condition frame")
    fixed_from_world = np.swapaxes(mount[:, :3, :3], -1, -2)
    position = np.einsum("bij,bj->bi", fixed_from_world, reference[:, :3, 3]-actual[:, :3, 3])
    rotation = Rotation.from_matrix(fixed_from_world @ reference[:, :3, :3]
        @ np.swapaxes(actual[:, :3, :3], -1, -2) @ np.swapaxes(fixed_from_world, -1, -2)).as_rotvec()
    return np.concatenate([position, rotation], axis=1)


def prepare_go2_batch(dataset, tokenizer, cursors, dataset_indices, rows, spec, *, treatment, training=True):
    """Keep actual original host batching/tokenization and its state-drop mask.

    `rows` is a separately hash-bound subset in logical dataset-index order;
    metadata must include every evidence field required by `encode`.
    """
    from go2arx5_vla.sla_adapter import batch_v2
    from go2arx5_vla.sla_adapter.scale20k_training import DOMAINS, prepare_host_batch

    cursors = tuple(cursors)
    batch = prepare_host_batch(dataset, tokenizer, "target", cursors, dataset_indices, training=training)
    offset = 1_000_000*DOMAINS.index("target")
    kept = np.asarray([not training or not batch_v2.drop_state(int(cursor)+offset) for cursor in cursors])
    condition = encode(rows["physical_values"], rows["evidence"], rows["valid"], kept, spec,
                       units=tuple(rows["units"]), treatment=treatment)
    if len(condition) != len(cursors):
        raise ValueError("Side inputs are not aligned with original logical batch slots")
    return batch, condition
