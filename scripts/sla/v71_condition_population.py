"""Bind the sealed 8245 causal/state rows to separate A2 and S2 host interfaces.

This reads archived query/consumer evidence and the original target reader's
state labels.  It reuses the already sealed residuals; no physical label replay,
residual regeneration, RGB reread, policy forward, optimizer, or physics occurs.
"""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from m38_gpu_preflight_v1 import pin, read, sha
from v71_c1_combined_reader import build
from v71_condition_input import (A2_UNITS, S2_UNITS, ConditionSpec, encode,
                                 physical_state_from_eef10, public_neutral)


OLD_CONTEXT_RECEIPT = "9e15c1ec1b7cd69cbe86fbc8a24b3f5be0e52f1d693d8ac26ba0dbca4d07b70c"
EARLY_CONTEXT_RECEIPT = "02f8365b20fe96cd2535741bed58f6cb2894d0c39692f105b694b921ee90c780"
COMBINED_CONTEXT = "f2228bc99bd6b80636029a9c38beeda8423a87ce007a95948b0c39e35b01042e"
REPLAY = "f7f332d0ec16edbd711e838064d6d4a45813260d5807caf5ba09fc13d48f6da4"
C1 = "b0e286e212c2e5cfc2b9b65d9b4bea7fad210510c4999d502fbe89f07c43e67d"
RULE = dict(
    fit_rows="Original ordered A93/R3 rows [0,8031); new214 excluded from all scale fitting",
    quantile_method="linear", numeric_dtype="float64",
    A2=dict(center="zero", scale="maximum(per-channel quantile(abs(residual),0.95),floor)",
            floors=[.001, .001, .001, .01, .01, .01]),
    S2=dict(center="per-channel median", scale="maximum(q99-q01,floor)",
            floors=[.001, .001, .001, .01, .01, .01, .001]),
    unclipped=True, measured_jaw_conversion="Original Codec state fraction multiplied by .044 metres; not action2+40mm",
    no_change_to_original_tokens_or_action_statistics=True)


def digest_array(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(value.dtype.str.encode()); h.update(str(value.shape).encode()); h.update(value.tobytes())
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+"\n")


def seconds_tick(seconds, current):
    seconds = float(seconds)
    if not np.isfinite(seconds) or seconds < -1e-8 or seconds > current*.002+1e-8:
        raise ValueError("Noncausal or invalid receiver simulation clock")
    # A receiver timestamp may be between ticks; floor keeps it causal.
    return int(np.floor(max(0., seconds)/.002+1e-6))


def original_state_chunk(target, offset, episode, count):
    """Delegate to the existing reader's in-memory labels, without RGB IO."""
    reader, local = target, offset
    while hasattr(reader, "original") and hasattr(reader, "extension"):
        reader, local = reader.member(local)
    row, anchor = reader.rows[local]
    if row["id"] != episode or anchor != 0:
        raise ValueError("Episode start differs from the sealed reader order")
    values = reader.labels[episode]
    states, ticks = np.asarray(values["state_eef10"]), np.asarray(values["native_step"])
    if states.shape != (count, 10) or ticks.shape != (count,):
        raise ValueError("Original reader state/tick population changed")
    frame = row.get("T_policy_from_mount", row.get("mount", {}).get("T_policy_from_mount"))
    if frame is None:
        raise ValueError("Original reader has no episode-fixed mount")
    return states, ticks, np.asarray(frame, dtype=np.float64)


def original_sources(work, c1, old, early, replay):
    old_queries = {r["episode"]: r for r in old["episodes"]}
    old_native = {r["episode"]: r for r in replay["episodes"]}
    early_queries = {r["episode"]: r for r in early["episodes"]}
    cases = {"V7_D1_EARLY_TRAIN_15": "V7-D1-EARLY-NATIVE-01",
             "V7_D1_EARLY_TRAIN_19": "V7-D1-EARLY-NATIVE-03"}
    rows = []
    for entry in c1["episodes"]:
        name = entry["id"]
        if name in old_queries:
            q, native = old_queries[name], old_native[name]
            if q["native_result_sha256"] != native["result_sha256"]:
                raise ValueError("Original query and native result authority differ")
            rows.append(dict(episode=name, case=native["canonical_original_case"],
                result_sha256=native["result_sha256"], query_sha256=q["query_sha256"],
                sample_sha256=native["native_samples_sha256"]))
        else:
            q = early_queries[name]
            manifest = read(pin(Path(entry["source"])/"MANIFEST.json", entry["manifest_sha256"]))
            ep, = manifest["episodes"]
            if ep["id"] != name or ep["native_result_sha256"] != q["native_result_sha256"]:
                raise ValueError("Cold early state and actual native source differ")
            rows.append(dict(episode=name, case=str(work/cases[name]/name),
                result_sha256=q["native_result_sha256"], query_sha256=q["query_sha256"],
                sample_sha256=q["sample_log_sha256"]))
    return rows


def row_subset(kind, physical, evidence, valid, indices):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or (indices < 0).any() or (indices >= len(valid)).any():
        raise ValueError("Conditions must be selected by the original logical dataset indices")
    return dict(physical_values=physical[kind][indices], evidence={k: v[indices] for k, v in evidence.items()},
                valid=valid[indices], units=A2_UNITS if kind == "A2" else S2_UNITS)


def run(work, output):
    if output.exists():
        raise ValueError("Use a fresh condition population; do not overwrite an existing or unknown run")
    old_path = work/"v7-full-tracking-context.a9de00e5/ACTUAL.json"
    early_path = work/"v71-early-tracking-context.7fn4vw5o/ACTUAL.json"
    old = read(pin(old_path, OLD_CONTEXT_RECEIPT))
    early = read(pin(early_path, EARLY_CONTEXT_RECEIPT))
    replay = read(pin(work/"v7-full-physical-label-replay.pmt24d0m/ACTUAL.json", REPLAY))
    c1_ref = pin(work/"V7-C1-PAIRED-INPUTS-01/ACTUAL.json", C1)
    context_path = pin(work/"v71-c1-context-readback.vnga1s11/CONTEXT8245.npz", COMBINED_CONTEXT)
    with np.load(context_path, allow_pickle=False) as f:
        residual, ticks, previous = (f[k].copy() for k in
            ("accepted_minus_actual_se3_fixed_mount", "native_step", "previous_actual_width_m"))
        valid = f["valid"].copy()
    assert residual.shape == (8245, 6) and ticks.shape == previous.shape == valid.shape == (8245,)
    assert valid.dtype == bool and valid.all() and np.isfinite(residual).all()
    for ref, begin, end in ((old["context"], 0, 8031), (early["context"], 8031, 8245)):
        with np.load(pin(ref["path"], ref["sha256"]), allow_pickle=False) as f:
            assert np.array_equal(residual[begin:end], f["accepted_minus_actual_se3_fixed_mount"])
            assert np.array_equal(ticks[begin:end], f["native_step"])
    target, original, c1, receiver = build(work)
    assert c1 == read(c1_ref) and len(target) == 8245 and len(original) == 8031
    sources = original_sources(work, c1, old, early, replay)
    text_fields = ("episode", "source_episode", "frame", "source_frame", "accepted_wire_sha256", "consumed_wire_sha256")
    int_fields = ("query_tick", "observation_tick", "reference_tick", "reference_observed_tick",
                  "reference_bound_start_tick", "consumed_start_tick", "consumed_end_tick")
    bool_fields = ("exact_receiver_knot", "full_consumption")
    raw_evidence = {k: [] for k in (*text_fields, *int_fields, *bool_fields)}
    measured, source_audit, phases = [], [], []
    for entry, source in zip(c1["episodes"], sources, strict=True):
        name, offset, n = entry["id"], entry["offset"], entry["windows"]
        states, actual_ticks, mount = original_state_chunk(target, offset, name, n)
        assert np.array_equal(actual_ticks, ticks[offset:offset+n])
        state7 = physical_state_from_eef10(states, mount)
        assert state7.shape == (n, 7) and np.isfinite(state7).all()
        case = Path(source["case"])
        terminal = read(pin(case/"RESULT.private.json", source["result_sha256"]))
        lease = read(case/"control/LEASE.json")
        spec = read(pin(case/"EXECUTION_SPEC.json", lease["spec_sha256"]))
        assert lease["status"] == "CLOSED" and spec["collection_split"] == "TRAIN"
        cap = read(pin(terminal["detail"]["capture"]["path"], terminal["detail"]["capture"]["sha256"]))
        query_path = pin(cap["labels"]["path"], source["query_sha256"])
        assert cap["labels"]["sha256"] == source["query_sha256"]
        queries = read(query_path)
        assert len(queries) == n
        wanted = set(map(int, actual_ticks))
        sample_path = pin(case/"native-01/MOBILE_SAMPLES.private.jsonl", source["sample_sha256"])
        before = {}
        with sample_path.open() as stream:
            for line in stream:
                sample = json.loads(line)
                if sample["native_end_step"] in wanted:
                    assert sample["native_end_step"] not in before
                    before[sample["native_end_step"]] = sample
        frame = name+":episode-fixed-mount:"+digest_array(mount)
        for k, query in enumerate(queries):
            tick, recent = int(actual_ticks[k]), query["recent_reference"]
            sample = before[tick]
            assert query["native_step"] == tick and np.array_equal(query["state_eef10"], states[k])
            assert query["actual_state"]["native_step"] == tick
            assert np.array_equal(np.asarray(query["episode_fixed_T_policy_from_mount"]), mount)
            assert sample["native_start_step"] == tick-25 and sample["ticks"] == 25 and sample["safety_valid"]
            assert recent["native_step"] == tick and recent["exact_receiver_knot"]
            assert recent["accepted_wire_sha256"] == sample["installed_reference_sha256"]
            assert abs(recent["receiver_knot_time_s"]-.002*tick) < 1e-8
            assert abs(.044*sample["installed_EEF10"][9]-previous[offset+k]) < 1e-12
            phases.append(str(query["phase"]))
            row = dict(episode=name, source_episode=name, frame=frame, source_frame=frame,
                query_tick=tick, observation_tick=query["actual_state"]["native_step"],
                reference_tick=recent["native_step"],
                reference_observed_tick=seconds_tick(recent["receiver_observation_time_s"], tick),
                reference_bound_start_tick=seconds_tick(recent["receiver_bound_start_s"], tick),
                consumed_start_tick=sample["native_start_step"], consumed_end_tick=sample["native_end_step"],
                exact_receiver_knot=recent["exact_receiver_knot"], full_consumption=sample["ticks"] == 25 and sample["safety_valid"],
                accepted_wire_sha256=recent["accepted_wire_sha256"], consumed_wire_sha256=sample["installed_reference_sha256"])
            for key in raw_evidence:
                raw_evidence[key].append(row[key])
        measured.extend(state7)
        source_audit.append(dict(**source, first=offset, windows=n, fixed_mount_sha256=digest_array(mount),
            query_native_evidence_bound=True, state_from_original_reader_label=True))
        print(json.dumps(dict(episode=name, evidence_windows=n, total=offset+n)), flush=True)
    measured = np.asarray(measured, dtype=np.float64)
    evidence = {k: np.asarray(v, dtype=bool if k in bool_fields else np.int64 if k in int_fields else str)
                for k, v in raw_evidence.items()}
    assert measured.shape == (8245, 7) and np.array_equal(evidence["query_tick"], ticks)
    assert len(source_audit) == 98 and np.isfinite(measured).all()
    output.mkdir(mode=0o700)
    # Freeze the scientific rule and the original TRAIN-only fitting identity
    # before computing/scaling any condition output or examining model output.
    from scripts.sla.hopper_site import pinned
    target_source = pinned(receiver["input"])["target_D1"]
    fit_source = dict(schema="V71_ORIGINAL8031_CONDITION_SCALE_SOURCE", rule=RULE, code_sha256=sha(Path(__file__)),
        original_context_receipt_sha256=OLD_CONTEXT_RECEIPT, original_context_sha256=old["context"]["sha256"],
        original_index_sha256=old["index_sha256"], original_physical_replay_sha256=REPLAY,
        fitting_rows=8031, excluded_new_early_rows=214,
        A2_original8031_values_sha256=digest_array(residual[:8031]),
        S2_original8031_physical_values_sha256=digest_array(measured[:8031]),
        original_state_statistics_sha256=target_source["statistics"]["sha256"],
        action_statistics_sha256=receiver["action"]["sha256"],
        future_or_protected_inputs_used=False, model_outputs_used=False)
    fit_path = output/"SCALE_SOURCE.json"
    save_json(fit_path, fit_source)
    scales = {
        "A2": ConditionSpec("A2", tuple(np.maximum(np.quantile(np.abs(residual[:8031]), .95, axis=0, method="linear"), RULE["A2"]["floors"])), (0.,)*6, sha(fit_path)),
        "S2": ConditionSpec("S2", tuple(np.maximum(np.quantile(measured[:8031], .99, axis=0, method="linear")-
            np.quantile(measured[:8031], .01, axis=0, method="linear"), RULE["S2"]["floors"])),
            tuple(np.median(measured[:8031], axis=0)), sha(fit_path))}
    physical = dict(A2=residual, S2=measured)
    full_visible = np.ones(8245, dtype=bool)
    encodings, summaries = {}, {}
    for kind, condition_spec in scales.items():
        units = A2_UNITS if kind == "A2" else S2_UNITS
        treatment = encode(physical[kind], evidence, valid, full_visible, condition_spec, units=units, treatment=True)
        control = encode(physical[kind], evidence, valid, full_visible, condition_spec, units=units, treatment=False)
        assert not control.any() and treatment[:, -1].all() and np.isfinite(treatment).all()
        assert all(not public_neutral(16, condition_spec, domain=domain).any() for domain in ("robodojo", "libero", "ville"))
        encodings[kind] = treatment
        summaries[kind] = dict(spec=condition_spec.record(), spec_sha256=condition_spec.sha256,
            rows=8245, finite=True, control_all_zero=True, treatment_nonzero=True,
            normalized_feature_min=treatment[:, :-1].min(axis=0).tolist(),
            normalized_feature_max=treatment[:, :-1].max(axis=0).tolist(),
            nonzero_physical_feature_rows=np.count_nonzero(treatment[:, :-1], axis=0).tolist(),
            outside_unit_interval_per_feature=(np.abs(treatment[:, :-1])>1).sum(axis=0).tolist(),
            public_domains_have_no_feature_input=True)
    from go2arx5_vla.sla_adapter import batch_v2
    from go2arx5_vla.sla_adapter.scale20k_training import DOMAINS
    domain_offset = 1_000_000*DOMAINS.index("target")
    slot_kept = np.asarray([not batch_v2.drop_state(int(cursor)+domain_offset) for cursor in range(250*96)], dtype=bool).reshape(250,96)
    bank_path = pin(work/"V7-C1-PAIRED-INPUTS-01/BANK.npz", c1["bank_sha256"])
    with np.load(bank_path, allow_pickle=False) as f:
        banks = {k: f[k].copy() for k in ("control_target", "treatment_target", "auxiliary_slots")}
    mask_checks = {}
    for kind, condition_spec in scales.items():
        units = A2_UNITS if kind == "A2" else S2_UNITS
        actual_visible = {}
        for arm in ("control_target", "treatment_target"):
            count = 0
            for step, indices in enumerate(banks[arm]):
                rows = row_subset(kind, physical, evidence, valid, indices)
                neutral = encode(rows["physical_values"], rows["evidence"], rows["valid"], slot_kept[step], condition_spec,
                    units=units, treatment=False)
                visible = encode(rows["physical_values"], rows["evidence"], rows["valid"], slot_kept[step], condition_spec,
                    units=units, treatment=True)
                assert not neutral.any() and not visible[~slot_kept[step]].any()
                assert np.array_equal(visible[:, -1].astype(bool), slot_kept[step])
                count += int(visible[:, -1].sum())
            actual_visible[arm] = count
        mask_checks[kind] = dict(logical_slots_each=24000, visible_slots=actual_visible,
            masked_slots_each=int((~slot_kept).sum()), original_drop_state_used=True,
            actual_host_model_grouping_verified=False)
    rejected = []
    one = row_subset("A2", physical, evidence, valid, [0])
    for label, key, value in (("future_query_reference", "reference_tick", int(one["evidence"]["reference_tick"][0])+1),
                              ("wrong_wire", "consumed_wire_sha256", "0"*64),
                              ("cross_episode", "source_episode", "WRONG_EPISODE"),
                              ("partial_consumption", "full_consumption", False)):
        bad = {k: v.copy() for k, v in one["evidence"].items()}
        # Use an unrestricted-width text array for this adversarial fixture.
        if bad[key].dtype.kind in "US":
            bad[key] = bad[key].astype(object)
            bad[key][0] = value
            bad[key] = np.asarray(bad[key].tolist(), dtype=str)
        else:
            bad[key][0] = value
        try:
            encode(one["physical_values"], bad, one["valid"], np.ones(1, dtype=bool), scales["A2"], units=A2_UNITS, treatment=False)
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError("Actual-evidence mutation unexpectedly accepted: "+label)
    assert len(rejected) == 4
    payload = output/"POPULATION.npz"
    with payload.open("xb") as stream:
        np.savez_compressed(stream, A2_physical_values=residual, S2_physical_values=measured,
            A2_encoded_all_visible=encodings["A2"], S2_encoded_all_visible=encodings["S2"],
            valid=valid, C1_logical_state_kept=slot_kept, **{"evidence_"+k: v for k, v in evidence.items()})
    source_path = output/"SOURCE_EVIDENCE.json"
    save_json(source_path, dict(episodes=source_audit, count=98, windows=8245,
        full_residual_or_physical_label_replay_repeated=False, unused_object_GT_removed=True))
    spec_path = output/"CONDITION_SPECS.json"
    save_json(spec_path, dict(scale_source_sha256=sha(fit_path), rules_sha256=canonical_sha(RULE), conditions=summaries))
    dependencies = {}
    for name in ("v71_c1_combined_reader", "v71_condition_input", "go2arx5_vla.sla_adapter.batch_v2"):
        path = Path(importlib.import_module(name).__file__)
        dependencies[name] = dict(path=str(path), sha256=sha(path))
    value = dict(status="CPU_A2_S2_REAL8245_CAUSAL_AND_STATE_POPULATIONS_BOUND_NOT_MODEL_QUALIFIED",
        code_sha256=sha(Path(__file__)), dependencies=dependencies, windows=8245, episodes=98,
        reader_order_sha256=c1["reader_order_sha256"], C1_bank_sha256=c1["bank_sha256"],
        reused_combined_context_sha256=COMBINED_CONTEXT, residuals_regenerated=False,
        original_96_physical_label_replay_repeated=False, source_evidence=dict(path=str(source_path), sha256=sha(source_path)),
        population=dict(path=str(payload), sha256=sha(payload)), specifications=dict(path=str(spec_path), sha256=sha(spec_path)),
        scale_source=dict(path=str(fit_path), sha256=sha(fit_path)), logical_dropout_binding=mask_checks,
        phases_audit_only=dict(Counter(phases)), original_8031_only_fit=True, new214_excluded_from_scale_fit=True,
        actual_evidence_negative_cases_rejected=rejected,
        observed_tokens_or_action_statistics_changed=False, RGB_rows_reread=0,
        original_tokens_full_reencoding_parity_claimed=False,
        actual_host_model_grouping_verified=False, actual_CUDA_random_arrays_verified=False,
        real_model_FM_deploy_aux_qualified=False, training_optimizer_visits=0,
        new_model_forwards=0, optimizer_updates=0, physics_integrations=0, native_admission=False)
    receipt = output/"ACTUAL.json"
    save_json(receipt, value)
    print(receipt, sha(receipt), flush=True)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.work, args.output)
