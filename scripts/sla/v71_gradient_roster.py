"""Seal a bounded L0 roster from complete endpoints and already consumed batches.

This entry only reads metadata, banks and archived logs.  It never restores a
model, computes a model gradient, calls an optimizer, or advances physics.  The
sealed roster is preparation, not a gradient replay result or GPU admission.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


SCHEMA = "V71_L0_THREE_TO_FIVE_ACTUAL_ADJACENT_BATCHES_V1"
DOMAINS = {"target": 96, "robodojo": 16, "libero": 16}
GROUPS = {"old": 48, "new": 46, "recovery": 2}
WEIGHTS = {"target": .75, "robodojo": .125, "libero": .125, "auxiliary": .375}
MISSING = (
    "REAL_FULL_MODEL_GRADIENT_REPLAY",
    "VALID_SUPPORT_AND_TASK_PHASE_REDUCTIONS_AT_ACTUAL_MODEL_ENTRY",
    "EXACT_FULL_RESTORE_AND_ACTUAL_INPUT_NOISE_REPLAY",
    "ACTUAL_UPDATE_DIRECTION_OR_EXPLICIT_MISSING",
    "MULTI_BATCH_DIRECTIONAL_FREQUENCIES",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(reference):
    if set(reference) != {"path", "sha256"}:
        raise ValueError("A source must bind exactly a path and SHA-256")
    path = Path(reference["path"])
    if not path.is_file() or digest(path) != reference["sha256"]:
        raise ValueError(f"Source missing or changed: {path}")
    return path


def read(reference):
    return json.loads(pin(reference).read_bytes())


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def adjacent_update(rows, checkpoint_step, *, allow_missing_noise=False):
    steps = [row["step"] for row in rows]
    if not steps or steps != list(range(steps[0], steps[-1]+1)):
        raise ValueError("Actual archived ledger interval is noncontiguous")
    selected = [r for r in rows if r["step"] == checkpoint_step+1]
    if len(selected) != 1:
        raise ValueError("No unique already consumed update immediately follows this endpoint")
    row = selected[0]
    if row["go2"] != GROUPS or not math.isfinite(row["lr"]) or row["lr"] <= 0:
        raise ValueError("Archived batch composition or realized rate changed")
    if "noise" not in row:
        if not allow_missing_noise:
            raise ValueError("MISSING_ARCHIVED_CUDA_NOISE_WITNESS")
    else:
        if set(row["noise"]) != {*DOMAINS, "auxiliary"}:
            raise ValueError("Actual FM/aux CUDA noise identities are incomplete")
        if any(len(row["noise"][key]) != (1 if key == "auxiliary" else 2)
               or not all(valid_hash(x) for x in row["noise"][key]) for key in row["noise"]):
            raise ValueError("Expected actual noise/tau hashes, not only a seed")
    for role, count in {**DOMAINS, "auxiliary": 4}.items():
        part = row["components"][role]
        if part["visits"] != count or not all(math.isfinite(part[k]) for k in ("loss", "gradient_l2")):
            raise ValueError("Archived full gradient terms or visits are missing/nonfinite")
        if role != "auxiliary" and not valid_hash(part["visit_sha256"]):
            raise ValueError("Actual sample-index identity is missing")
    if row["components"]["auxiliary"]["slots"] != [0, 1, 48, 49]:
        raise ValueError("Original real complete-H40 auxiliary slots changed")
    return row


def prepare(spec_path, output, *, verify_checkpoint_payloads=False, allow_missing_archived_noise=False):
    import numpy as np

    if output.exists():
        raise ValueError("Preserve the sealed roster; use a fresh version")
    spec = json.loads(spec_path.read_bytes())
    if spec["schema"] != SCHEMA or not 3 <= len(spec["states"]) <= 5:
        raise ValueError("Predeclare three to five model states before new gradients")
    if spec.get("new_optimizer_updates") != 0 or spec.get("allow_shadow_optimizer") is not False:
        raise ValueError("L0 preparation cannot authorize an in-memory optimizer evaluation")
    if len({x["id"] for x in spec["states"]}) != len(spec["states"]):
        raise ValueError("Duplicate model-state identity")
    if verify_checkpoint_payloads:
        from v3_main_place_learn import endpoint_files
    actual, batch_ids = [], set()
    for entry in spec["states"]:
        seal, binding, terminal = (read(entry[key]) for key in ("checkpoint_seal", "training_binding", "training_terminal"))
        step = entry["checkpoint_step"]
        ledger_hashes = [terminal[key] for key in ("optimizer_ledger_sha256", "ledger_sha256") if key in terminal]
        if not ledger_hashes or set(ledger_hashes) != {entry["actual_update_ledger"]["sha256"]}:
            raise ValueError("The closed original arm terminal does not bind this exact actual-update ledger")
        if terminal.get("updates_not_in_ledger", 0) != 0:
            raise ValueError("Unsealed actual optimizer effects cannot be ignored")
        if terminal.get("status") != entry["expected_terminal_status"]:
            raise ValueError("The original arm did not reach its preregistered terminal state")
        actual_end = max(int(terminal[key]) for key in ("step", "updates", "formal_updates", "end_step") if key in terminal)
        if actual_end < step+1:
            raise ValueError("The purported adjacent batch was never reached in the original run")
        if seal["step"] != step or seal["bank_cursor"] != step:
            raise ValueError("Checkpoint is not the declared complete sampler boundary")
        if seal["adam_counts"] != dict.fromkeys(("shared", *DOMAINS), step):
            raise ValueError("Every original Adam partition must have the actual boundary count")
        endpoint = Path(entry["endpoint"])
        if not endpoint.is_dir() or endpoint.name != f"STEP{step:04d}":
            raise ValueError("Complete endpoint path is absent or belongs to another step")
        if not seal["files"]:
            raise ValueError("A shape-only checkpoint is not a complete endpoint")
        if verify_checkpoint_payloads and endpoint_files(endpoint) != seal["files"]:
            raise ValueError("Complete checkpoint payload set or hash changed")
        rows = [json.loads(line) for line in pin(entry["actual_update_ledger"]).read_bytes().splitlines()]
        row = adjacent_update(rows, step, allow_missing_noise=allow_missing_archived_noise)
        with np.load(pin(entry["actual_bank"]), allow_pickle=False) as bank:
            if step >= len(bank["rates"]) or float(bank["rates"][step]) != row["lr"]:
                raise ValueError("Original next-row learning-rate position changed")
            hashes = {}
            for role, count in DOMAINS.items():
                indices = bank[role][step]
                if indices.shape != (count,) or indices.dtype != np.int64:
                    raise ValueError("Original bank action-domain width or index dtype changed")
                hashes[role] = hashlib.sha256(indices.tobytes()).hexdigest()
                if hashes[role] != row["components"][role]["visit_sha256"]:
                    raise ValueError("Consumed batch indices disagree with original sealed bank")
            if bank["auxiliary_slots"][step].tolist() != row["components"]["auxiliary"]["slots"]:
                raise ValueError("The actual next auxiliary row differs")
        identity = tuple(hashes[key] for key in DOMAINS)
        batch_ids.add(identity)
        # Keep the exact actual row, including the original losses/norms/noise.
        # The new diagnostics must replay it and compare, never perform update.
        actual.append(dict(entry, source_binding_keys=sorted(binding), source_terminal_status=terminal.get("status"),
            endpoint_payload_hashes_verified=verify_checkpoint_payloads, actual_consumed_update=row,
            actual_input_index_sha256=hashes, original_optimizer_update_already_counted=True,
            archived_actual_noise_status="EXACT_HASHES_PRESENT" if "noise" in row else "MISSING_ARCHIVED_CUDA_NOISE_WITNESS",
            new_optimizer_update_allowed=False, optimizer_apply_callable_must_not_be_used=True,
            missing_actual_model_gradient_replay=list(MISSING)))
    if len(batch_ids) < 3:
        raise ValueError("Three arms/repeats of fewer than three real batches cannot stand in for three batches")
    result = dict(schema=SCHEMA, status="ACTUAL_BATCH_ROSTER_PREPARED_NOT_GRADIENT_RESULT",
        code_sha256=digest(Path(__file__)), source_spec_sha256=digest(spec_path), states=actual,
        model_states=len(actual), distinct_actual_batch_identities=len(batch_ids), weights=WEIGHTS,
        checkpoint_payloads_verified=verify_checkpoint_payloads,
        missing_archived_noise_states=[r["id"] for r in actual if "noise" not in r["actual_consumed_update"]],
        original_full_model_clip=1., proposal_scope="MISSING_UNTIL_AUTHORIZED_DIRECTIONAL_DIAGNOSTIC",
        original_shadow_step251_result_reused_not_reexecuted=True,
        model_calls=0, gradient_replays=0, optimizer_evaluations=0, optimizer_updates=0, physics_integrations=0,
        qualification=False, not_independent_training_replicates=True,
        interpretation="Archive input/endpoint roster only; no L0 causal or loss-selection claim")
    output.mkdir(mode=0o700)
    path = output/"ROSTER.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(path, digest(path), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_spec", type=Path)
    cli.add_argument("fresh_output", type=Path)
    cli.add_argument("--verify-checkpoint-payloads", action="store_true")
    cli.add_argument("--allow-missing-archived-noise", action="store_true",
                     help="Seal explicit missing historical evidence only; never admits model replay")
    args = cli.parse_args()
    prepare(args.source_spec, args.fresh_output, verify_checkpoint_payloads=args.verify_checkpoint_payloads,
            allow_missing_archived_noise=args.allow_missing_archived_noise)


if __name__ == "__main__":
    main()
