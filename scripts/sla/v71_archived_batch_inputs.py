"""Prepare three actual V6.5 adjacent batches while preserving historical gaps.

All inputs are coordinator-transferred, SHA-pinned archival files.  NumPy/model
imports are unnecessary: fixed little-endian NPY row bytes suffice for checking
the exact sampled indices and learning rates.  This is not gradient replay,
complete checkpoint verification, original ledger sealing, or GPU admission.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile


STATUS = "ACTUAL_ADJACENT_BATCH_INPUTS_PREPARED_WITH_MISSING_NOISE_AND_ORIGINAL_LEDGER_SEAL"
SOURCE_SHA = "038067348d8c8c6ec08d570b8d9cc82ba9e38e74a96e79bbd549e56200ae1116"
PINNED = {
    "BINDING.json": "fa3bb01098fe04cef47be8f180ccee2584a535d98bc4b4122529612fbf1532d5",
    "run--TERMINAL.json": "35cc15ae6e2c00ec8871416378d345b188c7404581f7b1b545b1b3f60912bae5",
    "run--STEP0100_SEALED.json": "6c7e10652f3998314890d13f60bdf6fbc14f13ae5955d71ebee2299dea4a983e",
    "run--STEP0250_SEALED.json": "62dc5ac501842356b7c080608e12e01864e2b46fc5a3573786f6af6df6e0bd3e",
    "run--STEP0500_SEALED.json": "48fc81e7e205f93c52bf49ee902a7d79145fff442ab1421365b695e78aae06f3",
    "run--UPDATES.jsonl": "c68c28f01bb657a1b96365a2b910542554ecdea9f5f909e8e8ed3097b508a473",
    "BANK-ACTUAL.json": "b8a29eea650acc2eb9f1ab8802b95c0d0a4ab88459c1e1fd7d54f2740ee9cb66",
    "BANK.npz": "f4f3a37ff74639a40f2bc48a58d979e9e79d5f2f322256001c1d646e672ab6d5",
    "SOURCE.json": SOURCE_SHA,
}
ROOT = "/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/SLA-HOPPER-V65-RECOVERY-1K-20261127-01"
STEPS = (100, 250, 500)
DOMAINS = {"target": 96, "robodojo": 16, "libero": 16}
PLAN = "d7f4c1357fd9a48a6f3612c52c63172195a1da60"
R4 = "f1f5a994005a9fc831934a156ca823d7e4b67794ce2533d72e087c2aeb29b9cb"
GROUPS = {"old": 48, "new": 46, "recovery": 2}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(root, name):
    data = (root/name).read_bytes()
    if sha_bytes(data) != PINNED[name]:
        raise ValueError(f"Transferred source changed: {name}")
    return data


def npy_rows(data):
    """Decode only the fixed scalar dtypes used by this original sealed bank."""
    if data[:6] != b"\x93NUMPY":
        raise ValueError("Not an original NPY member")
    version = tuple(data[6:8])
    if version == (1, 0):
        header_size, offset = struct.unpack("<H", data[8:10])[0], 10
    elif version in ((2, 0), (3, 0)):
        header_size, offset = struct.unpack("<I", data[8:12])[0], 12
    else:
        raise ValueError("Unsupported bank NPY version")
    header = ast.literal_eval(data[offset:offset+header_size].decode("utf-8" if version == (3, 0) else "latin1"))
    if set(header) != {"descr", "fortran_order", "shape"} or header["fortran_order"] is not False:
        raise ValueError("Original logical row layout changed")
    shape, dtype = header["shape"], header["descr"]
    if not isinstance(shape, tuple) or len(shape) not in (1, 2) or dtype not in ("<i8", "<f8"):
        raise ValueError("Unexpected original bank scalar dtype or shape")
    if any(not isinstance(n, int) or n <= 0 for n in shape):
        raise ValueError("Invalid bank extent")
    payload = data[offset+header_size:]
    width = shape[1] if len(shape) == 2 else 1
    if len(payload) != shape[0]*width*8:
        raise ValueError("Truncated bank payload")
    return dict(shape=shape, dtype=dtype, width=width, payload=payload)


def row_bytes(value, index):
    if not 0 <= index < value["shape"][0]:
        raise ValueError("Sampler row out of range")
    width = value["width"]*8
    return value["payload"][index*width:(index+1)*width]


def row_values(value, index):
    code = "q" if value["dtype"] == "<i8" else "d"
    return list(struct.unpack("<"+code*value["width"], row_bytes(value, index)))


def validate_logged_row(row, step):
    if row["step"] != step+1 or row["go2"] != GROUPS:
        raise ValueError("An actual adjacent update or its Go2 composition changed")
    if not math.isfinite(row["lr"]) or row["lr"] <= 0:
        raise ValueError("Invalid logged learning rate")
    if not math.isfinite(row["global_gradient_norm"]) or row["global_gradient_norm"] <= 0:
        raise ValueError("Missing recorded real full-model gradient norm")
    if sum(row["go2_phase"].values()) != 96 or len(row["recovery_ids"]) != 2:
        raise ValueError("The actual task-phase or Recovery population changed")
    for role, count in {**DOMAINS, "auxiliary": 4}.items():
        component = row["components"][role]
        if component["visits"] != count or not all(math.isfinite(component[k]) for k in ("loss", "gradient_l2")):
            raise ValueError("Missing recorded real subobjective or sample visits")
    if row["components"]["auxiliary"]["slots"] != [0, 1, 48, 49]:
        raise ValueError("The original four complete-H40 auxiliary slots changed")


def inspect(root):
    files = {name: read_pinned(root, name) for name in PINNED}
    metadata = {name: json.loads(value) for name, value in files.items() if name.endswith(".json")}
    source, binding, bank_record, terminal = (metadata[name] for name in ("SOURCE.json", "BINDING.json", "BANK-ACTUAL.json", "run--TERMINAL.json"))
    for name in ("BINDING.json", "run/TERMINAL.json", "run/UPDATES.jsonl", *(f"run/STEP{s:04d}_SEALED.json" for s in STEPS)):
        item = source[name]
        if item != dict(source=ROOT+"/"+name, sha256=PINNED[name.replace("/", "--")]):
            raise ValueError("Coordinator source map changed its Hopper path or transferred SHA")
    if terminal["status"] != "FORMAL_V65_1K_COMPLETE" or terminal["formal_updates"] != 1000:
        raise ValueError("The original actual run is not a complete 1K endpoint")
    if "optimizer_ledger_sha256" in terminal or "ledger_sha256" in terminal:
        raise ValueError("Source schema changed: re-review newly available ledger provenance")
    if binding["plan"] != bank_record["plan"] or binding["plan"] != PLAN or binding["r4_receipt"] != R4:
        raise ValueError("Original common parent or training plan changed")
    if binding["bank"]["sha256"] != PINNED["BANK-ACTUAL.json"] or bank_record["bank_sha256"] != PINNED["BANK.npz"]:
        raise ValueError("The original binding does not pin this sampling bank")
    rows = [json.loads(line) for line in files["run--UPDATES.jsonl"].splitlines()]
    if [row["step"] for row in rows] != list(range(1, 1001)):
        raise ValueError("Full archived 1K ledger has missing, duplicate or reordered updates")
    if any("noise" in rows[step] for step in STEPS):
        raise ValueError("Historical noise schema changed; review and score available evidence explicitly")
    with zipfile.ZipFile(root/"BANK.npz") as archive:
        if Counter(archive.namelist()) != Counter(name+".npy" for name in (*DOMAINS, "auxiliary_slots", "rates")):
            raise ValueError("Original bank has duplicate/missing members")
        bank = {name: npy_rows(archive.read(name+".npy")) for name in (*DOMAINS, "auxiliary_slots", "rates")}
    for name, count in {**DOMAINS, "auxiliary_slots": 4}.items():
        if bank[name]["shape"] != (1000, count) or bank[name]["dtype"] != "<i8":
            raise ValueError("Original index-bank shape or dtype changed")
    if bank["rates"]["shape"] != (1000,) or bank["rates"]["dtype"] != "<f8":
        raise ValueError("Original learning-rate bank changed")
    selected = []
    for step in STEPS:
        seal_name = f"run--STEP{step:04d}_SEALED.json"
        seal, logged = metadata[seal_name], rows[step]
        validate_logged_row(logged, step)
        if seal["step"] != step or seal["bank_cursor"] != step or seal["adam_counts"] != dict.fromkeys(("shared", *DOMAINS), step):
            raise ValueError("Recorded complete checkpoint counters do not match the boundary")
        if not seal["files"] or any(not isinstance(v, str) or len(v) != 64 for v in seal["files"].values()):
            raise ValueError("Original endpoint payload hashes are missing from the seal")
        for key in ("frozen_weight_sha256", "lora_sha256"):
            if seal[key] != terminal["checkpoint"][key]:
                raise ValueError("The three recorded endpoints do not share the original frozen state")
        indices, identities = {}, {}
        for role in DOMAINS:
            indices[role] = row_values(bank[role], step)
            identities[role] = sha_bytes(row_bytes(bank[role], step))
            if min(indices[role]) < 0 or identities[role] != logged["components"][role]["visit_sha256"]:
                raise ValueError("The original bank does not reproduce actual consumed sample indices")
        slots = row_values(bank["auxiliary_slots"], step)
        if slots != logged["components"]["auxiliary"]["slots"] or row_values(bank["rates"], step)[0] != logged["lr"]:
            raise ValueError("Actual neighboring LR or auxiliary logical slots differ")
        selected.append(dict(id=f"V65_STEP{step:04d}_TO_ACTUAL_{step+1:04d}",
            cohort="ORIGINAL_V65_R4_DENSE_A93_R3", checkpoint_step=step, consumed_update_step=step+1,
            original_endpoint=ROOT+f"/run/STEP{step:04d}", checkpoint_seal_sha256=PINNED[seal_name],
            recorded_checkpoint_member_count=len(seal["files"]), recorded_adam_counts=seal["adam_counts"],
            recorded_bank_cursor=seal["bank_cursor"], frozen_weight_sha256=seal["frozen_weight_sha256"],
            lora_sha256=seal["lora_sha256"], actual_bank_row_index_zero_based=step,
            actual_indices=indices, actual_index_byte_sha256=identities,
            actual_auxiliary_slots=slots, actual_auxiliary_target_indices=[indices["target"][k] for k in slots],
            actual_learning_rate=logged["lr"], actual_update_row_sha256=sha_bytes(files["run--UPDATES.jsonl"].splitlines()[step]),
            recorded_actual_update=logged, actual_cuda_noise_tau_aux_witness="MISSING_FROM_ORIGINAL_LEDGER",
            full_checkpoint_payload_independently_rehashed=False, complete_model_restored=False,
            fresh_gradient_replay=False, optimizer_direction="MISSING_NO_OPTIMIZER_CALLED"))
    if len({tuple(s["actual_index_byte_sha256"].values()) for s in selected}) != 3:
        raise ValueError("The three selected states do not correspond to different actual sample batches")
    # Source directory is read-only to this command. Check its small transferred
    # files again at the end, without touching the remote original endpoints.
    for name in PINNED:
        if sha_bytes((root/name).read_bytes()) != PINNED[name]:
            raise ValueError("An immutable input changed during inspection")
    return dict(status=STATUS, code_sha256=sha_bytes(Path(__file__).read_bytes()),
        source_directory=str(root), original_hopper_capsule=ROOT, transferred_source_map=source,
        transferred_input_sha256=PINNED, original_plan=PLAN, original_R4_receipt=R4,
        sampling_bank_original_path=str(Path(binding["bank"]["path"]).parent/"BANK.npz"),
        sampling_bank_sha256=PINNED["BANK.npz"], original_actual_bank_record_sha256=PINNED["BANK-ACTUAL.json"],
        actual_complete_run_updates_recorded=1000, selected_actual_batches=3, selected_states=selected,
        current_cold_read_ledger_sha256=PINNED["run--UPDATES.jsonl"], original_terminal_contains_ledger_sha256=False,
        cold_read_hash_is_not_original_terminal_ledger_seal=True,
        original_rng_seed_recorded=bank_record["seed"], original_cuda_noise_bytes_or_hashes_saved=False,
        historical_checkpoint_seals_pinned=True, endpoint_payloads_transferred=False,
        independent_full_checkpoint_hash_or_restore_performed=False,
        actual_RGB_state_action_mask_readback_performed=False,
        true_gradient_replay_performed=False, real_gradient_or_optimizer_direction_qualified=False,
        missing=["ORIGINAL_TERMINAL_LEDGER_SHA_BINDING", "ORIGINAL_ACTUAL_CUDA_NOISE_TAU_AUX_WITNESSES",
                 "INDEPENDENT_COMPLETE_PAYLOAD_HASH_AND_MODEL_RESTORE", "REAL_MODEL_INPUT_AND_SUPPORT_REPLAY",
                 "NEW_FULL_PARAMETER_SUBOBJECTIVE_GRADIENTS", "ACTUAL_ADAM_DIRECTIONAL_COMPARISON"],
        not_independent_training_replicates=True, model_calls=0, gradient_replays=0,
        optimizer_evaluations=0, optimizer_updates=0, physics_integrations=0, PBS_submissions=0,
        interpretation="Three actual already-consumed adjacent batches are fixed; preparation cannot select a new loss or prove its cause")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("coordinator_transferred_sources", type=Path)
    cli.add_argument("fresh_output", type=Path, nargs="?")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    if not args.check_only and (args.fresh_output is None or args.fresh_output.exists()):
        raise ValueError("Use one fresh local output; do not replace an old receipt")
    result = inspect(args.coordinator_transferred_sources)
    if args.check_only:
        print(json.dumps(dict(status=result["status"], actual_batches=3,
            steps=[(s["checkpoint_step"], s["consumed_update_step"]) for s in result["selected_states"]],
            source_metadata_and_actual_bank_verified=True, model_calls=0, gradient_replays=0,
            optimizer_evaluations=0, optimizer_updates=0, physics_integrations=0)))
        return
    args.fresh_output.mkdir(mode=0o700)
    path = args.fresh_output/"ACTUAL.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path, sha_bytes(path.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
