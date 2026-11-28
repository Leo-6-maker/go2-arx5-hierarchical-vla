"""Read-only admission for the separately allocated two-update FE qualification.

This does not issue grants, reserve resources, submit jobs or import a model.
The existing coordinator supplies independently hash-bound authority and usage
evidence.  In particular the plan's engineering24/24 snapshot is not a grant.
"""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import time


REVIEW = "694cd1a20b1eca96afb12000f921ab1ba79e0a6a"
INHERITED = "c4364780327924a0db71f84082b7c6b4a54f3bb8"
SCOPE = "V7_FROZEN_SHARED_EXPERT_FULL_MODEL_QUALIFICATION_V1"
OPTIMIZER_SCOPE = "V7_R4_FROZEN_SHARED_EXPERT_ADAMW_V1"
SOURCE_BANK = "a8fde923b6453be823fd8097b8440a7ad8780d6d484bc3d882df8a5b070e64ff"
R4 = "f1f5a994005a9fc831934a156ca823d7e4b67794ce2533d72e087c2aeb29b9cb"
DEADLINE = datetime.fromisoformat("2026-12-05T12:41:52+08:00").timestamp()
ENGINEERING_UPDATES = 2


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(reference):
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("FE_QUAL_REQUIRE_HASH_BOUND_REFERENCE")
    path = Path(reference["path"])
    if len(reference["sha256"]) != 64 or sha(path) != reference["sha256"]:
        raise ValueError("FE_QUAL_REFERENCE_HASH_CHANGED")
    return path


def validate(binding, grant, ledger, *, now=None):
    """Validate records only.  Caller must still verify PBS award and ownership."""
    now = time.time() if now is None else now
    if (binding.get("scope") != SCOPE or binding.get("optimizer_scope") != OPTIMIZER_SCOPE
            or binding.get("reviewed_plan") != REVIEW or binding.get("inherited_plan") != INHERITED
            or binding.get("engineering_updates") != ENGINEERING_UPDATES
            or binding.get("formal_updates") != 0 or binding.get("end_step") != 2
            or binding.get("r4_receipt") != R4 or binding.get("source_bank_sha256") != SOURCE_BANK):
        raise ValueError("FE_QUAL_WRONG_FINITE_SCIENCE_BINDING")
    if (grant.get("source") != "USER_EXPLICIT_ENGINEERING_ALLOCATION"
            or grant.get("scope") != SCOPE or grant.get("status") != "ALLOCATED"
            or grant.get("run_id") != binding.get("run_id")
            or grant.get("maximum_new_updates") != 2
            or not isinstance(grant.get("authorizing_message_sha256"), str)
            or len(grant["authorizing_message_sha256"]) != 64
            or not grant.get("authorizing_message_id")
            or grant.get("expiry_epoch", 0) <= now
            or grant["expiry_epoch"] > DEADLINE):
        raise ValueError("FE_QUAL_BLOCKED_AUTH_REAL_NEW_ALLOCATION_REQUIRED")
    # The ledger is read from the existing coordination mechanism, not issued
    # here.  It must show this run's finite reservation, rather than treating
    # the existing exhausted24 as additional capacity.
    actual, cap = ledger.get("engineering_actual"), ledger.get("engineering_cap")
    reservations = ledger.get("engineering_reservations")
    if (type(actual) is not int or type(cap) is not int or actual < 24 or cap < 26
            or cap != grant.get("effective_engineering_cap")
            or not isinstance(reservations, list)):
        raise ValueError("FE_QUAL_BLOCKED_AUTH_EXHAUSTED_OR_UNRECONCILED_LEDGER")
    if any(not isinstance(r, dict) or type(r.get("updates")) is not int or r["updates"] < 0
           for r in reservations):
        raise ValueError("FE_QUAL_INVALID_RESERVATION_RECORD")
    own = [r for r in reservations if r.get("run_id") == binding["run_id"]]
    if len(own) != 1 or own[0]["updates"] != 2 or actual + sum(r["updates"] for r in reservations) > cap:
        raise ValueError("FE_QUAL_BLOCKED_AUTH_NO_AVAILABLE_TWO_UPDATE_RESERVATION")
    if (ledger.get("unreconciled_updates", 0) != 0 or ledger.get("unknown_active_jobs")
            or not ledger.get("reconciled_sgt") or not now < min(grant["expiry_epoch"], DEADLINE)-900):
        raise ValueError("FE_QUAL_UNKNOWN_WORK_OR_SAVE_DEADLINE")
    if binding.get("reuse_engineering_endpoint_as_formal_parent") is not False:
        raise ValueError("FE_QUAL_ENGINEERING_ENDPOINT_CANNOT_BECOME_FORMAL_PARENT")
    tolerance = binding.get("initial_output_tolerance", {})
    if (tolerance.get("absolute") != 1e-6 or tolerance.get("relative") != 2e-5
            or binding.get("strict_serial_parallel_gradient_equivalence_gate") is not False):
        raise ValueError("FE_QUAL_REQUIRE_FIXED_STEP0_TOLERANCE_NOT_OLD_EQUIVALENCE_GATE")
    return dict(scope=SCOPE, engineering_updates=2, formal_updates=0,
                effective_cap=cap, actual_before=actual, reserved_before=sum(r["updates"] for r in reservations),
                authority_is_external=True, deadline=min(grant["expiry_epoch"], DEADLINE))


def admit(capsule):
    """Fail before model/CUDA imports or effects when authority is absent."""
    capsule = Path(capsule)
    binding_path = capsule / "BINDING.json"
    binding = read(binding_path)
    if read(capsule / "INTENT.json").get("binding_sha256") != sha(binding_path):
        raise ValueError("FE_QUAL_BINDING_CHANGED_AFTER_INTENT")
    # Both fields are mandatory; an old or synthetic qualification is never
    # substituted for a new explicit authority/real usage ledger.
    if "engineering_allocation" not in binding or "resource_ledger" not in binding:
        raise ValueError("FE_QUAL_BLOCKED_AUTH_REAL_NEW_ALLOCATION_REQUIRED")
    grant = read(checked(binding["engineering_allocation"]))
    ledger = read(checked(binding["resource_ledger"]))
    proof = validate(binding, grant, ledger)
    for name in ("gpu_qualification", "independent_core_restore"):
        if name in binding:
            raise ValueError("FE_QUAL_NEW_QUALIFICATION_MUST_NOT_REUSE_A_PRIOR_PASS")
    return binding, proof
