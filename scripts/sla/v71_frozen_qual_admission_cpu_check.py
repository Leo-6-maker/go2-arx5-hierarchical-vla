"""Pure-record negative tests; this creates no production allocation or model."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from v71_frozen_qual_admission import (
    DEADLINE, INHERITED, OPTIMIZER_SCOPE, R4, REVIEW, SCOPE, SOURCE_BANK, validate,
)


def run():
    binding = dict(scope=SCOPE, optimizer_scope=OPTIMIZER_SCOPE, reviewed_plan=REVIEW,
        inherited_plan=INHERITED, engineering_updates=2, formal_updates=0, end_step=2,
        r4_receipt=R4, source_bank_sha256=SOURCE_BANK, run_id="SYNTHETIC_RECORD_ONLY",
        reuse_engineering_endpoint_as_formal_parent=False,
        initial_output_tolerance=dict(absolute=1e-6, relative=2e-5),
        strict_serial_parallel_gradient_equivalence_gate=False)
    grant = dict(source="USER_EXPLICIT_ENGINEERING_ALLOCATION", status="ALLOCATED", scope=SCOPE,
        run_id=binding["run_id"], maximum_new_updates=2, authorizing_message_id="SYNTHETIC_FIXTURE",
        authorizing_message_sha256="0"*64, expiry_epoch=DEADLINE, effective_engineering_cap=26)
    ledger = dict(engineering_actual=24, engineering_cap=26,
        engineering_reservations=[dict(run_id=binding["run_id"], updates=2)],
        unreconciled_updates=0, unknown_active_jobs=False, reconciled_sgt="FIXTURE_NOT_A_SITE_RECEIPT")
    now = DEADLINE-3600
    assert validate(binding, grant, ledger, now=now)["engineering_updates"] == 2
    checks = []
    def reject(name, change, index):
        records = deepcopy([binding, grant, ledger]); change(records[index])
        try: validate(*records, now=now)
        except ValueError: checks.append(name)
        else: raise AssertionError(name)
    reject("exhausted24", lambda d:d.update(engineering_cap=24), 2)
    reject("plan_is_not_auth", lambda d:d.update(source="PLAN_ONLY_NO_NEW_AUTHORITY_OR_RUNTIME"), 1)
    reject("CPU_receipt_is_not_auth", lambda d:d.update(source="SYNTHETIC_CPU_PASS"), 1)
    reject("wrong_scope", lambda d:d.update(scope="C1"), 1)
    reject("other_run", lambda d:d.update(run_id="OTHER"), 1)
    reject("no_reservation", lambda d:d.update(engineering_reservations=[]), 2)
    reject("overbooked", lambda d:d["engineering_reservations"].append(dict(run_id="OTHER",updates=1)), 2)
    reject("unknown_job", lambda d:d.update(unknown_active_jobs=True), 2)
    reject("unreconciled_update", lambda d:d.update(unreconciled_updates=1), 2)
    reject("three_updates", lambda d:d.update(engineering_updates=3), 0)
    reject("changed_bank", lambda d:d.update(source_bank_sha256="f"*64), 0)
    reject("formal_parent_from_qual", lambda d:d.update(reuse_engineering_endpoint_as_formal_parent=True), 0)
    reject("expired", lambda d:d.update(expiry_epoch=now-1), 1)
    reject("silent_new_tolerance", lambda d:d.update(initial_output_tolerance=dict(absolute=.1,relative=.1)), 0)
    # Run the actual worker CLI without an authority reference.  The default
    # local Python need not contain JAX/model packages: the authority rejection
    # must occur before it attempts to import either.
    with TemporaryDirectory(prefix="v71-fe-admission-negative-") as folder:
        root=Path(folder)
        raw=(json.dumps(binding)+"\n").encode()
        (root/"BINDING.json").write_bytes(raw)
        (root/"INTENT.json").write_text(json.dumps(dict(binding_sha256=hashlib.sha256(raw).hexdigest())))
        p=subprocess.run([sys.executable,str(Path(__file__).with_name("v71_frozen_qual_worker.py")),"qualify",str(root)],
                         capture_output=True,text=True,check=False)
        assert p.returncode != 0 and "FE_QUAL_BLOCKED_AUTH_REAL_NEW_ALLOCATION_REQUIRED" in p.stderr
        assert not (root/"START.json").exists() and not list(root.glob("UPDATE*"))
        checks.append("actual_worker_CLI_missing_authority_rejected_before_model_import_or_effect")
    print(dict(status="SYNTHETIC_ADMISSION_RECORD_CPU_CHECK_PASS_NOT_AUTHORITY_OR_GPU_QUALIFICATION",
        negative_checks=checks, real_allocations=0, model_loads=0, optimizer_updates=0))


if __name__ == "__main__":
    run()
