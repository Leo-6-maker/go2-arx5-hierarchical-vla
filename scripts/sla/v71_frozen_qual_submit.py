"""Register the separately authorized FE two-update capsule using existing PBS admission.

No scheduler or new ledger service is created.  Existing immutable B6 settlement,
the exact user reply, a live project grant and the original Journal/once path
are the authority/effect boundaries.  An existing output is never resubmitted.
"""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

from hopper_pbs import PBS, native, project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import PROJECT, SERVER, admit
from v71_frozen_qual_admission import (
    DEADLINE, INHERITED, OPTIMIZER_SCOPE, R4, REVIEW, SCOPE, SOURCE_BANK,
    checked, read, sha, validate,
)


NAME = "slav71fequal"
BUDGET = 3600
PRIOR_JOB = "739007.hopper-m-02"
SOURCE_BINDING = "5624b9e1226b10389f62908d1ef7959812183895452c89ac1a95fa7952360e09"
PRIOR_BINDING = "f1a32d154461e24c5a2358ae2989e0a8c67b372afd48b9ad57d6d774932c25b1"
QUESTION_ID = '["request_user_input_async","call_89bd13ca295d49b697c0b98c5bee60e9",0]'
RUNTIME = {
    "v4_long_engine": "bb9a12ea3d7418e166b7c6c9140ced1048fa40492f041a33098e5865b91dba91",
    "v4_long_probe": "7eff2104ee0a4cdca94b8c7906962f2d5ab7f402f7dd76cd2284978daab00819",
    "v7_full_model_paths": "3ee7d61f40f61ccfb0639891b43f42b8dbdc620dc438b1f0b4ad4610f046301a",
    "v7_frozen_expert_optimizer": "2dd14f6fb112b1ca62e44f004a8c5884f1717f09d5dd106989535356676a407d",
    "v7_frozen_expert_checkpoint": "010388961a5d997a9eab5f306b6070de0433dae07a755513adb54cc1efbf976c",
    "v65_recovery_worker": "49a546a8b98012326dc0f75be05630fc7d9d9883f773733640fec9752821a5df",
}


def ref(path):
    return dict(path=str(path), sha256=sha(path))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def submit(stage, preceding, source_pair, output, execution_commit):
    require(len(execution_commit) == 40, "Require actual committed execution identity")
    require(not output.exists() and output.parent == stage and os.environ["USER"] == "e1192548",
            "Existing/unknown capsule must be reconciled, never resubmitted")
    require(time.time() + BUDGET + 900 < DEADLINE, "Original save deadline cannot cover allocation")
    # Reuse the original pair's submission owner; the worker uses its original
    # capsule owner and the existing PBS verifier after allocation.
    with closing(OwnerLock(source_pair.parent / "SUBMIT.lock")):
        require(not output.exists(), "Concurrent capsule creation")
        source = read(checked(dict(path=str(source_pair / "BINDING.json"), sha256=SOURCE_BINDING)))
        old = read(checked(dict(path=str(preceding / "BINDING.json"), sha256=PRIOR_BINDING)))
        terminal = read(preceding / "TERMINAL.json")
        release = read(preceding / "RELEASE.json")
        prior_intent = read(preceding / "INTENT.json")
        require(release["job"] == PRIOR_JOB and terminal["status"] == "PAIR_COMPLETE"
                and terminal["interval_updates"] == 300 and terminal["engineering_updates"] == 0
                and old["prior_engineering_updates"] == 24 and old["prior_formal_updates"] + 300 == 5100,
                "Actual existing update ledger no longer matches fixed baseline")
        prior_row = native(PRIOR_JOB)
        require(prior_row["job_state"] == "F" and prior_row["Exit_status"] == 0
                and prior_row["project"] == PROJECT and prior_row["Job_Owner"].split("@")[0] == os.environ["USER"],
                "Prior actual owner/terminal is not reconciled")
        active = subprocess.check_output([str(PBS / "qselect"), "-q", f"@{SERVER}", "-u", os.environ["USER"]],
                                        text=True, timeout=45).split()
        require(not active, "Preserve healthy or unknown owner; do not submit another training job")
        history = subprocess.check_output([str(PBS / "qselect"), "-x", "-q", f"@{SERVER}", "-u", os.environ["USER"]],
                                         text=True, timeout=45).split()
        require(history and max(int(job.split(".")[0]) for job in history) == 739007,
                "New scheduler history must be reconciled before new update reservation")
        prior = prior_intent["prior_upper_gpu_s"] + release["reserved_s"]
        require(prior == 471600 and prior + BUDGET <= 320 * 3600, "Original cumulative GPU allowance")
        require(source["bank"]["sha256"] == SOURCE_BANK and source["r4_receipt"] == R4,
                "Qualification must preserve original inputs and fresh R4")
        authority = read(stage / "USER-AUTHORIZATION.json")
        require(authority["questionItemId"] == QUESTION_ID
                and authority["answer"] == "批准仅追加这2次工程更新",
                "Require actual narrowly scoped user reply")
        grant = project_grant(BUDGET)
        require(grant["account"] == os.environ["USER"], "Project grant owner changed")
        runtime_files = {}
        for name, digest in RUNTIME.items():
            spec = importlib.util.find_spec(name)
            require(spec is not None and sha(spec.origin) == digest, "Runtime ABI changed: " + name)
            runtime_files[name] = Path(spec.origin)
        output.mkdir(mode=0o700)
        # Account-scoped df output is more conservative than the shared mount's
        # statvfs capacity.  No cleanup is performed to satisfy this check.
        df = subprocess.check_output(["df", "-B1", "--output=avail", str(output)], text=True)
        available = int(df.splitlines()[-1].strip())
        checkpoint_bytes = old["checkpoint_bytes"]
        require(available > 3 * checkpoint_bytes, "Insufficient actual complete-state reserve")
        with tempfile.TemporaryFile(dir=output) as trial:
            os.posix_fallocate(trial.fileno(), 0, 64 * 1024**2)
            os.fsync(trial.fileno())
        write_once(output / "WRITE_CAPACITY.json", dict(df_available_bytes=available,
            checkpoint_bytes=checkpoint_bytes, reserved_bytes=3*checkpoint_bytes,
            write_probe_bytes=64*1024**2, scope="ACCOUNT_SCOPED_DF_AND_REAL_WRITE_PROBE"))
        write_once(output / "GRANT.json", grant)
        write_once(output / "ENGINEERING_ALLOCATION.json", dict(source="USER_EXPLICIT_ENGINEERING_ALLOCATION",
            scope=SCOPE, status="ALLOCATED", run_id=output.name, maximum_new_updates=2,
            authorizing_message_sha256=sha(stage / "USER-AUTHORIZATION.json"), authorizing_message_id=QUESTION_ID,
            effective_engineering_cap=26, expiry_epoch=DEADLINE))
        write_once(output / "RESOURCE_LEDGER.json", dict(engineering_actual=24, engineering_cap=26,
            engineering_reservations=[dict(run_id=output.name, updates=2)],
            formal_actual=5100, formal_cap=8000, student_actual=46, student_cap=50,
            Recovery_actual=17, Recovery_cap=20, Recovery_reserved_for_new_student=2,
            unreconciled_updates=0, unknown_active_jobs=False,
            reconciled_sgt=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            prior_terminal=ref(preceding / "TERMINAL.json"), prior_binding=ref(preceding / "BINDING.json"),
            prior_intent=ref(preceding / "INTENT.json"), prior_release=ref(preceding / "RELEASE.json"),
            prior_upper_gpu_s=prior, reserved_gpu_s=BUDGET, own_active_jobs=active,
            latest_scheduler_job=PRIOR_JOB, authorization_amendment_only="Engineering24_to26_FE_only"))
        binding = dict(scope=SCOPE, optimizer_scope=OPTIMIZER_SCOPE, reviewed_plan=REVIEW,
            inherited_plan=INHERITED, run_id=output.name, engineering_updates=2, formal_updates=0, end_step=2,
            r4_receipt=R4, source_bank_sha256=SOURCE_BANK, source_pair=str(source_pair),
            source_pair_binding_sha256=SOURCE_BINDING, source_execution_commit=execution_commit,
            runtime_module_sha256=RUNTIME, checkpoint_bytes=checkpoint_bytes, budget_seconds=BUDGET,
            engineering_allocation=ref(output / "ENGINEERING_ALLOCATION.json"),
            resource_ledger=ref(output / "RESOURCE_LEDGER.json"), site_grant=ref(output / "GRANT.json"),
            reuse_engineering_endpoint_as_formal_parent=False,
            initial_output_tolerance=dict(absolute=1e-6, relative=2e-5),
            strict_serial_parallel_gradient_equivalence_gate=False)
        validate(binding, read(output / "ENGINEERING_ALLOCATION.json"), read(output / "RESOURCE_LEDGER.json"))
        write_once(output / "BINDING.json", binding)
        files = set(stage.glob("*.py")) | set(runtime_files.values()) | {
            stage / "USER-AUTHORIZATION.json", output / "BINDING.json", output / "GRANT.json",
            output / "ENGINEERING_ALLOCATION.json", output / "RESOURCE_LEDGER.json",
            output / "WRITE_CAPACITY.json", source_pair / "BINDING.json", source_pair / "INPUTS.sha256"}
        files.update(checked(source[key]) for key in ("data", "manifest", "bank", "context", "qualification_input"))
        with (output / "INPUTS.sha256").open("x") as stream:
            stream.writelines(f"{sha(p)}  {p}\n" for p in sorted(files))
        lines = (preceding / "job.pbs").read_text().splitlines()
        for prefix, replacement in {
            "#PBS -N ": f"#PBS -N {NAME}", "#PBS -l walltime=": "#PBS -l walltime=01:00:00",
            "#PBS -o ": f"#PBS -o {output/'stdout.log'}", "#PBS -e ": f"#PBS -e {output/'stderr.log'}",
            "cd ": "cd " + shlex.quote(str(output)),
        }.items():
            index, = [i for i,line in enumerate(lines) if line.startswith(prefix)]
            lines[index] = replacement
        index, = [i for i,line in enumerate(lines) if line.startswith("export PYTHONPATH=")]
        search, = shlex.split(lines[index].split("=",1)[1])
        lines[index] = "export PYTHONPATH=" + shlex.quote(f"{stage}:{search}")
        old_command, = [line for line in lines if line.startswith("exec ")]
        _, python, *_ = shlex.split(old_command)
        check_index = next(i for i,line in enumerate(lines) if line.startswith("sha256sum "))
        lines = lines[:check_index] + ["sha256sum --status -c INPUTS.sha256",
            "sha256sum --status -c " + shlex.quote(str(source_pair / "INPUTS.sha256")),
            "exec " + shlex.join([python, "-Bu", str(stage / "v71_frozen_qual_worker.py"), "qualify", str(output)])]
        script = output / "job.pbs"
        with script.open("x") as stream:
            stream.write("\n".join(lines) + "\n")
        subprocess.run(["bash", "-n", str(script)], check=True)
        intent = dict(scope=SCOPE, plan=REVIEW, inherited_plan=INHERITED, name=NAME,
            engineering_updates=2, formal_updates=0, prior_engineering_updates=24, prior_formal_updates=5100,
            prior_upper_gpu_s=prior, budget_seconds=BUDGET, binding_sha256=sha(output / "BINDING.json"),
            program_sha256=sha(script), inputs_sha256=sha(output / "INPUTS.sha256"),
            source_execution_commit=execution_commit, expected_end_step=2)
        identifier = admit(output, intent, script, NAME, BUDGET, grant)
        print(json.dumps(dict(job=identifier, capsule=str(output), binding_sha256=sha(output / "BINDING.json"),
            engineering_updates_reserved=2, formal_updates=0, expected_end_step=2)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stage", "preceding", "source_pair", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("execution_commit")
    os.umask(0o077)
    submit(**vars(p.parse_args()))
