"""Finite zero-update H200 restore readback of the already executed FE two steps.

The original failed terminal is immutable.  This obtains a real next-input
witness without repeating either update or silently admitting formal training.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from v71_frozen_qual_admission import DEADLINE,REVIEW,SCOPE,checked,read,sha

RESTORE_SCOPE="V71_FE_CLOSED_STEP2_ZERO_UPDATE_RESTORE_V1"
NAME="slav71ferestore"
BUDGET=3600


def require(value,reason):
    if not value:raise ValueError(reason)


def ref(path):return dict(path=str(path),sha256=sha(path))


def source(binding):
    terminal=read(checked(binding["source_terminal"]))
    original=read(checked(binding["source_binding"]))
    closed=read(checked(binding["closed_usage"]))
    seal=read(checked(binding["source_checkpoint_seal"]))
    require(binding["scope"]==RESTORE_SCOPE and binding["reviewed_plan"]==REVIEW
        and binding["engineering_updates"]==binding["formal_updates"]==0
        and terminal["scope"]==SCOPE and terminal["status"]=="GPU_QUALIFICATION_FAILED"
        and terminal["actual_engineering_model_updates"]==2
        and terminal["binding_sha256"]==binding["source_binding"]["sha256"]
        and terminal["checkpoint_seal_sha256"]==binding["source_checkpoint_seal"]["sha256"]
        and seal["step"]==2 and closed["engineering_actual"]==closed["engineering_cap"]==26
        and closed["unknown_updates"]==0 and closed["pbs_state"]=="F"
        and original["engineering_updates"]==2 and original["formal_updates"]==0,
        "Require the actual closed two-update qualification, with no new update authority")
    return original,terminal,seal


def worker(capsule):
    binding=read(capsule/"BINDING.json")
    original,terminal,seal=source(binding)
    require(not(capsule/"START.json").exists(),"Do not restart an existing or unknown restore")
    from scripts.pi0292.durable import OwnerLock,write
    from v4_main250_hopper import allocation
    from v62_source_admission import award
    import jax
    with closing(OwnerLock(capsule/"OWNER.lock")):
        site=allocation();site["project_award"]=award(binding,capsule,site)
        require(jax.default_backend()=="gpu" and len(jax.local_devices())==1
            and"H200"in jax.local_devices()[0].device_kind,"Allocated H200 required")
        require(time.time()<min(site["deadline"],DEADLINE)-900,"Original save reserve")
        write(capsule/"START.json",dict(site,scope=RESTORE_SCOPE,optimizer_updates_allowed=0))
        from v71_frozen_qual_worker import make_learner,code_identity
        from v7_frozen_expert_checkpoint import restore
        from v7_full_model_qualification import input_evidence
        code=code_identity(original)
        learner,model=make_learner(original)
        def forbidden(*args,**kwargs):raise AssertionError("ZERO_UPDATE_RESTORE_FORBIDS_OPTIMIZER_OR_LEARNER_UPDATE")
        learner.apply=forbidden;learner.update=forbidden
        with closing(learner):
            actual=restore(learner,Path(binding["source_checkpoint"]),seal,model["inventory"],model["initial_shared_sha256"])
            next_input=input_evidence(learner,2)
            write(capsule/"RESTORED-NEXT-INPUTS.json",dict(row=2,next_step=3,actual=next_input,
                lr=float(learner.rates[2]),domain_cursors={k:2*v for k,v in learner.batch_by_domain.items()}))
            write(capsule/"ACTUAL.json",dict(scope=RESTORE_SCOPE,status="ZERO_UPDATE_H200_COMPLETE_RESTORE_AND_NEXT_INPUT_PASS",
                source_terminal_sha256=binding["source_terminal"]["sha256"],
                source_binding_sha256=binding["source_binding"]["sha256"],
                checkpoint_seal_sha256=binding["source_checkpoint_seal"]["sha256"],restore=actual,
                next_input_sha256=sha(capsule/"RESTORED-NEXT-INPUTS.json"),runtime_code=code,
                optimizer_invocations=0,new_engineering_updates=0,new_formal_updates=0,
                model_forward_calls=0,physics_integrations=0,original_failure_preserved=True,
                qualification_promoted=False,formal250_admitted=False))


def submit(stage,prior,output,execution_commit):
    from scripts.pi0292.durable import OwnerLock
    from scripts.sla.hopper_parent_custody import write_once
    from hopper_pbs import PBS,native,project_grant
    from v6_dual_source_submit import admit,PROJECT,SERVER
    require(not output.exists() and output.parent==stage,"Existing restore capsule must be reconciled")
    require(time.time()+BUDGET+900<DEADLINE,"Original deadline")
    with closing(OwnerLock(prior.parent/"SUBMIT.lock")):
        closed=read(prior/"CLOSED_USAGE_ACTUAL.json");previous=native(closed["job"])
        require(previous["job_state"]=="F"and previous["Exit_status"]==1
            and previous["project"]==PROJECT and previous["Job_Owner"].split("@")[0]==os.environ["USER"],
            "Reconcile actual previous job")
        active=subprocess.check_output([str(PBS/"qselect"),"-q",f"@{SERVER}","-u",os.environ["USER"]],text=True,timeout=45).split()
        require(not active,"Keep one healthy/unknown training owner")
        prior_upper=closed["cumulative_upper_gpu_s"]
        require(prior_upper+BUDGET<=320*3600,"Original GPU-hour ceiling")
        grant=project_grant(BUDGET);output.mkdir(mode=0o700)
        write_once(output/"GRANT.json",grant)
        binding=dict(scope=RESTORE_SCOPE,reviewed_plan=REVIEW,engineering_updates=0,formal_updates=0,
            source_terminal=ref(prior/"GPU-TERMINAL.json"),source_binding=ref(prior/"BINDING.json"),
            source_checkpoint_seal=ref(prior/"STEP0002_SEALED.json"),source_checkpoint=str(prior/"STEP0002"),
            closed_usage=ref(prior/"CLOSED_USAGE_ACTUAL.json"),site_grant=ref(output/"GRANT.json"),
            execution_commit=execution_commit,qualification_original_failed=True)
        source(binding);write_once(output/"BINDING.json",binding)
        with(output/"INPUTS.sha256").open("x")as f:
            files=[stage/"v71_frozen_restore.py",output/"BINDING.json",output/"GRANT.json",prior/"INPUTS.sha256"]
            files += [Path(binding[k]["path"])for k in ("source_terminal","source_binding","source_checkpoint_seal","closed_usage")]
            f.writelines(f"{sha(p)}  {p}\n"for p in files)
        lines=(prior/"job.pbs").read_text().splitlines()
        for prefix,value in {"#PBS -N ":f"#PBS -N {NAME}","#PBS -o ":f"#PBS -o {output/'stdout.log'}",
                "#PBS -e ":f"#PBS -e {output/'stderr.log'}","cd ":"cd "+shlex.quote(str(output))}.items():
            i,=[i for i,line in enumerate(lines)if line.startswith(prefix)];lines[i]=value
        i,=[i for i,line in enumerate(lines)if line.startswith("export PYTHONPATH=")]
        search,=shlex.split(lines[i].split("=",1)[1]);lines[i]="export PYTHONPATH="+shlex.quote(str(stage)+":"+search)
        command,=[line for line in lines if line.startswith("exec ")];_,python,*_=shlex.split(command)
        start=next(i for i,line in enumerate(lines)if line.startswith("sha256sum "))
        lines=lines[:start]+["sha256sum --status -c INPUTS.sha256","sha256sum --status -c "+shlex.quote(str(prior/"INPUTS.sha256")),
            "exec "+shlex.join([python,"-Bu",str(stage/"v71_frozen_restore.py"),"worker",str(output)])]
        script=output/"job.pbs";script.open("x").write("\n".join(lines)+"\n")
        subprocess.run(["bash","-n",str(script)],check=True)
        intent=dict(scope=RESTORE_SCOPE,plan=REVIEW,name=NAME,engineering_updates=0,formal_updates=0,
            prior_engineering_updates=26,prior_formal_updates=5100,prior_upper_gpu_s=prior_upper,budget_seconds=BUDGET,
            binding_sha256=sha(output/"BINDING.json"),program_sha256=sha(script),inputs_sha256=sha(output/"INPUTS.sha256"),
            source_execution_commit=execution_commit,expected_end_step=2,read_only_checkpoint=True)
        job=admit(output,intent,script,NAME,BUDGET,grant)
        print(json.dumps(dict(job=job,capsule=str(output),binding_sha256=sha(output/"BINDING.json"),new_model_updates=0)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("worker");a.add_argument("capsule",type=Path)
    b=sub.add_parser("submit")
    for key in ("stage","prior","output"):b.add_argument(key,type=Path)
    b.add_argument("execution_commit")
    args=vars(p.parse_args());mode=args.pop("mode");os.umask(0o077)
    if mode=="worker":worker(**args)
    else:submit(**args)
