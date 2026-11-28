"""Queue finite1K then5K segments with native PBS afterok dependencies.

The original PBS Journal/admission is reused. Prospective parent identity is
known now; its terminal, complete seal and ledger must pass in the worker.
"""
import argparse
from contextlib import closing
import json,os,shlex,subprocess,tempfile,time
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import PROJECT,SERVER,admit
from v71_frozen_qual_admission import REVIEW,DEADLINE,checked,read,sha
from v71_frozen_long_worker import SCOPE


def ref(path):return dict(path=str(path),sha256=sha(path))


def submit(stage,producer,output,end,execution_commit):
    if output.exists()or output.parent!=stage:raise ValueError("Reconcile existing or unknown segment")
    require=lambda x,s:None if x else(_ for _ in()).throw(ValueError(s))
    require(end in(1000,5000),"Finite requested endpoint")
    start,budget,name=(250,10800,"slav71fe1k")if end==1000 else(1000,32400,"slav71fe5k")
    request=read(stage/"LONG_AUTHORIZATION.json")
    require(request["cumulative_FE_step_cap"]==5000 and request["effective_formal_cap"]==10100
        and request["engineering_cap"]==26 and request["extra_continuation_updates_above_original250"]==4750,
        "Do not expand beyond the user's specific long request")
    original=read(stage/"ORIGINAL_QUALIFICATION_BINDING.json")
    with closing(OwnerLock(Path(original["source_pair"]).parent/"SUBMIT.lock")):
        release=read(producer/"RELEASE.json");job=release["job"];source_binding=read(producer/"BINDING.json")
        require(source_binding["end_step"]==start,"Wrong known producer endpoint")
        row=native(job)
        require(row["Job_Owner"].split("@")[0]==os.environ["USER"] and row["project"]==PROJECT
            and row["job_state"]in("R","Q","H","W","F")
            and(row["job_state"]!="F"or row["Exit_status"]==0),"Unknown/unhealthy producer cannot be chained")
        if end==5000:
            require(source_binding["scope"]==SCOPE,"5K must continue the registered1K segment")
            allowed=[job,source_binding["producer"]["job"]]
        else:allowed=[job]
        active=subprocess.check_output([str(PBS/"qselect"),"-q",f"@{SERVER}","-u",os.environ["USER"]],text=True,timeout=45).split()
        require(set(active)<=set(allowed),"Unrelated active owner or unknown task; do not duplicate")
        prior=read(producer/"INTENT.json")["prior_upper_gpu_s"]+release["reserved_s"]
        repair=read(stage/"CUDA_VISIBILITY_REPAIR_ACTUAL.json")
        require(repair["all_previous_jobs_terminal"]and repair["actual_new_training_updates"]==0
            and repair["source250_complete"]and repair["known_working_host"]=="hopper-15",
            "Reconcile the zero-update interruption before any replacement")
        prior=max(prior,repair["conservative_prior_upper_gpu_s"])
        require(prior+budget<=320*3600 and time.time()+budget+900<DEADLINE,"Original GPU/deadline ceiling")
        bank=read(stage/"LONG_BANK_ACTUAL.json")
        require(bank["scope"]==SCOPE and sha(stage/"LONG_BANK.npz")==bank["bank_sha256"]
            and bank["first250_LR_and_comparison_unchanged"],"Actual frozen long bank required")
        grant=project_grant(budget);output.mkdir(mode=0o700);write_once(output/"GRANT.json",grant)
        # Reserve all three known segments together, including one overlap
        # checkpoint in each, against real account-scoped df capacity.
        bound=7131860173;slots=6 if end==1000 else 11
        available=int(subprocess.check_output(["df","-B1","--output=avail",str(output)],text=True).splitlines()[-1])
        require(available>slots*bound,"All in-flight complete-state reservations must fit")
        with tempfile.TemporaryFile(dir=output)as f:os.posix_fallocate(f.fileno(),0,64*1024**2);os.fsync(f.fileno())
        write_once(output/"WRITE_CAPACITY.json",dict(account_df_available_bytes=available,
            all_inflight_checkpoint_slots=slots,checkpoint_bytes=bound,planned_bytes=slots*bound,write_probe_bytes=64*1024**2))
        ledger=dict(prior_complete_formal_updates=5100,original250_reserved=250,
            this_segment_reserved=end-start,prior_FE_prefix_reserved=start,maximum_total_formal_after_segment=5100+end,
            effective_formal_cap=10100,engineering_actual=26,engineering_cap=26,new_engineering_updates=0,
            scientific_parent_unfinished_at_submission=row["job_state"]!="F",only_native_PBS_afterok=True)
        write_once(output/"RESOURCE_LEDGER.json",ledger)
        binding=dict(scope=SCOPE,reviewed_plan=REVIEW,start_step=start,end_step=end,formal_updates=end-start,
            engineering_updates=0,producer=dict(capsule=str(producer),job=job,binding_sha256=sha(producer/"BINDING.json"),step=start),
            producer_terminal_and_seal="DEFERRED_MUST_VERIFY_REAL_F0_AND_COMPLETE_SEAL_BEFORE_MODEL_START",
            original_qualification_binding=ref(stage/"ORIGINAL_QUALIFICATION_BINDING.json"),
            long_bank=ref(stage/"LONG_BANK.npz"),long_bank_receipt=ref(stage/"LONG_BANK_ACTUAL.json"),
            long_authorization=ref(stage/"LONG_AUTHORIZATION.json"),site_grant=ref(output/"GRANT.json"),
            checkpoint_bytes=bound,source_execution_commit=execution_commit,budget_seconds=budget)
        binding.update(execution_host="hopper-15",placement_repair=ref(stage/"CUDA_VISIBILITY_REPAIR_ACTUAL.json"))
        write_once(output/"BINDING.json",binding)
        files=set(p for p in stage.rglob("*")if p.is_file()and output not in p.parents
            and not any(x.name.startswith("SEGMENT-")for x in p.parents if x!=stage))
        files.update([output/"BINDING.json",output/"GRANT.json",output/"RESOURCE_LEDGER.json",output/"WRITE_CAPACITY.json",producer/"BINDING.json"])
        with(output/"INPUTS.sha256").open("x")as f:f.writelines(f"{sha(p)}  {p}\n"for p in sorted(files))
        lines=(producer/"job.pbs").read_text().splitlines()
        lines=[line for line in lines if not line.startswith("#PBS -W depend=")]
        for prefix,value in {"#PBS -N ":f"#PBS -N {name}","#PBS -l walltime=":f"#PBS -l walltime={budget//3600:02d}:00:00",
            "#PBS -l select=":"#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB:host=hopper-15",
            "#PBS -o ":f"#PBS -o {output/'stdout.log'}","#PBS -e ":f"#PBS -e {output/'stderr.log'}",
            "cd ":"cd "+shlex.quote(str(output))}.items():
            i,=[i for i,line in enumerate(lines)if line.startswith(prefix)];lines[i]=value
        i=next(i for i,line in enumerate(lines)if line.startswith("set -e"))
        lines.insert(i,"#PBS -W depend=afterok:"+job)
        i,=[i for i,line in enumerate(lines)if line.startswith("export PYTHONPATH=")]
        search,=shlex.split(lines[i].split("=",1)[1]);lines[i]="export PYTHONPATH="+shlex.quote(str(stage)+":"+search)
        command,=[line for line in lines if line.startswith("exec ")];_,python,*_=shlex.split(command)
        i=next(i for i,line in enumerate(lines)if line.startswith("sha256sum "))
        lines=lines[:i]+["sha256sum --status -c INPUTS.sha256", "sha256sum --status -c "+shlex.quote(str(Path(original["source_pair"])/"INPUTS.sha256")),
            "exec "+shlex.join([python,"-Bu",str(stage/"v71_frozen_long_worker.py"),str(output)])]
        script=output/"job.pbs";script.open("x").write("\n".join(lines)+"\n");subprocess.run(["bash","-n",str(script)],check=True)
        intent=dict(scope=SCOPE,plan=REVIEW,name=name,formal_updates=end-start,engineering_updates=0,
            prior_formal_updates=5100+start,prior_engineering_updates=26,prior_upper_gpu_s=prior,budget_seconds=budget,
            prior_formal_updates_are_conditional_producer_prefix_reservations=True,
            binding_sha256=sha(output/"BINDING.json"),program_sha256=sha(script),inputs_sha256=sha(output/"INPUTS.sha256"),
            source_execution_commit=execution_commit,expected_end_step=end,dependency_afterok=job)
        from v71_hopper_host_contract import selected_host_contract
        with selected_host_contract(binding["execution_host"]):
            identifier=admit(output,intent,script,name,budget,grant)
        actual=native(identifier)
        require("afterok:"+job in actual.get("depend",""),"PBS must retain the real registered parent dependency")
        print(json.dumps(dict(job=identifier,capsule=str(output),binding_sha256=sha(output/"BINDING.json"),
            start_step=start,end_step=end,formal_updates_reserved=end-start,afterok=job,engineering_updates=0,
            PBS_state=actual["job_state"],PBS_dependency=actual.get("depend"))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in("stage","producer","output"):p.add_argument(key,type=Path)
    p.add_argument("end",type=int);p.add_argument("execution_commit")
    os.umask(0o077);submit(**vars(p.parse_args()))
