"""Submit the original250 candidate after actual fixed-plan gate closure."""
from contextlib import closing
import argparse,json,os,shlex,subprocess,tempfile,time
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import PROJECT,SERVER,admit
from v71_frozen_qual_admission import DEADLINE,REVIEW,read,sha
from v7_frozen_expert_formal import SCOPE,admission

NAME="slav71fe250";BUDGET=7200


def ref(p):return dict(path=str(p),sha256=sha(p))


def submit(stage,preceding,original,control,output,execution_commit):
    if output.exists()or output.parent!=stage:raise ValueError("Existing/unknown formal capsule: reconcile")
    with closing(OwnerLock(original.parent/"SUBMIT.lock")):
        old=read(preceding/"INTENT.json");release=read(preceding/"RELEASE.json");previous=native(release["job"])
        if not(previous["job_state"]=="F"and previous["Exit_status"]==0
            and previous["project"]==PROJECT and previous["Job_Owner"].split("@")[0]==os.environ["USER"]):
            raise ValueError("Previous actual restore job is unresolved")
        active=subprocess.check_output([str(PBS/"qselect"),"-q",f"@{SERVER}","-u",os.environ["USER"]],text=True,timeout=45).split()
        if active:raise ValueError("Existing training owner, do not duplicate")
        prior=old["prior_upper_gpu_s"]+release["reserved_s"]
        if prior+BUDGET>320*3600 or time.time()+BUDGET+900>=DEADLINE:raise ValueError("Original GPU/time ceiling")
        grant=project_grant(BUDGET);output.mkdir(mode=0o700);write_once(output/"GRANT.json",grant)
        ledger=dict(engineering_actual=26,engineering_cap=26,new_engineering_updates=0,
            formal_actual=5100,formal_cap=8000,formal_reserved=250,
            reservation_scope="ORIGINAL_FE250_ONLY_NO_LONG_EXTENSION_IMPLIED",unknown_active_jobs=False)
        write_once(output/"RESOURCE_LEDGER.json",ledger)
        bound=7131860173
        free=int(subprocess.check_output(["df","-B1","--output=avail",str(output)],text=True).splitlines()[-1])
        if free<=3*bound:raise ValueError("Personal account checkpoint reserve insufficient")
        with tempfile.TemporaryFile(dir=output)as f:os.posix_fallocate(f.fileno(),0,64*1024**2);os.fsync(f.fileno())
        write_once(output/"WRITE_CAPACITY.json",dict(account_df_available_bytes=free,checkpoint_bytes=bound,
            reserved_bytes=3*bound,write_probe_bytes=64*1024**2))
        binding=dict(scope=SCOPE,reviewed_plan=REVIEW,end_step=250,formal_updates=250,engineering_updates=0,
            gpu_qualification=ref(stage/"QUALIFICATION_REVIEW.json"),independent_core_restore=ref(stage/"CORE_CLOSURE.json"),
            qualification_review_manifest=ref(stage/"REVIEW_MANIFEST.json"),
            qualification_review_transport=ref(stage/"EVIDENCE_TRANSPORT.json"),
            source_pair=str(original),source_pair_binding_sha256=sha(original/"BINDING.json"),
            source_control_500_terminal_sha256=sha(original/"CONTROL_NEUTRAL/TERMINAL.json"),
            control_250=dict(path=str(control),terminal_sha256=sha(control/"TERMINAL.json")),
            unchanged_model_paths=True,reuse_control_250=True,site_grant=ref(output/"GRANT.json"),
            checkpoint_bytes=bound,source_execution_commit=execution_commit,budget_seconds=BUDGET,
            resource_ledger=ref(output/"RESOURCE_LEDGER.json"),fresh_R4_not_engineering_checkpoint=True)
        admission(binding);write_once(output/"BINDING.json",binding)
        files=set(p for p in stage.rglob("*")if p.is_file()and output not in p.parents)
        files.update([output/"GRANT.json",output/"BINDING.json",output/"RESOURCE_LEDGER.json",output/"WRITE_CAPACITY.json",
            original/"INPUTS.sha256",original/"BINDING.json",control/"TERMINAL.json",control/"BINDING.json"])
        with(output/"INPUTS.sha256").open("x")as f:f.writelines(f"{sha(p)}  {p}\n"for p in sorted(files))
        lines=(preceding/"job.pbs").read_text().splitlines()
        for prefix,value in {"#PBS -N ":f"#PBS -N {NAME}","#PBS -l walltime=":"#PBS -l walltime=02:00:00",
            "#PBS -o ":f"#PBS -o {output/'stdout.log'}","#PBS -e ":f"#PBS -e {output/'stderr.log'}",
            "cd ":"cd "+shlex.quote(str(output))}.items():
            i,=[i for i,line in enumerate(lines)if line.startswith(prefix)];lines[i]=value
        i,=[i for i,line in enumerate(lines)if line.startswith("export PYTHONPATH=")]
        search,=shlex.split(lines[i].split("=",1)[1]);lines[i]="export PYTHONPATH="+shlex.quote(str(stage)+":"+search)
        command,=[line for line in lines if line.startswith("exec ")];_,python,*_=shlex.split(command)
        start=next(i for i,line in enumerate(lines)if line.startswith("sha256sum "))
        lines=lines[:start]+["sha256sum --status -c INPUTS.sha256","sha256sum --status -c "+shlex.quote(str(original/"INPUTS.sha256")),
            "exec "+shlex.join([python,"-Bu",str(stage/"v7_frozen_expert_formal.py"),str(output)])]
        script=output/"job.pbs";script.open("x").write("\n".join(lines)+"\n");subprocess.run(["bash","-n",str(script)],check=True)
        intent=dict(scope=SCOPE,plan=REVIEW,name=NAME,formal_updates=250,engineering_updates=0,
            prior_formal_updates=5100,prior_engineering_updates=26,prior_upper_gpu_s=prior,budget_seconds=BUDGET,
            binding_sha256=sha(output/"BINDING.json"),program_sha256=sha(script),inputs_sha256=sha(output/"INPUTS.sha256"),
            source_execution_commit=execution_commit,expected_end_step=250)
        job=admit(output,intent,script,NAME,BUDGET,grant)
        print(json.dumps(dict(job=job,capsule=str(output),binding_sha256=sha(output/"BINDING.json"),
            formal_updates_reserved=250,engineering_updates=0,save_steps=[100,250])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("stage","preceding","original","control","output"):p.add_argument(key,type=Path)
    p.add_argument("execution_commit");os.umask(0o077);submit(**vars(p.parse_args()))
