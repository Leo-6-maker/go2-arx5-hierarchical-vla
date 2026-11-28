"""One native-PBS-dependent FE continuation segment, no new engineering updates.

Read a complete known producer only after its actual F/0; preserve global
Adam/RNG/cursors and the separately registered original250 comparison.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
from v71_frozen_qual_admission import DEADLINE,REVIEW,checked,read,sha

SCOPE="V71_FE_REQUESTED_1K_5K_EXPOSURE_EXTENSION_V1"
SAVE_STEPS=(500,1000,2000,3000,4000,5000)


def require(value,reason):
    if not value:raise ValueError(reason)


def parent(binding):
    from hopper_pbs import native
    source=Path(binding["producer"]["capsule"])
    request=binding["producer"]
    actual=native(request["job"])
    require(actual["job_state"]=="F"and actual["Exit_status"]==0
        and actual["project"]=="CFP04-CF-007"and actual["Job_Owner"].split("@")[0]=="e1192548",
        "The known producer must have actually completed before restoration")
    require(sha(source/"BINDING.json")==request["binding_sha256"],"Prospective parent identity changed")
    run=source/"FROZEN_SHARED_EXPERT"if request["step"]==250 else source/"run"
    terminal=read(run/"TERMINAL.json")
    wanted="FORMAL_FROZEN_EXPERT_250_COMPLETE"if request["step"]==250 else"FE_LONG_SEGMENT_COMPLETE"
    require(terminal["status"]==wanted and terminal["updates_not_in_ledger"]==0
        and terminal["checkpoint"]["step"]==request["step"],"Producer was not a full healthy finite endpoint")
    seal_path=run/f"STEP{request['step']:04d}_SEALED.json";seal=read(seal_path)
    require(seal==terminal["checkpoint"],"Parent complete state is not the terminal's own checkpoint")
    return run,terminal,seal_path,seal


def main(capsule):
    binding=read(capsule/"BINDING.json")
    require(binding["scope"]==SCOPE and binding["reviewed_plan"]==REVIEW
        and binding["engineering_updates"]==0 and binding["end_step"]in(1000,5000)
        and binding["start_step"]in(250,1000)
        and binding["formal_updates"]==binding["end_step"]-binding["start_step"],"Wrong finite segment")
    require(not(capsule/"START.json").exists()and not(capsule/"run").exists(),"Never restart unknown or live segment")
    authorization=read(checked(binding["long_authorization"]))
    require(authorization["effective_formal_cap"]==10100
        and authorization["cumulative_FE_step_cap"]==5000
        and authorization["engineering_cap"]==26,
        "Requested1K/5K scope cannot expand other resource ceilings")
    source,previous,seal_path,seal=parent(binding)
    from scripts.pi0292.durable import OwnerLock,write
    from v4_main250_hopper import allocation
    from v62_source_admission import award
    import jax
    import jax.numpy as jnp
    from v71_frozen_qual_worker import make_learner,code_identity
    from v7_frozen_expert_checkpoint import restore,save,validate_optimizer_clock,validate_parameters
    from v7_formal_worker import exact_noise_witness
    from v7_full_model_qualification import input_evidence,bytes_hash
    from v65_recovery_course import BATCH,MICRO,PARTS,demographics
    with closing(OwnerLock(capsule/"OWNER.lock")):
        import os,subprocess
        from v71_hopper_host_contract import selected_host_contract
        site=allocation()
        require(os.uname().nodename.split(".")[0]==binding["execution_host"],"Actual host differs from registered placement")
        with selected_host_contract(binding["execution_host"]):
            site["project_award"]=award(binding,capsule,site)
        visible=os.environ["CUDA_VISIBLE_DEVICES"]
        observed=subprocess.run(["nvidia-smi","-i",visible,"--query-gpu=uuid,driver_version,mig.mode.current",
            "--format=csv,noheader"],capture_output=True,text=True,timeout=20)
        write(capsule/"PRE_GPU_SITE.json",dict(site,actual_host=os.uname().nodename,
            CUDA_VISIBLE_DEVICES=visible,NVIDIA_VISIBLE_DEVICES=os.environ.get("NVIDIA_VISIBLE_DEVICES"),
            assigned_device_NVML=observed.stdout.strip(),NVML_returncode=observed.returncode,
            visible_mask_modified=False,optimizer_invocations=0))
        require(jax.default_backend()=="gpu"and len(jax.local_devices())==1
            and"H200"in jax.local_devices()[0].device_kind,"Use only the allocated H200")
        write(capsule/"START.json",dict(site,scope=SCOPE,start_step=binding["start_step"],end_step=binding["end_step"]))
        original=read(checked(binding["original_qualification_binding"]))
        code=code_identity(original)
        old_control=Path(original["source_pair"])/"CONTROL_NEUTRAL"
        old_terminal=read(old_control/"TERMINAL.json")
        old_path=checked(dict(path=str(old_control/"UPDATES.jsonl"),sha256=old_terminal["optimizer_ledger_sha256"]))
        old_rows=[json.loads(line)for line in old_path.read_text().splitlines()]
        require(len(old_rows)==500,"Original actual CUDA witness ledger missing")
        bank_record=read(checked(binding["long_bank_receipt"]))
        require(bank_record["scope"]==SCOPE and bank_record["steps"]==5000
            and bank_record["bank_sha256"]==binding["long_bank"]["sha256"],"Wrong sealed long course")
        with np.load(checked(binding["long_bank"]),allow_pickle=False)as f:bank={k:f[k].copy()for k in f.files}
        learner,model=make_learner(original)
        for role in BATCH:
            require(np.array_equal(learner.banks[role],bank[role][:500]),"Original500 sample prefix changed")
        require(np.array_equal(learner.auxiliary_slots,bank["auxiliary_slots"][:500])
            and np.array_equal(learner.rates[:250],bank["rates"][:250]),"Original250 comparison changed")
        learner.banks={role:bank[role]for role in BATCH};learner.auxiliary_slots=bank["auxiliary_slots"];learner.rates=bank["rates"]
        start,end=binding["start_step"],binding["end_step"]
        with closing(learner):
            recovered=restore(learner,source/f"STEP{start:04d}",seal,model["inventory"],model["initial_shared_sha256"])
            require(learner.step==start and np.array_equal(np.asarray(learner.rng),np.asarray(jax.random.PRNGKey(529202611))),
                "Resume lost actual global step or fixed RNG")
            stopped=False
            def stop(*_):
                nonlocal stopped
                stopped=True
            signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
            def guard():
                if stopped or(capsule/"STOP.json").exists()or time.time()>=min(site["deadline"],DEADLINE)-900:
                    raise TimeoutError("Original finite stop/save reserve")
            run=capsule/"run";run.mkdir(mode=0o700)
            jax.config.update("jax_compilation_cache_dir",str(capsule/"jit-cache"))
            write(run/"RUN_CONTRACT.json",dict(scope=SCOPE,binding_sha256=sha(capsule/"BINDING.json"),
                source_producer=binding["producer"],source_checkpoint_seal_sha256=sha(seal_path),
                start_step=start,end_step=end,complete_optimizer_RNG_resumed=True,restore=recovered,
                bank_sha256=binding["long_bank"]["sha256"],schedule=bank_record["extension_schedule"],
                first250_comparison_retained=True,aux_coefficient=.375,workers=4,prefetch_batches=2,
                runtime_code=code,frozen_shared_expert_sha256=model["initial_shared_sha256"],
                original_numerical_equation_rejection_is_diagnostic=True,
                deployment_or_native_admission=False))
            write(run/"START-INPUTS.json",dict(step=start,next_step=start+1,actual=input_evidence(learner,start),lr=float(learner.rates[start])))
            _,_,groups=demographics(learner.datasets["target"])
            witness=exact_noise_witness(learner)
            shared=learner.parameters["shared"];shared_adam=learner.optimizer["shared"]
            original_apply=learner.apply;effect_step=start;effect_intents=0;pending=None
            effects=(run/"OPTIMIZER_EFFECTS.jsonl").open("x",buffering=1)
            def observed_apply(parameters,optimizer,gradient,lr):
                nonlocal effect_step,effect_intents,pending
                require(learner.step==effect_step,"Duplicate or unknown optimizer invocation")
                effect_intents+=1
                effects.write(json.dumps(dict(step=effect_step+1,event="INTENT",lr=lr))+"\n")
                result=original_apply(parameters,optimizer,gradient,lr);jax.block_until_ready(result)
                effect_step+=1;pending=result
                effects.write(json.dumps(dict(step=effect_step,event="APPLIED",optimizer_invocations=1))+"\n")
                return result
            learner.apply=observed_apply
            recorded=start;saved=None;status="INTERRUPTED";error=None
            try:
                with(run/"UPDATES.jsonl").open("x",buffering=1)as stream:
                    for i in range(start,end):
                        guard();witness.clear();row=learner.update(end,MICRO,4,guard)
                        require(row["step"]==i+1 and row["lr"]==bank["rates"][i]
                            and dict(Counter(groups[bank["target"][i]]))==PARTS
                            and all(row["components"][k]["visit_sha256"]==bytes_hash(bank[k][i])for k in BATCH)
                            and row["components"]["auxiliary"]["slots"]==bank["auxiliary_slots"][i].tolist()
                            and math.isfinite(row["global_gradient_norm"])
                            and all(math.isfinite(v["loss"])and math.isfinite(v["gradient_l2"])for v in row["components"].values()),
                            "Actual long update differs from sealed inputs or is nonfinite")
                        require(learner.parameters["shared"]is shared and learner.optimizer["shared"]is shared_adam,
                            "Frozen shared parameter or optimizer instance replaced")
                        if i<500:
                            require({k:list(v)for k,v in witness.items()}==old_rows[i]["noise"],
                                "Original500 sample prefix changed its actual CUDA noise/tau/aux draws")
                        require(all(bool(jnp.isfinite(x).all())for role in BATCH for x in jax.tree.leaves(learner.parameters[role])),
                            "Nonfinite actual private IO parameters")
                        counts=validate_optimizer_clock(learner.optimizer,learner.step)
                        row.update(noise=dict(witness),go2=PARTS,adam_counts=counts,
                            cursor={role:i*n for role,n in BATCH.items()},shared_optimizer_invoked=False)
                        stream.write(json.dumps(row,allow_nan=False)+"\n");recorded=learner.step
                        if learner.step in SAVE_STEPS:
                            saved=save(learner,run,model["inventory"],binding["checkpoint_bytes"],model["initial_shared_sha256"])
                            write(run/f"NEXT-INPUTS-{learner.step:04d}.json",dict(step=learner.step,
                                next_step=learner.step+1,actual=input_evidence(learner,learner.step)if learner.step<5000 else None,
                                lr=float(learner.rates[learner.step])if learner.step<5000 else None))
                status="FE_LONG_SEGMENT_COMPLETE"
            except TimeoutError as exc:status="SAVED_AT_FINITE_BOUNDARY";error=str(exc)
            except Exception as exc:status="FE_LONG_SEGMENT_FAILED";error=dict(type=type(exc).__name__,reason=str(exc))
            finally:
                if effect_step>learner.step:
                    learner.parameters,learner.optimizer,_=pending;learner.step=effect_step
                effects.close()
                if learner.step>start and(saved is None or saved["step"]!=learner.step):
                    saved=save(learner,run,model["inventory"],binding["checkpoint_bytes"],model["initial_shared_sha256"])
                validate_parameters(learner,model["inventory"],model["initial_shared_sha256"])
                write(run/"TERMINAL.json",dict(scope=SCOPE,status=status,error=error,start_step=start,end_step=end,
                    formal_updates=learner.step-start,cumulative_FE_step=learner.step,engineering_updates=0,
                    optimizer_updates_confirmed=effect_step-start,
                    optimizer_updates_uncertain=effect_intents-(effect_step-start),
                    updates_not_in_ledger=learner.step-recorded,checkpoint=saved,ledger_sha256=sha(run/"UPDATES.jsonl"),
                    optimizer_effects_sha256=sha(run/"OPTIMIZER_EFFECTS.jsonl"),
                    complete_source_seal_sha256=sha(seal_path),frozen_shared_expert_sha256=model["initial_shared_sha256"],
                    model_or_task_success_claimed=False))
            if status!="FE_LONG_SEGMENT_COMPLETE":raise RuntimeError(str(error))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("capsule",type=Path);main(**vars(p.parse_args()))
