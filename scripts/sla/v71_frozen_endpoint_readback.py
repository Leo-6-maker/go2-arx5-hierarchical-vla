"""Independent complete-state CPU readback, with no policy or task evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from v71_frozen_saved_state import parameter_arrays,fingerprint

R4_SHARED="c580e4d945c78e8ab46ab60fc48c4b6e639fb804faf959b419c9d7751fa013c4"
R4_FROZEN="b0e3d60d86ec6f4d116194dcf770bfb1b2bf9f356ead78a6ab3896639ece3f07"
R4_LORA="df0688ceec15f5c388c383391a4e617aa2ce75b74d730adad2fd7c63802a8394"


def sha(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):return json.loads(p.read_bytes())


def run(cold,step,seal_sha,output):
    import jax
    import orbax.checkpoint as ocp
    assert not output.exists()and jax.default_backend()=="cpu"
    seal_path=cold/f"STEP{step:04d}_SEALED.json";assert sha(seal_path)==seal_sha
    seal=read(seal_path);endpoint=cold/f"STEP{step:04d}"
    assert seal["scope"]=="V7_R4_FROZEN_SHARED_EXPERT_ADAMW_V1"and seal["step"]==seal["bank_cursor"]==step
    members={str(p.relative_to(endpoint)):sha(p)for p in endpoint.rglob("*")if p.is_file()}
    assert members==seal["files"]
    with ocp.PyTreeCheckpointer()as reader:
        metadata=reader.metadata(endpoint).tree
        args=jax.tree.map(lambda _:ocp.RestoreArgs(restore_type=np.ndarray),metadata)
        state=reader.restore(endpoint,args=ocp.args.PyTreeRestore(item=metadata,restore_args=args,transforms={}))
    assert set(state)=={"parameters","optimizer","rng","step"}and int(state["step"])==step
    assert set(state["parameters"])==set(state["optimizer"])=={"shared","target","robodojo","libero"}
    assert all(np.isfinite(np.asarray(x)).all()for x in jax.tree.leaves(state))
    counts={k:int(v[0]["count"])for k,v in state["optimizer"].items()}
    assert counts==seal["adam_counts"]==dict(shared=0,target=step,robodojo=step,libero=step)
    adam=state["optimizer"]["shared"][0]
    assert not any(np.asarray(x).any()for x in jax.tree.leaves((adam["mu"],adam["nu"])))
    assert np.array_equal(state["rng"],np.asarray(jax.random.PRNGKey(529202611)))
    parameters={k:parameter_arrays(v)for k,v in state["parameters"].items()}
    shared=fingerprint(parameters["shared"])
    assert shared==seal["frozen_shared_expert_sha256"]==R4_SHARED
    assert seal["frozen_weight_sha256"]==R4_FROZEN and seal["lora_sha256"]==R4_LORA
    projection=parameters["target"][("previous_executed_gripper_projection",)]
    assert projection.shape==(1,1024)and not projection.any()
    assert sum(x.size for x in parameters["shared"].values())==427932672
    assert sum(x.size for k in("target","robodojo","libero")for x in parameters[k].values())==6498400
    binding,contract=read(cold/"BINDING.json"),read(cold/"RUN_CONTRACT.json")
    assert contract["binding_sha256"]==sha(cold/"BINDING.json")
    assert binding["source_execution_commit"]=="490615492a0ee5d1350dc78a43200241d3c29083"
    prefix=cold/f"PREFIX{step:04d}_UPDATES.jsonl"
    rows=[json.loads(line)for line in prefix.read_text().splitlines()]
    assert len(rows)==step and [r["step"]for r in rows]==list(range(1,step+1))
    assert all(r["adam_counts"]==dict(shared=0,target=r["step"],robodojo=r["step"],libero=r["step"])
        and all(np.isfinite([v["loss"],v["gradient_l2"]]).all()for v in r["components"].values())for r in rows)
    if step==250:
        terminal,pbs=read(cold/"TERMINAL.json"),read(cold/"PRODUCER_PBS.json")
        assert pbs["job_state"]=="F"and pbs["Exit_status"]==0
        assert terminal["status"]=="FORMAL_FROZEN_EXPERT_250_COMPLETE"and terminal["checkpoint"]==seal
        assert terminal["updates_not_in_ledger"]==0 and terminal["ledger_sha256"]==sha(prefix)
    result=dict(status="COMPLETE_FE_CHECKPOINT_AND_ACTUAL_PREFIX_CPU_RESTORED_NO_TASK_EVALUATION",
        code_sha256=sha(Path(__file__)),binding_sha256=sha(cold/"BINDING.json"),step=step,
        checkpoint_seal_sha256=seal_sha,checkpoint_members=len(members),prefix_ledger_sha256=sha(prefix),
        contract_sha256=sha(cold/"RUN_CONTRACT.json"),producer_F0_and_complete_terminal_verified=step==250,
        complete_training_state_restored=True,all_parameters_and_optimizer_values_finite=True,
        adam_counts=counts,RNG_restored=True,shared_R4_exact=True,shared_Adam_zero=True,
        neutral_projection_zero=True,external_frozen_and_LoRA_seal_matches_qualified_R4=True,
        external_frozen_base_payload_reloaded=False,step100_is_recovery_milestone_not_selected_scientific_result=step==100,
        model_forwards=0,optimizer_invocations=0,physics_integrations=0,task_success_claimed=False,
        scientific_offline_or_native_admission=False,provider_exported=False)
    output.mkdir();p=output/"ACTUAL.json";p.write_text(json.dumps(result,indent=2)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cold",type=Path);p.add_argument("step",type=int)
    p.add_argument("seal_sha");p.add_argument("output",type=Path);run(**vars(p.parse_args()))
