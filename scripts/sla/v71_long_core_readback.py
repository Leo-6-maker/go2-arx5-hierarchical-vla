"""CPU restore of future complete1K/5K states plus every native PBS ancestor.

Input is a cold archive assembled only after actual producer F/0. Preparing
this reader is not evidence that the queued course has executed.
"""
import argparse,json
from pathlib import Path
import numpy as np
from v71_frozen_endpoint_readback import R4_SHARED,R4_FROZEN,R4_LORA,read,sha
from v71_frozen_saved_state import parameter_arrays,fingerprint

SCOPE="V71_FE_REQUESTED_1K_5K_EXPOSURE_EXTENSION_V1"
JOBS={250:"739394.hopper-m-02",1000:"739422.hopper-m-02",5000:"739423.hopper-m-02"}
BINDINGS={250:"620d56979e0c97b490d7065aed780c0549d7251b56c963d6998ee572b90949f7",
    1000:"e51fbea4d5bd2a13c3cba537f167177b342c658fcb7dba1975348341b5463c64",
    5000:"c20c1aa0fea23b4807aee8cb9c97ef0044a52d7e5dc00036ff193b8f4006305a"}

def run(cold,step,seal_sha,output):
    import jax
    import orbax.checkpoint as ocp
    assert step in(1000,5000)and not output.exists()and jax.default_backend()=="cpu"
    lineage=read(cold/"LINEAGE.json")
    ends=[250,1000]if step==1000 else[250,1000,5000]
    assert lineage["scope"]==SCOPE and lineage["endpoints"]==ends
    allrows=[];previous=0
    for end in ends:
        folder=cold/"lineage"/str(end)
        binding,terminal,pbs=(read(folder/n)for n in("BINDING.json","TERMINAL.json","PRODUCER_PBS.json"))
        assert sha(folder/"BINDING.json")==BINDINGS[end]
        assert pbs["Job_Id"]==JOBS[end]and pbs["job_state"]=="F"and pbs["Exit_status"]==0
        assert pbs["project"]=="CFP04-CF-007"and pbs["Job_Owner"].split("@")[0]=="e1192548"
        assert terminal["updates_not_in_ledger"]==0
        if end==250:
            assert terminal["status"]=="FORMAL_FROZEN_EXPERT_250_COMPLETE"
        else:
            assert terminal["status"]=="FE_LONG_SEGMENT_COMPLETE"and binding["scope"]==SCOPE
            assert terminal["formal_updates"]==terminal["optimizer_updates_confirmed"]==end-previous
            assert terminal["optimizer_updates_uncertain"]==0
            assert binding["start_step"]==previous and binding["end_step"]==end
            assert binding["producer"]["job"]==JOBS[previous]
            assert binding["producer"]["binding_sha256"]==BINDINGS[previous]
        own=folder/"UPDATES.jsonl"
        assert sha(own)==terminal["ledger_sha256"]
        rows=[json.loads(line)for line in own.read_text().splitlines()]
        assert[r["step"]for r in rows]==list(range(previous+1,end+1))
        assert terminal["checkpoint"]==read(folder/f"STEP{end:04d}_SEALED.json")
        assert terminal["checkpoint"]["step"]==end
        if end!=250:
            assert terminal["complete_source_seal_sha256"]==sha(cold/"lineage"/str(previous)/f"STEP{previous:04d}_SEALED.json")
        for r in rows:
            assert r["adam_counts"]==dict(shared=0,target=r["step"],robodojo=r["step"],libero=r["step"])
            assert all(np.isfinite([v["loss"],v["gradient_l2"]]).all()for v in r["components"].values())
        allrows+=rows;previous=end
    assert len(allrows)==step
    p=cold/f"STEP{step:04d}_SEALED.json";assert sha(p)==seal_sha
    seal=read(p);assert seal==read(cold/"lineage"/str(step)/p.name)
    endpoint=cold/f"STEP{step:04d}"
    assert{str(p.relative_to(endpoint)):sha(p)for p in endpoint.rglob("*")if p.is_file()}==seal["files"]
    with ocp.PyTreeCheckpointer()as reader:
        tree=reader.metadata(endpoint).tree
        args=jax.tree.map(lambda _:ocp.RestoreArgs(restore_type=np.ndarray),tree)
        state=reader.restore(endpoint,args=ocp.args.PyTreeRestore(item=tree,restore_args=args,transforms={}))
    assert set(state)=={"parameters","optimizer","rng","step"}and int(state["step"])==step
    assert all(np.isfinite(np.asarray(v)).all()for v in jax.tree.leaves(state))
    counts={k:int(v[0]["count"])for k,v in state["optimizer"].items()}
    assert counts==seal["adam_counts"]==dict(shared=0,target=step,robodojo=step,libero=step)
    adam=state["optimizer"]["shared"][0]
    assert not any(np.asarray(x).any()for x in jax.tree.leaves((adam["mu"],adam["nu"])))
    assert np.array_equal(state["rng"],np.asarray(jax.random.PRNGKey(529202611)))
    shared=parameter_arrays(state["parameters"]["shared"])
    assert fingerprint(shared)==seal["frozen_shared_expert_sha256"]==R4_SHARED
    assert seal["frozen_weight_sha256"]==R4_FROZEN and seal["lora_sha256"]==R4_LORA
    target=parameter_arrays(state["parameters"]["target"])
    assert not target[("previous_executed_gripper_projection",)].any()
    output.mkdir();p=output/"ACTUAL.json"
    p.write_text(json.dumps(dict(status="LONG_FE_COMPLETE_CPU_STATE_AND_ALL_NATIVE_ANCESTORS_RESTORED",
        code_sha256=sha(Path(__file__)),step=step,endpoint_seal_sha256=seal_sha,lineage_sha256=sha(cold/"LINEAGE.json"),
        checkpoint_seal_sha256=seal_sha,contract_sha256=sha(cold/"lineage"/str(step)/"RUN_CONTRACT.json"),
        complete_training_state_restored=True,producer_F0_and_complete_terminal_verified=True,
        native_ancestors_F0=JOBS if step==5000 else{k:JOBS[k]for k in ends},
        full_executed_prefix_rows=len(allrows),adam_counts=counts,shared_R4_exact=True,shared_Adam_zero=True,
        RNG_restored=True,neutral_projection_zero=True,model_forwards=0,optimizer_invocations=0,physics_integrations=0,
        scientific_or_native_admission=False),indent=2)+"\n")
    print(p,sha(p),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cold",type=Path);p.add_argument("step",type=int)
    p.add_argument("seal_sha");p.add_argument("output",type=Path);run(**vars(p.parse_args()))
