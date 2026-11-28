"""Registered complete FE250/1K/5K on the immutable37 TRAIN states.

Reuse all old R4/Dense/L2SP outputs. Two identical repeats check determinism;
they are not independent noise samples. No physics, optimizer or admission.
"""
import argparse
from contextlib import closing
import hashlib,importlib.util,json,os,sys,time
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import bind_imports,check_gpu,pin,read,require,sha
from scripts.pi0292.durable import OwnerLock,write

SCOPE="V71_ACTUAL_FE250_FIXED37_TRAIN_E1_DIAGNOSTIC"
MODEL="FROZEN_EXPERT_250"
REG="5ad324eb7d8c9377ea3139d5bee8eaa8ed04a60fa98878e0630150aec6500d0a"
CPU="9eef9e137d463cd2c86cd242ad7baee1939ae504ba6eedca250ec99a28b240cd"
PROVIDER="a0e51b7a2339c31f2b6476c96d8b82ad8b10e7228d60c9e4003a00b1e71de915"

def prepare(work,provider,output,*,step=250,cpu_sha=CPU):
    require(not output.exists(),"Never replace an existing or unknown evaluation")
    require(step in(250,1000,5000),"Only the separately registered primary endpoints")
    model_id=f"FROZEN_EXPERT_{step}"
    scope=f"V71_ACTUAL_FE{step}_FIXED37_TRAIN_E1_DIAGNOSTIC"
    original=read(pin(work/"V7-POSTRESET-EXPERT-37-01/REGISTRY.json",REG))
    proof=read(pin(provider/"CPU_PROVIDER_READBACK.json",cpu_sha))
    require(proof["provider_array_ABI_equal_R4"]and proof["serialized_shared_and_LoRA_arrays_equal_R4"]==21,
        "Original neutral decoder ABI and actual frozen payload readback required")
    digest=proof["provider"]["sha256"]
    if step==250:require(cpu_sha==CPU and digest==PROVIDER,"Preserve original250 identity")
    else:require(proof["status"]=="LONG_FE_COLD_RESTORED_NEUTRAL_ORIGINAL_ABI_PROVIDER_CPU_READBACK_PASS",
        "Long candidate requires the complete native-lineage CPU provider proof")
    manifest=read(pin(provider/"CHECKPOINT.json",digest))
    require(proof["step"]==step and proof["model_id"]==model_id and manifest["phase"]==step
        and manifest["role"]=="V71_FROZEN_SHARED_EXPERT"and manifest["fe_model_id"]==model_id,
        "Actual independent complete endpoint identity is required")
    require(manifest["fe_shared_expert_frozen"]and not manifest["native_admission"],"No native promotion")
    for row in manifest["arrays"]:pin(provider/row["file"],row["sha256"])
    require(len(original["frames"])==37 and len(original["original_outputs"]["rows"])==222,"Original complete panel")
    for frame in original["frames"]:pin(frame["input"]["path"],frame["input"]["sha256"])
    output.mkdir(mode=0o700)
    write(output/"REGISTRY.json",dict(scope=scope,step=step,model=dict(id=model_id,root=str(provider),manifest_sha256=digest),
        provider_cpu_readback_sha256=cpu_sha,source_registry_sha256=REG,frames=original["frames"],
        original_outputs=original["original_outputs"],original_provider=original["original_provider"],
        worker=original["worker"],panel_sha256=original["panel_sha256"],maximum_new_frozen_forwards=74,
        reused_baseline_outputs=222,repetitions=2,independent_noise_repeats=False,
        optimizer_updates=0,native_integrations=0,native_admission=False))
    print(output/"REGISTRY.json",sha(output/"REGISTRY.json"),flush=True)

def measure(registry_path,expected):
    import jax
    from go2arx5_vla.sla_adapter.adapt5k_data import AdaptTargetDataset
    from openpi_client.image_tools import resize_with_pad
    from scripts.sla.core_hopper_native_scope import accepted
    from scripts.sla.hopper_site import pinned
    registry=read(pin(registry_path,expected));out=registry_path.parent/"OUTPUT"
    step=registry.get("step",250);model_id=f"FROZEN_EXPERT_{step}"
    scope=f"V71_ACTUAL_FE{step}_FIXED37_TRAIN_E1_DIAGNOSTIC"
    require(step in(250,1000,5000)and registry["scope"]==scope and registry["model"]["id"]==model_id
        and not out.exists(),"No repeat of completed or unknown outputs")
    digest=registry["model"]["manifest_sha256"]
    proof=read(pin(Path(registry["model"]["root"])/"CPU_PROVIDER_READBACK.json",registry["provider_cpu_readback_sha256"]))
    require(proof["provider"]["sha256"]==digest and proof["step"]==step and proof["model_id"]==model_id,
        "Bound complete endpoint proof differs")
    spec=read(pin(registry["worker"]["path"],registry["worker"]["sha256"]))
    bind_imports(spec)
    require(sys.executable==spec["python"]and os.uname().nodename==spec["host"]and os.getuid()==spec["uid"]
        and all(os.environ.get(k)==spec["gpu_environment"][k]for k in
            ("CUDA_VISIBLE_DEVICES","JAX_PLATFORMS","XLA_FLAGS","XLA_PYTHON_CLIENT_MEM_FRACTION")),
        "Original execution host, identity and numerical environment required")
    original=registry["original_provider"]
    path=pin(original["provider_source"]["path"],original["provider_source"]["sha256"])
    modspec=importlib.util.spec_from_file_location("fe250_original_provider",path)
    module=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(module)
    baseline={(r["model"],r["frame"],r["repeat"]):r for r in registry["original_outputs"]["rows"]}
    with closing(OwnerLock(Path(spec["neural_owner_lock"]))):
        gpu=check_gpu(spec["GPU_uuid"],spec["allocator_limit_bytes"],spec["minimum_host_available_bytes"])
        require(jax.default_backend()=="gpu"and len(jax.local_devices())==1,"Original CUDA only")
        _,_,receiver=accepted(spec);source=pinned(receiver["input"])["target_D1"]
        target=AdaptTargetDataset(source["legacy"],source["captures"],resize_with_pad=resize_with_pad)
        target.bind_state(source["statistics"])
        out.mkdir(mode=0o700);limit=time.monotonic()+1800
        jax.config.update("jax_compilation_cache_dir",str(out/"jit-cache"))
        write(out/"START.json",dict(registry_sha256=expected,gpu=gpu,maximum_new_frozen_forwards=74,
            provider_sha256=digest,code_sha256=sha(Path(__file__))))
        root=Path(registry["model"]["root"])
        model=module.provider_from_manifest(root,read(pin(root/"CHECKPOINT.json",digest)),
            receiver["model"],target,receiver["tokenizer"]["path"])
        rows=[]
        for frame in registry["frames"]:
            noise=np.asarray(jax.random.normal(jax.random.PRNGKey(frame["noise_id"]),(1,40,32)))
            digest=hashlib.sha256(noise.tobytes()).hexdigest()
            require(all(baseline[n,frame["id"],r]["noise_sha256"]==digest
                for n in("R4","LAMBDA_ZERO","SHARED_L2SP")for r in(0,1)),"Actual baseline CUDA noise differs")
            for n in("R4","LAMBDA_ZERO","SHARED_L2SP"):
                for r in(0,1):
                    prior=baseline[n,frame["id"],r]
                    pin(Path(registry["original_outputs"]["root"])/prior["artifact"],prior["action_sha256"])
            with np.load(pin(frame["input"]["path"],frame["input"]["sha256"]),allow_pickle=False)as packet:
                previous=None
                for repeat in(0,1):
                    require(time.monotonic()<limit and not(out/"STOP.json").exists(),"Finite read-only evaluation lease")
                    tag=f"{model_id}-{frame['id']}-R{repeat}"
                    write(out/(tag+".ENTERED.json"),dict(frame=frame["id"],repeat=repeat,noise_sha256=digest))
                    result=model.predict(packet["state_eef10"],[packet["body_rgb"],packet["wrist_rgb"]],
                        frame["language"],packet["T_policy_from_mount"],noise_id=frame["noise_id"],previous_reference=frame["previous_command"])
                    action=np.asarray(result["physical_H40"])
                    require(action.shape==(40,10)and np.isfinite(action).all(),"Finite full physical H40 required")
                    artifact=out/(tag+".npz")
                    with artifact.open("xb")as f:np.savez(f,physical_H40=action,normalized=result["normalized"])
                    row=dict(model=model_id,frame=frame["id"],repeat=repeat,artifact=artifact.name,
                        artifact_sha256=sha(artifact),noise_sha256=digest,g7=result["G7_gripper_speed"],
                        p10_up_request_mm=float(1000*(action[:10,2].max()-packet["state_eef10"][2])),
                        repeat_max_abs=0. if previous is None else float(np.max(np.abs(action-previous))))
                    write(out/(tag+".RETURNED.json"),row);rows.append(row);previous=action
                    print(f"FE{step}_FIXED37_RETURNED {len(rows)}/74 {frame['id']} R{repeat}",flush=True)
        require(len(rows)==74,"Incomplete fixed37 result")
        write(out/"ACTUAL.json",dict(scope=scope,registry_sha256=expected,panel_sha256=registry["panel_sha256"],
            rows=rows,actual_new_frozen_forwards=74,reused_baseline_outputs=222,complete=True,
            deterministic_identical_repeats=all(r["repeat_max_abs"]==0 for r in rows),
            optimizer_updates=0,native_integrations=0,native_admission=False))
        print(out/"ACTUAL.json",sha(out/"ACTUAL.json"),flush=True)

def summarize(registry_path,actual_path):
    # Reuse the already independently checked physical scoring, replacing only
    # the explicit model identity; no old prediction or label is recomputed.
    import v7_postreset_expert_panel as physical
    registry=read(registry_path)
    physical.MODEL=registry["model"]["id"];physical.SCOPE=registry["scope"]
    physical.summarize(registry_path,actual_path)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("prepare","measure","summarize"))
    p.add_argument("paths",nargs="+");p.add_argument("--step",type=int,choices=(250,1000,5000),default=250)
    p.add_argument("--cpu-sha",default=CPU);a=p.parse_args()
    if a.mode=="prepare":prepare(*map(Path,a.paths),step=a.step,cpu_sha=a.cpu_sha)
    elif a.mode=="measure":measure(Path(a.paths[0]),a.paths[1])
    else:summarize(*map(Path,a.paths))
