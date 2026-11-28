"""Rebuild unchanged first/next data arrays on Core CPU after failed FE step2.

No model graph, optimizer or parameter proposal is constructed.  Existing
neutral500 CUDA noise witnesses are comparisons, not a fabricated NEXT receipt
from the failed worker.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from m38_gpu_preflight_v1 import pin, read, sha


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def run(work, inputs, reference, output, noise_readback):
    import jax
    from go2arx5_vla.sla_adapter.adapt5k_data import AdaptRobodojoDataset,LiberoDataset
    from go2arx5_vla.sla_adapter.scale20k_training import prepare_host_batch,frozen_draws
    from openpi_client.image_tools import resize_with_pad
    from v6_dual_course import DualSourcePool
    from v6_robodojo_reader import ExpansionDataset
    from v71_c1_combined_reader import build

    assert not output.exists() and jax.default_backend()=="cpu"
    source=read(inputs/"SOURCE.json")
    for name,row in source["files"].items():pin(inputs/name,row["sha256"])
    with np.load(pin(inputs/"BANK.npz","a8fde923b6453be823fd8097b8440a7ad8780d6d484bc3d882df8a5b070e64ff"),allow_pickle=False)as f:
        banks={key:f[key].copy()for key in ("target","robodojo","libero")}
        rates,slots=f["rates"].copy(),f["auxiliary_slots"].copy()
    _,target,_,_=build(work)
    spec=read(Path("/var/tmp/sla-v6-core-uid2009-owned-20261118/sla-adapt5k-core-r200-inputs-20261120-01/INPUT_SPEC.private.json"))["data"]
    old=AdaptRobodojoDataset(spec["robodojo"],resize_with_pad=resize_with_pad)
    expanded=Path.home()/"Projects/GR00T-WBC/runs/sla-v6-arx5-source-pilot-20261126-01/SOURCE-RD-V6-EXPANSION-01"
    ready=read(expanded/"READY.json")
    # Core uses the original manifest's sealed raw paths.  Hopper adds a
    # relocated raw binding during transport; do not fabricate one on Core.
    raw=(dict(path=str(expanded/"RAW_BINDING.private.json"),sha256=ready["raw_binding_sha256"])
         if "raw_binding_sha256" in ready else None)
    new=ExpansionDataset(expanded,ready["manifest_sha256"],raw_binding=raw,resize_with_pad=resize_with_pad)
    datasets=dict(target=target,robodojo=DualSourcePool(old,new),
        libero=LiberoDataset(spec["libero"]["root"],spec["libero"]["manifest"],split="TRAIN",resize_with_pad=resize_with_pad))
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
    from scripts.sla.core_hopper_native_scope import accepted
    _,_,receiver=accepted(read(work/"ADAPT0250-NATIVE-PLACE-01/worker/EXECUTION_SPEC.json"))
    tokenizer=Tokenizer(str(pin(receiver["tokenizer"]["path"],receiver["tokenizer"]["sha256"])))
    initial=read(inputs/"STEP0-INPUTS.json")
    original=[json.loads(line)for line in (reference/"ORIGINAL/CONTROL_NEUTRAL/UPDATES.jsonl").read_text().splitlines()]
    assert len(original)==500
    gpu_proof=read(noise_readback)
    assert gpu_proof["status"]=="ACTUAL_CORE_CUDA_RANDOM_ARRAYS_READ_NO_MODEL_OR_OPTIMIZER"
    assert all(row["equals_actual_Hopper_neutral_baseline"]for row in gpu_proof["records"])
    with np.load(pin(gpu_proof["arrays"]["path"],gpu_proof["arrays"]["sha256"]),allow_pickle=False)as f:
        gpu_arrays={k:f[k].copy()for k in f.files}
    batches=[];rng=jax.random.PRNGKey(529202611)
    for row in (0,2):
        actual={};cpu_draws={}
        for domain,size in dict(target=96,robodojo=16,libero=16).items():
            cursor=row*size;indices=banks[domain][row]
            host=prepare_host_batch(datasets[domain],tokenizer,domain,range(cursor,cursor+size),indices)
            noise,tau=frozen_draws(domain,size)(rng,cursor)
            cpu_draws[domain]=[digest(noise),digest(tau)]
            noise,tau=(gpu_arrays[f"row{row}_{domain}_{name}"]for name in ("noise","tau"))
            support=np.asarray([target.support(int(i))for i in indices])if domain=="target"else None
            actual[domain]=dict(indices=digest(indices),cursor=cursor,host=[digest(x)for x in jax.tree.leaves(host)],
                noise=digest(noise),tau=digest(tau),support=digest(support)if support is not None else None)
            assert actual[domain]["indices"]==original[row]["components"][domain]["visit_sha256"]
            assert [actual[domain]["noise"],actual[domain]["tau"]]==original[row]["noise"][domain]
        key=jax.random.fold_in(rng,37)
        keys=np.asarray([jax.random.fold_in(key,row*96+int(s))for s in slots[row]])
        aux=jax.vmap(lambda k:jax.random.normal(k,(40,32)))(keys)
        cpu_draws["auxiliary"]=[digest(aux)]
        aux=gpu_arrays[f"row{row}_auxiliary"]
        actual["auxiliary"]=digest(aux)
        assert [actual["auxiliary"]]==original[row]["noise"]["auxiliary"]
        if row==0:assert actual==initial
        batches.append(dict(bank_row=row,next_step=row+1,rate=float(rates[row]),actual=actual,
            all_actual_baseline_CUDA_draws_equal=True,initial_host_support_equal=(actual==initial)if row==0 else None,
            CPU_regenerated_draws_are_diagnostic_not_substitutes=cpu_draws,
            CPU_draws_exactly_equal_actual_CUDA=(cpu_draws==original[row]["noise"])))
    result=dict(status="REAL_SOURCE_AND_TARGET_FIRST_AND_NEXT_CPU_INPUTS_RECONSTRUCTED_WITH_BASELINE_CUDA_PARITY",
        code_sha256=sha(Path(__file__)),source_sha256=sha(inputs/"SOURCE.json"),
        actual_Core_CUDA_noise_receipt_sha256=sha(noise_readback),
        complete_data_sizes={k:len(v)for k,v in datasets.items()},batches=batches,
        failed_worker_original_NEXT_INPUTS_exists=False,
        this_is_independent_reconstruction_not_recovered_missing_original_witness=True,
        model_graph_constructed=False,optimizer_invocations=0,new_model_updates=0,model_forwards=0,physics_integrations=0,
        failed_GPU_qualification_promoted=False)
    output.mkdir();p=output/"ACTUAL.json";p.write_text(json.dumps(result,indent=2)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("work","inputs","reference","output"):p.add_argument(key,type=Path)
    p.add_argument("noise_readback",type=Path)
    a=p.parse_args();run(**vars(a))
