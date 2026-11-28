"""Core GPU random-array readback only: no model, forward or optimizer."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from m38_gpu_preflight_v1 import check_gpu,pin,read,sha
from scripts.pi0292.durable import OwnerLock


def digest(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def run(spec_path,bank_path,baseline,output):
    spec=read(spec_path)
    assert not output.exists() and sys.executable==spec["python"]
    assert os.uname().nodename==spec["host"] and os.getuid()==spec["uid"]
    assert all(os.environ.get(k)==v for k,v in spec["gpu_environment"].items()if k in
               ("CUDA_VISIBLE_DEVICES","JAX_PLATFORMS","XLA_FLAGS","XLA_PYTHON_CLIENT_MEM_FRACTION"))
    with closing(OwnerLock(Path(spec["neural_owner_lock"]))):
        gpu=check_gpu(spec["GPU_uuid"],spec["allocator_limit_bytes"],spec["minimum_host_available_bytes"])
        import jax
        from go2arx5_vla.sla_adapter.scale20k_training import frozen_draws
        assert jax.default_backend()=="gpu" and len(jax.local_devices())==1
        pin(bank_path,"a8fde923b6453be823fd8097b8440a7ad8780d6d484bc3d882df8a5b070e64ff")
        with np.load(bank_path,allow_pickle=False)as f:slots=f["auxiliary_slots"].copy()
        rows=[json.loads(line)for line in baseline.read_text().splitlines()]
        assert len(rows)==500
        rng=jax.random.PRNGKey(529202611);arrays={};records=[]
        for row in (0,2):
            hashes={}
            for role,size in dict(target=96,robodojo=16,libero=16).items():
                noise,tau=frozen_draws(role,size)(rng,row*size)
                arrays[f"row{row}_{role}_noise"],arrays[f"row{row}_{role}_tau"]=np.asarray(noise),np.asarray(tau)
                hashes[role]=[digest(noise),digest(tau)]
            key=jax.random.fold_in(rng,37)
            keys=np.asarray([jax.random.fold_in(key,row*96+int(s))for s in slots[row]])
            auxiliary=jax.vmap(lambda k:jax.random.normal(k,(40,32)))(keys)
            arrays[f"row{row}_auxiliary"]=np.asarray(auxiliary);hashes["auxiliary"]=[digest(auxiliary)]
            records.append(dict(row=row,next_step=row+1,actual_sha256=hashes,
                                equals_actual_Hopper_neutral_baseline=hashes==rows[row]["noise"]))
        output.mkdir()
        p=output/"ARRAYS.npz"
        with p.open("xb")as f:np.savez_compressed(f,**arrays)
        result=dict(status="ACTUAL_CORE_CUDA_RANDOM_ARRAYS_READ_NO_MODEL_OR_OPTIMIZER",
            code_sha256=sha(Path(__file__)),spec_sha256=sha(spec_path),bank_sha256=sha(bank_path),
            baseline_ledger_sha256=sha(baseline),site_gpu=gpu,records=records,
            arrays=dict(path=str(p),sha256=sha(p)),model_loaded=False,model_forwards=0,
            optimizer_invocations=0,new_model_updates=0,physics_integrations=0,
            failed_GPU_qualification_promoted=False)
        out=output/"ACTUAL.json";out.write_text(json.dumps(result,indent=2)+"\n")
        print(out,sha(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("spec_path","bank_path","baseline","output"):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
