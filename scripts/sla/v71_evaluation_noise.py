"""Seal the preregistered three CUDA inputs, with no policy load or inference."""
import argparse
from contextlib import closing
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import numpy as np
from m38_gpu_preflight_v1 import check_gpu,pin,read,sha
from scripts.pi0292.durable import OwnerLock

PANEL="235c4ed4088a52c9f13d47554e8ec8a53b724593c26c03a58f5ec0d5e8efb8bb"
READBACK="1e59dc8dbf3f12e34ed7cd327c663d9d151a8f4191e00bed2119b1ac00697a0c"
IDS=(529710,529711,529712)


def run(spec_path,panel_path,output):
    assert not output.exists()
    panel=read(pin(panel_path,PANEL));pin(panel_path.parent/"READBACK.json",READBACK)
    assert len(panel["frames"])==12 and panel["noise_ids"]==list(IDS)
    assert panel["actual_model_forwards"]==0
    spec=read(spec_path)
    assert sys.executable==spec["python"]and os.uname().nodename==spec["host"]and os.getuid()==spec["uid"]
    assert all(os.environ.get(k)==spec["gpu_environment"][k]for k in
        ("CUDA_VISIBLE_DEVICES","JAX_PLATFORMS","XLA_FLAGS","XLA_PYTHON_CLIENT_MEM_FRACTION"))
    with closing(OwnerLock(Path(spec["neural_owner_lock"]))):
        gpu=check_gpu(spec["GPU_uuid"],spec["allocator_limit_bytes"],spec["minimum_host_available_bytes"])
        import jax
        from go2arx5_vla.sla_adapter.scale20k_package import Provider
        assert jax.default_backend()=="gpu"and len(jax.local_devices())==1
        values={};rows=[]
        for seed in IDS:
            x=np.asarray(jax.random.normal(jax.random.PRNGKey(seed),(1,40,32)))
            assert x.shape==(1,40,32)and x.dtype==np.float32 and np.isfinite(x).all()
            h=hashlib.sha256(x.tobytes()).hexdigest();values[str(seed)]=x
            rows.append(dict(noise_id=seed,array_sha256=h,shape=list(x.shape),dtype=str(x.dtype)))
        assert len({row["array_sha256"]for row in rows})==3
        output.mkdir();path=output/"CUDA_NOISE.npz"
        with path.open("xb")as f:np.savez_compressed(f,**values)
        actual=dict(status="PREREGISTERED_THREE_ACTUAL_CUDA_NOISE_INPUTS_SEALED_NO_POLICY_OR_FORWARD",
            code_sha256=sha(Path(__file__)),source_panel_sha256=PANEL,source_panel_readback_sha256=READBACK,
            actual_provider_predict_source_sha256=hashlib.sha256(inspect.getsource(Provider.predict).encode()).hexdigest(),
            site_gpu=gpu,noise_rows=rows,noise=dict(path=str(path),sha256=sha(path)),frames=12,
            original_panel_modified=False,candidate_outputs_examined=False,
            model_loads=0,model_forwards=0,optimizer_invocations=0,physics_integrations=0,
            model_or_native_admission=False)
        p=output/"ACTUAL.json";p.write_text(json.dumps(actual,indent=2)+"\n")
        print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in("spec_path","panel_path","output"):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
