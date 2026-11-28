"""Export a cold-restored FE250 through the unchanged neutral Go2 provider ABI."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from m38_gpu_preflight_v1 import pin,read,sha


def run(cold,core_readback,expected_readback,parent,destination,*,step=250):
    proof=read(pin(core_readback,expected_readback))
    assert step in(250,1000,5000)
    expected_status=("COMPLETE_FE_CHECKPOINT_AND_ACTUAL_PREFIX_CPU_RESTORED_NO_TASK_EVALUATION"if step==250
        else"LONG_FE_COMPLETE_CPU_STATE_AND_ALL_NATIVE_ANCESTORS_RESTORED")
    assert proof["status"]==expected_status
    assert proof["step"]==step and proof["complete_training_state_restored"]
    assert proof["producer_F0_and_complete_terminal_verified"]and not destination.exists()
    assert proof["shared_R4_exact"]and proof["shared_Adam_zero"]and proof["neutral_projection_zero"]
    from v7_parent_anchor_endpoint import export
    model_id=f"FROZEN_EXPERT_{step}"
    record=dict(proof,model_id=model_id,core_readback_sha256=expected_readback,
        endpoint_sha256=proof["checkpoint_seal_sha256"])
    seal=read(pin(cold/f"STEP{step:04d}_SEALED.json",proof["checkpoint_seal_sha256"]))
    provider_sha=export(cold/f"STEP{step:04d}",parent,destination,seal,record,role="V71_FROZEN_SHARED_EXPERT")
    model=read(pin(destination/"CHECKPOINT.json",provider_sha));old=read(parent/"CHECKPOINT.json")
    assert model["role"]=="V71_FROZEN_SHARED_EXPERT"and model["fe_model_id"]==model_id
    assert model["phase"]==step and model["training_receipt_sha256"]==proof["checkpoint_seal_sha256"]
    assert len(model["arrays"])==len(old["arrays"])==29
    assert model["fe_core_readback_sha256"]==expected_readback
    shared=[];target=[]
    for a,b in zip(old["arrays"],model["arrays"],strict=True):
        assert all(a[k]==b[k]for k in("file","key","shape","dtype"))
        x=np.load(pin(destination/b["file"],b["sha256"]),allow_pickle=False)
        assert list(x.shape)==b["shape"]and str(x.dtype)==b["dtype"]and np.isfinite(x).all()
        keys=re.findall(r"\['([^']+)'\]",b["key"])
        assert keys[0]=="parameters"and keys[1]in("shared","target")
        if keys[1]=="shared":
            y=np.load(pin(parent/a["file"],a["sha256"]),allow_pickle=False)
            assert np.array_equal(x,y);shared.append(b["key"])
        else:target.append(b["key"])
    assert all(not model[k]for k in("formal_inference_eligible","native_admission","hardware_allowed","physics"))
    result=dict(status=("FE250_COLD_RESTORED_NEUTRAL_ORIGINAL_ABI_PROVIDER_CPU_READBACK_PASS"if step==250
        else"LONG_FE_COLD_RESTORED_NEUTRAL_ORIGINAL_ABI_PROVIDER_CPU_READBACK_PASS"),
        code_sha256=sha(Path(__file__)),export_code_sha256=sha(Path(__import__('v7_parent_anchor_endpoint').__file__)),
        original_core_readback_sha256=expected_readback,endpoint_seal_sha256=proof["checkpoint_seal_sha256"],
        model_id=model_id,step=step,provider=dict(path=str(destination),sha256=provider_sha),
        serialized_shared_and_LoRA_arrays_equal_R4=len(shared),target_IO_arrays=len(target),
        provider_array_ABI_equal_R4=True,neutral_projection_exactly_removed_for_original_sampler=True,
        model_forwards=0,optimizer_invocations=0,physics_integrations=0,
        offline_scientific_gates_passed=False,native_admission=False)
    p=destination/"CPU_PROVIDER_READBACK.json";p.write_text(json.dumps(result,indent=2)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in("cold","core_readback"):p.add_argument(key,type=Path)
    p.add_argument("expected_readback")
    for key in("parent","destination"):p.add_argument(key,type=Path)
    p.add_argument("--step",type=int,choices=(250,1000,5000),default=250)
    run(**vars(p.parse_args()))
