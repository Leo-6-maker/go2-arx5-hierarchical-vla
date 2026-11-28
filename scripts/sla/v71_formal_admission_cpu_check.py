"""Exercise real formal-entry rejection before CUDA/model allocation or effects."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def run(output):
    import v7_frozen_expert_formal as formal
    assert "jax" not in sys.modules
    checks=[]
    with TemporaryDirectory(prefix="v71-formal-negative-")as folder:
        root=Path(folder)
        base=dict(scope=formal.SCOPE,reviewed_plan=formal.REVIEW,end_step=250,formal_updates=250,engineering_updates=0)
        for name in ("already_started","unknown_existing_run","missing_real_GPU_and_Core_receipts","old_plan_identity"):
            case=root/name;case.mkdir()
            binding=dict(base)
            if name=="already_started":(case/"START.json").write_text("{}")
            if name=="unknown_existing_run":(case/"FROZEN_SHARED_EXPERT").mkdir()
            if name=="old_plan_identity":binding["reviewed_plan"]="8e6ffa192d3e6c0adce7e2f89ca97e8ea20f461a"
            (case/"BINDING.json").write_text(json.dumps(binding))
            before=set(case.iterdir())
            try:formal.main(case)
            except (KeyError,ValueError,RuntimeError,AssertionError):pass
            else:raise AssertionError("Unsafe formal entry admitted:"+name)
            assert "jax" not in sys.modules and set(case.iterdir())==before
            checks.append(name)
    value=dict(status="REAL_FORMAL_ENTRY_NEGATIVE_CPU_CHECK_PASS_NOT_TRAINING_QUALIFICATION",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        formal_code_sha256=hashlib.sha256(Path(formal.__file__).read_bytes()).hexdigest(),
        reviewed_plan=formal.REVIEW,rejected=checks,CUDA_or_model_imported=False,
        new_PBS_jobs=0,optimizer_updates=0,physics_integrations=0,actual_GPU_qualification=False)
    output.open("x").write(json.dumps(value,indent=2)+"\n")
    print(output,hashlib.sha256(output.read_bytes()).hexdigest())


if __name__=="__main__":run(Path(sys.argv[1]))
