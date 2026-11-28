"""Read saved FE250 private IO deltas; no forward, gradient or optimizer."""
import argparse,json
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import pin,read,require,sha
from scripts.pi0292.durable import write

def stats(old,new):
    a,b=np.asarray(old,dtype=np.float64),np.asarray(new,dtype=np.float64)
    delta=b-a;norm=float(np.linalg.norm(a));change=float(np.linalg.norm(delta))
    return dict(elements=a.size,changed_elements=int(np.count_nonzero(a!=b)),
        delta_L2=change,relative_L2=None if norm==0 else change/norm,
        maximum_absolute=float(np.max(np.abs(delta))),mean_absolute=float(np.mean(np.abs(delta))))

def run(parent,candidate,output):
    require(not output.exists(),"Preserve the first full private IO audit")
    prior=read(pin(parent/"CHECKPOINT.json","e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e"))
    current=read(pin(candidate/"CHECKPOINT.json","a0e51b7a2339c31f2b6476c96d8b82ad8b10e7228d60c9e4003a00b1e71de915"))
    rows=[];blocks=[]
    for a,b in zip(prior["arrays"],current["arrays"],strict=True):
        require(a["key"]==b["key"]and a["shape"]==b["shape"],"Same original parameter ABI required")
        if"['target']"not in a["key"]:continue
        x=np.load(pin(parent/a["file"],a["sha256"]),allow_pickle=False)
        y=np.load(pin(candidate/b["file"],b["sha256"]),allow_pickle=False)
        require(np.isfinite(x).all()and np.isfinite(y).all(),"Nonfinite private state")
        rows.append(dict(key=b["key"],shape=b["shape"],**stats(x,y)))
        key=b["key"]
        axis=0 if"action_in_proj"in key and"kernel"in key else(
            y.ndim-1 if"action_out_proj"in key else None)
        if axis is not None:
            require(y.shape[axis]==32,"Original32 FM channels required")
            for name,ids in(("physical_pose",np.arange(6)),("physical_gripper",np.asarray([6])),("padding",np.arange(7,32))):
                blocks.append(dict(key=key,block=name,channel_indices=ids.tolist(),
                    **stats(np.take(x,ids,axis=axis),np.take(y,ids,axis=axis))))
    require(len(rows)==8,"Every original private target array required")
    write(output,dict(status="SAVED_FE250_PRIVATE_IO_PARAMETER_DELTAS_CPU_COMPLETE",code_sha256=sha(Path(__file__)),
        parent_manifest_sha256=sha(parent/"CHECKPOINT.json"),candidate_manifest_sha256=sha(candidate/"CHECKPOINT.json"),
        parameter_rows=rows,channel_blocks=blocks,all_eight_arrays_changed=all(r["changed_elements"]>0 for r in rows),
        causal_submodule_ablation_performed=False,gradient_contribution_not_inferred_from_parameter_delta=True,
        model_forwards=0,optimizer_invocations=0,physics_integrations=0))
    print(output,sha(output),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in("parent","candidate","output"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
