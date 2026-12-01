"""Rebuild small derived target files from existing Hopper data and Core W*."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned,validate_arrays
from v97_f9_pair_train import write


def array_hash(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    ready=root/'V913/READY_01';source=ready/'CORE';cb=read(source/'CORE_BINDING.json')
    old=read(root/'V912/READY_01/HOPPER_BINDING.json')
    admission=read(pinned(old['native_data_admission']));assert admission['passed']and len(admission['episodes'])==3
    for name,digest in cb['sources'].items():
        assert sha(ready/'CODE'/name)==digest,name
    with np.load(pinned(old['dataset']))as f:original={k:f[k].copy()for k in f.files}
    rows=read(pinned(old['rows']));validate_arrays(original,rows)
    with np.load(source/'W_STAR.private.npz')as f:idx=f['rows'];W=f['physical_H40'].copy()
    assert sha(source/'W_STAR.private.npz')==cb['common_W_star_SHA256']
    witness={k:v.copy()for k,v in original.items()}
    for i,value in zip(idx,W,strict=True):
        T=matrix10(value);mask=original['common_fit_mask'][i]
        witness['target_position'][i,mask]=T[mask,:3,3];witness['target_rotation'][i,mask]=T[mask,:3,:3]
    is_old=np.array([r['origin']=='OLD'for r in rows],bool)
    hashes=read(source/'DERIVED_ARRAY_HASHES.json')
    for name,a in [('TEACHER',original),('WITNESS',witness)]:
        a['is_old']=is_old
        assert {k:array_hash(v)for k,v in a.items()}==hashes[name],name
        with(ready/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**a)
    methods=cb['methods']
    for m in methods:
        p=ready/(m['target']+'.npz');m['dataset']=dict(path=str(p),sha256=sha(p))
    first=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-v913-overnight-20261202-01/V913-NIGHT-FIRST4-100-01/run')
    b=dict(cb,methods=methods,user_allocation=dict(path=str(source/'NIGHT_AUTHORIZATION_AND_BINDING_ACTUAL.json'),sha256=sha(source/'NIGHT_AUTHORIZATION_AND_BINDING_ACTUAL.json')),
        original_dataset=old['dataset'],rows=old['rows'],visits=old['visits'],native_data_admission=old['native_data_admission'],
        CPU_qualification=dict(path=str(source/'CPU_QUALIFICATION_ACTUAL.json'),sha256=sha(source/'CPU_QUALIFICATION_ACTUAL.json')),
        role_runs={m['id']:str(first/m['id'])for m in methods},
        gate100_paths={m['id']:str(root/'V913/GATES'/(m['id']+'_CORE100_ACTUAL.json'))for m in methods},
        code_hashes={p.name:sha(p)for p in (ready/'CODE').glob('*.py')},
        Core_original_binding_SHA256=sha(source/'CORE_BINDING.json'),Core_derived_arrays_exact=True)
    write(ready/'HOPPER_BINDING.json',b)
    print('V913_HOPPER_DERIVED_ARRAYS_EXACT_ALL_MEMBERS_READY',[(m['id'],m['eligible'])for m in methods],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
