"""Rebuild M4 from existing source arrays plus Core-qualified measured features."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v97_f9_pair_train import write


def array_hash(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()


def run(root):
    ready=root/'V913/READY_M4_01';core=ready/'CORE';old=root/'V913/READY_01'
    original=read(old/'HOPPER_BINDING.json');c=read(core/'CORE_BINDING.json')
    assert c['plan_SHA']==original['plan_SHA']=='b4a4e515f5ec1c3333bd1808a47836c5afd5f5da'
    assert len(c['methods'])==1 and c['methods'][0]['id']=='M4'
    assert read(core/'NATIVE_BASE6_PORT_ACTUAL.json')['passed']
    role=c['methods'][0];assert role['precursor']=='M3'and role['eligible']and role['base6']
    precursor=next(x for x in original['methods']if x['id']=='M3')
    for key in ['representation','target','retention_lambda','init_seed','formal_cap','fixed_cap','engineering_updates']:
        assert role[key]==precursor[key],key
    with np.load(pinned(precursor['dataset']))as f:data={k:f[k].copy()for k in f.files}
    with np.load(core/'BASE6.private.npz')as f:features=f['all414'].copy()
    assert data['x'].shape==(414,2336)and features.shape==(414,6)
    data['x']=np.concatenate([data['x'],features],axis=1)
    assert {k:array_hash(v)for k,v in data.items()}==read(core/'DERIVED_ARRAY_SHA256.json')
    with(ready/'DATA_M4.npz').open('xb')as f:np.savez_compressed(f,**data)
    role=dict(role,dataset=dict(path=str(ready/'DATA_M4.npz'),sha256=sha(ready/'DATA_M4.npz')))
    b=dict(original,methods=[role],CPU_qualification=dict(path=str(core/'CPU_QUALIFICATION_ACTUAL.json'),sha256=sha(core/'CPU_QUALIFICATION_ACTUAL.json')),
        base6_qualification=dict(path=str(core/'BASE6_QUALIFICATION_ACTUAL.json'),sha256=sha(core/'BASE6_QUALIFICATION_ACTUAL.json')),
        native_base6_port=dict(path=str(core/'NATIVE_BASE6_PORT_ACTUAL.json'),sha256=sha(core/'NATIVE_BASE6_PORT_ACTUAL.json')),
        base6_arrays=dict(path=str(core/'BASE6.private.npz'),sha256=sha(core/'BASE6.private.npz')),
        role_runs={'M4':'/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-v913-overnight-20261202-01/V913-NIGHT-M4-100-01/run/M4'},
        gate100_paths={'M4':str(root/'V913/GATES/M4_CORE100_ACTUAL.json')},
        code_hashes={p.name:sha(p)for p in(ready/'CODE').glob('*.py')},
        Core_original_binding_SHA256=sha(core/'CORE_BINDING.json'),Core_derived_arrays_exact=True,
        deferred_task_first_secondary_role=True,unchanged_original_M4_allocation=True,
        no_inheritance_of_M3_or_any_failed_endpoint=True)
    write(ready/'HOPPER_BINDING.json',b)
    from v913_contract import load
    load(ready/'HOPPER_BINDING.json','M4')
    print('M4_HOPPER_ORIGINAL_ARRAYS_PLUS_REAL_BASE6_EXACT_AND_CONTRACT_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
