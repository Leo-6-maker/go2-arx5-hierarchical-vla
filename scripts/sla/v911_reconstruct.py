"""Prospectively registered finite frozen CPU head reconstruction; no optimizer."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from scripts.pi0294.e1.journal import Journal


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def run(root):
    import jax
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='cpu'
    from f6_head_train import restore as oldrestore
    import f7_bounded_decoder as oldhead
    from v97_f9_pair_train import restore
    from v97_pose_math import head_logits
    from v96_f9_full_action_cpu import decode
    inputs=root/'V911/INPUTS_01';audit=read(inputs/'INPUT_AND_SPLIT_AUDIT_ACTUAL.json')
    catalog=read(pinned(audit['catalog']));binding=root/'V911/USER_TASK_BINDING_ACTUAL.json'
    assert read(binding)['actual_goal_activated']and read(binding)['new_formal_updates_allocated']==0
    arows=audit['missing_B0_TRAIN'];mrows=audit['missing_M250_new_TRAIN']
    assert len(arows)==282 and len(mrows)==42
    assert all(catalog[i]['head_train']for i in arows+mrows)
    out=root/'V911/CPU_HEAD_RECONSTRUCTION_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(schema='V911_FINITE_MISSING_CPU_HEAD_ENGINEERING_CALLS',
        epoch=time.time(),authorization_SHA256=sha(binding),catalog_SHA256=sha(inputs/'CATALOG.private.json'),
        B0_rows=arows,M250_rows=mrows,maximum_calls=324,
        incomplete_context_rows=[i for i in arows+mrows if catalog[i]['context_status']!='COMPLETE'],
        incomplete_context_predictions_not_executable_witnesses=True,
        scientific_role_budget_reallocated=False,CPU_only=True,no_new_Control_or_prefix_forward=True,
        no_model_optimizer_updates=True,no_physics=True,source_SHA256=sha(Path(__file__))))
    journal=Journal(out/'JOURNAL','V911_MISSING_FROZEN_CPU_HEAD_01')
    with np.load(root/'V910/F9_DATA_01/DATA.npz')as f:a={k:f[k].copy()for k in f.files}
    with np.load(root/'F6/CACHE_02/CACHE.npz')as f:base=[f['base'].copy()]
    for i in range(1,4):
        with np.load(root/f'V910/F9_CACHE_0{i}/CACHE.npz')as f:base.append(f['base'].copy())
    base=np.concatenate(base);assert base.shape==(414,40,10)
    behavior=read(root/'V97/D9_ROSTER.json')['behavior'];b=pinned(behavior['head_binding'])
    assert sha(Path(oldhead.__file__))==behavior['decoder_SHA256']
    (params,_),step=oldrestore(b.parent/'STEP0250',sha(b));assert step==250
    completed=[]
    for role,indices in [('B0',arows),('M250',mrows)]:
        if role=='M250':
            states=root/'V910/F9_STATES_01';(params,_),step=restore(states/'M/STEP0250',sha(states/'HOPPER_BINDING.json'),'M','FORMAL');assert step==250
        for i in indices:
            payload=dict(component=role,row=i,input_SHA256=sha(root/'V910/F9_DATA_01/DATA.npz'),CPU=True)
            def operation():
                z=np.asarray(oldhead.head_logits(params,a['x'][i:i+1]))if role=='B0'else np.asarray(head_logits(params,a['x'][i:i+1]))
                value=oldhead.numpy_decode(base[i:i+1],a['previous'][i:i+1],z)['physical_H40'][0]if role=='B0'else decode(base[i],z[0])
                assert value.shape==(40,10)and np.isfinite(value).all()
                path=out/f'{role}_{i:03d}.npz'
                with path.open('xb')as f:np.savez_compressed(f,physical_H40=value,logits=z)
                return dict(path=str(path),sha256=sha(path))
            result=journal.once(f'{role}-{i:03d}',payload,operation)
            completed.append(dict(role=role,row=i,output=result))
        print(role,len(indices),'COMPLETE',flush=True)
    assert len(completed)==324
    write(out/'ACTUAL.json',dict(schema='V911_FINITE_FROZEN_CPU_HEAD_RECONSTRUCTION_ACTUAL',
        intent_SHA256=sha(out/'INTENT.json'),outputs=completed,component_START=324,component_COMPLETE=324,
        B0_calls=282,M250_calls=42,Control_or_prefix_calls=0,model_optimizer_updates=0,physics_ticks=0,
        separate_authorized_engineering_scope=True,old_scientific_2905_START_2902_COMPLETE_unchanged=True))
    print('324_FROZEN_CPU_HEAD_CALLS_COMPLETE',flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
