"""Prediction reuse only: isolate jaw and motion failures without new head calls."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import numpy as np
from v97_f9_dataset_contract import read,sha
import v910_f9_native_shadow as shadow


def run(root):
    prepared=root/'V910/F9_PARTITION_01';assert not prepared.exists();prepared.mkdir(mode=0o700)
    jobs=[]
    cases=[('CORRECTION_HELDOUT',i,root/'V910/COLLECTION_ENTRY_03B/V97_D9_F2_HEAD_HELD_01',
        root/f'V910/F9_EVAL_02/M0250_{i:03d}.npz',root/f'V910/F9_DIAGNOSTICS_01/F7B_{i:03d}.npz')for i in range(402,414)]
    rows=read(root/'V910/F9_DATA_01/ROWS.json')
    for q in [1,20,40,60]:
        cases.append(('G02_PRIOR_TRAIN_DIAGNOSTIC',q,root/'V96/ENTRY_02/V95X_F7B_DATA_11',
            root/f'V910/F9_DIAGNOSTICS_01/G02_M0250_q{q:04d}.npz',None))
    for scope,i,case,p,oldpath in cases:
        with np.load(p)as f:new=f['physical_H40'].copy()
        if scope=='CORRECTION_HELDOUT':
            q=rows[i]['query']
            with np.load(oldpath)as f:previous=f['physical_H40'].copy()
            with np.load(root/'V910/F9_CACHE_03/CACHE.npz')as f:raw=f['base'][i-402].copy()
            with np.load(root/'V910/F9_DATA_01/DATA.npz')as f:x=f['x'][i]
            normalized=np.zeros((1,40,32),np.float32);normalized[0,:,:7]=x[2048:2328].reshape(40,7)
        else:
            q=i
            archive=next(v for v in read(root/'V910/F9_DIAGNOSTICS_01/G02_LOCKED_ANCHORS.json')['anchors']if v['query']==q)
            with np.load(archive['neural_archive'])as f:previous=f['physical_F7B_H40'].copy();raw=f['raw_Control_H40'].copy();normalized=f['normalized'].copy()
        motion=new.copy();motion[:,9]=previous[:,9]
        jaw=raw.copy();jaw[:,9]=new[:,9]
        for variant,value in [('M_MOTION_FROZEN_F7B_JAW',motion),('CONTROL_MOTION_M_JAW',jaw),('FROZEN_F7B',previous)]:
            path=prepared/f'{scope}_{q:04d}_{variant}.npz'
            with path.open('xb')as f:np.savez_compressed(f,physical_H40=value,normalized=normalized)
            jobs.append(dict(role=variant,step=250,query=q,case=case,prediction=path,normalized=normalized,
                scope=scope,normalization='SAME_FROZEN_BASE_NORMALIZED_ACTIVE7_PADDING_IGNORED_BY_GEOMETRY'))
    source=inspect.getsource(shadow.run)
    assert source.count("out=root/'V910/F9_NATIVE_SHADOW_01'")==1
    source=source.replace("out=root/'V910/F9_NATIVE_SHADOW_01'","out=root/'V910/F9_NATIVE_SHADOW_PARTITION_01'")
    assert source.count('results=[];contexts={}')==1
    source=source.replace('results=[];contexts={}','jobs=counterfactual_jobs\n    results=[];contexts={}')
    namespace=dict(shadow.run.__globals__,counterfactual_jobs=jobs)
    exec(compile(source,'<V910-prediction-partition-CPU-only>','exec'),namespace)
    namespace['run'](root)
    actual=read(root/'V910/F9_NATIVE_SHADOW_PARTITION_01/ACTUAL.json')
    summaries=[dict(variant=variant,scope=scope,n=sum(r['role']==variant and r['scope']==scope for r in actual['rows']),
        original_L1_pass=sum(r['role']==variant and r['scope']==scope and r['original_full_L1_H40_G7_CPU_pass']for r in actual['rows']))
        for variant in ['M_MOTION_FROZEN_F7B_JAW','CONTROL_MOTION_M_JAW','FROZEN_F7B']for scope in ['CORRECTION_HELDOUT','G02_PRIOR_TRAIN_DIAGNOSTIC']]
    result=dict(schema='V910_F9_JAW_MOTION_PARTITION_COUNTERFACTUAL',summaries=summaries,
        compiled_shadow_sha256=sha(root/'V910/F9_NATIVE_SHADOW_PARTITION_01/ACTUAL.json'),
        same_original_L1_function=True,rebound_CPU_runner_SHA256=hashlib.sha256(source.encode()).hexdigest(),
        original_runner_SHA256=sha(Path(shadow.__file__)),source_SHA256=sha(Path(__file__)),
        new_head_or_SLA_calls=0,optimizer_updates=0,physics_ticks=0,
        counterfactual_not_a_registered_native_policy_or_promotion=True)
    with(prepared/'ACTUAL.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
