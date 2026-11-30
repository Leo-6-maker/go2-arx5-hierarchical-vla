"""Explicit NIGHT allocation bound to the existing finite D9 dispatcher.

No second scheduler: the original run/prepare functions are reused with a cold
output directory, pinned role, new noise identity and cumulative GPU charging.
"""
import argparse
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import sys
import time
from v94_r4_experience_prepare import read,ref,sha,write
import v97_d9_prepare as preparation
import v97_d9_run as dispatch
from v97_d9_native_entry import entry,role

STAGE='V98/D9_ENTRY_01'
ROSTER='V98/D9_SUCCESSOR_ROSTER.json'
NOISE='V98/D9_CUDA_NOISE.json'
FIRST='V97_D9_F1_CLOCK_SUCCESSOR_01'


def prior_seconds(root):
    a=read(root/'V97/D9_ENTRY_01/STAGE_CLOSE_ACTUAL.json')
    b=read(root/'V97/D9_ENTRY_02/STAGE_CLOSE_ACTUAL.json')
    assert b['unknown_native_results']==0 and b['known_native_ticks']==6453
    assert b['component_counts']==dict(START=6,COMPLETE=6)
    for stage in ['V97/D9_ENTRY_01','V97/D9_ENTRY_02']:
        assert all(read(p)['status']=='CLOSED'for p in(root/stage).rglob('LEASE.json'))
    unit=subprocess.run(['systemctl','--user','show','wm02-V97-D9-02.service','-p','MainPID','-p','ActiveState'],capture_output=True,text=True,check=True).stdout
    assert 'MainPID=0'in unit and 'ActiveState=inactive'in unit
    return a['model_process_seconds']+b['model_process_seconds']


def rebound(function,changes):
    source=inspect.getsource(function)
    for change in changes:
        before,after=change[:2];count=change[2]if len(change)==3 else 1
        assert source.count(before)==count,(function.__name__,before)
        source=source.replace(before,after)
    namespace=dict(function.__globals__)
    namespace.update(prior_seconds=prior_seconds)
    exec(compile(source,'<V98-existing-D9-cold-scope-and-cumulative-accounting>','exec'),namespace)
    return namespace[function.__name__],hashlib.sha256(source.encode()).hexdigest()


def prepare(root):
    grant=read(root/'V98/USER_NIGHT_ALLOCATION_ACTUAL.json')
    assert grant['actual_grant'] and grant['clock_successor_explicitly_approved']
    assert grant['night_start_epoch']==1796065859 and grant['night_deadline_epoch']==1796094659
    prior_seconds(root)
    previous=read(root/'V97/D9_ROSTER.json')
    bindings=read(Path(previous['source_bindings']['path']))
    assert sha(Path(previous['source_bindings']['path']))==previous['source_bindings']['sha256']
    bindings=dict(bindings);bindings[FIRST]=bindings['V97_D9_F1_FIT_01']
    write(root/'V98/D9_SOURCE_BINDINGS.private.json',bindings)
    cards=[dict(c)for c in previous['cards']]
    cards[0].update(id=FIRST,source_unused_V96_slot='V95X_F7B_DATA_05',source_slot_scene='CHV1-TRAIN-F2-G07',policy_seed=531984000)
    roster=dict(previous,actual_grant=ref(root/'V98/USER_NIGHT_ALLOCATION_ACTUAL.json'),cards=cards,
        clock_successor=ref(root/'V98/D9_CLOCK_SUCCESSOR_PROPOSED_REGISTRY.json'),
        source_bindings=ref(root/'V98/D9_SOURCE_BINDINGS.private.json'),
        original_heldout6_unstarted=False,remaining_critic5_unstarted=True,source=ref(Path(__file__)))
    write(root/ROSTER,roster)
    f,d=rebound(preparation.prepare,[
        ("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),
        ("rp=root/'V97/D9_ROSTER.json'",f"rp=root/'{ROSTER}'"),
        ("remaining=int(6000-old['model_process_seconds']-old['noise_GPU_seconds'])","remaining=int(6000-prior_seconds(root)-old['noise_GPU_seconds'])"),
        ("deadline=min(time.time()+remaining,1796445712)","deadline=min(time.time()+remaining,1796094659,1796445712)"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'")])
    f(root)
    write(root/STAGE/'REBIND_PREPARATION_ACTUAL.json',dict(source=ref(Path(__file__)),rebound_function_SHA256=d,
        prior_model_seconds_charged=prior_seconds(root),new_model_calls=0,physics_ticks=0,optimizer_updates=0))


def proof(root):
    import v96_f7b_provider as old
    import v97_d9_provider as current
    from v97_d9_boundary import __file__ as boundary
    from v97_teacher_external_prefix import __file__ as synchronizer
    assert current.Provider.predict is old.Provider.predict
    clock=read(root/'V97/D9_CLOCK_CPU_03/PUBLIC_ACTUAL.json')
    negative=read(root/'V97/EXTERNAL_PREFIX_NEGATIVE_CPU_01/PUBLIC_ACTUAL.json')
    assert clock['candidate_original_full_H40_pass']
    assert sha(Path(synchronizer))==clock['synchronizer_SHA256']==negative['synchronizer_SHA256']
    assert sha(Path(boundary))==negative['boundary_SHA256']
    assert len(negative['rejected_unchanged_fixtures'])==17
    assert all(x['rejected']and x['state_unchanged']for x in negative['rejected_unchanged_fixtures'])
    out=root/STAGE;m=entry();reg=read(out/'COMPARISON.json');r=role(reg)
    assert [c['head_split']for c in r['cards']]==['TRAIN','TRAIN','CORRECTION_HELDOUT']
    for c in read(out/'STATIC_PREPARED.json')['cases']:
        assert m.case_main(Path(c['spec']['path']),None,preflight=True)==0
    write(out/'WORKER_BUNDLE_CPU_03_ACTUAL.json',dict(actual_worker_imports_and_scope_CPU_pass=True,
        frozen_prediction_same_function_object=True,runtime_files={p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        reused_exact_clock_replay=ref(root/'V97/D9_CLOCK_CPU_03/PUBLIC_ACTUAL.json'),
        reused_exact_17_negatives=ref(root/'V97/EXTERNAL_PREFIX_NEGATIVE_CPU_01/PUBLIC_ACTUAL.json'),
        new_cold_three_entry_binding_pass=True,physics_ticks=0,model_calls=0,optimizer_updates=0,source=ref(Path(__file__))))


def noise(root):
    import jax
    import numpy as np
    from contextlib import closing
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    w=read(root/STAGE/'WORKER_CANDIDATE.json');r=read(root/ROSTER)
    assert jax.default_backend()=='gpu' and not jax.config.jax_enable_x64
    with closing(OwnerLock(Path(w['neural_owner_lock']))):
        site=read(Path(w['site_binding']['path']))
        resource=check_gpu(w['GPU_uuid'],w['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        start=time.monotonic();prior=read(root/'V97/D9_CUDA_NOISE.json');old96=read(root/'V96/CUDA_NOISE.json')
        forbidden={x['gpu_sha256']for x in prior['tensors']+old96['tensors']}
        rows=[x for x in prior['tensors']if x['case']!= 'V97_D9_F1_FIT_01']
        assert len(rows)==240
        for q in range(120):
            seed=531984000+q
            d=hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(seed),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
            assert d not in forbidden
            rows.append(dict(case=FIRST,query=q,noise_id=seed,gpu_sha256=d))
        measured=time.monotonic()-start
        write(root/NOISE,dict(plan=preparation.PLAN,roster=ref(root/ROSTER),tensors=rows,
            measured_GPU_seconds=prior['measured_GPU_seconds']+measured,new_noise_GPU_seconds=measured,
            old_noise_GPU_seconds=prior['measured_GPU_seconds'],original_F2_noise_reused_exactly=True,
            resource_actual=resource,model_calls=0,physics_ticks=0,optimizer_updates=0,source=ref(Path(__file__))))


def seal(root):
    f,_=rebound(preparation.seal,[("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'",2)]);f(root)


def run(root):
    f,d=rebound(dispatch.run,[
        ("out=root/'V97/D9_ENTRY_02'",f"out=root/'{STAGE}'"),
        ("assert 8+7+6+3==24 and 190265+249921<=856872 and 580+600<=2880 and 1350+1800<=8700",
         "assert 8+8+5+3==24 and 190265+285624<=856872 and 580+640<=2880 and 1350+1920<=8700"),
        ("noise=read(root/'V97/D9_CUDA_NOISE.json')",f"noise=read(root/'{NOISE}')"),
        ("prior_model_seconds=old_entry['model_process_seconds']","prior_model_seconds=prior_seconds(root)")])
    write(root/STAGE/'DISPATCH_BINDING_ACTUAL.json',dict(source=ref(Path(__file__)),rebound_function_SHA256=d,
        original_dispatch_source=ref(Path(dispatch.__file__)),existing_single_owner_Journal_and_WorldLock=True))
    f(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','proof','noise','seal','run'],nargs='?');p.add_argument('root',type=Path,nargs='?')
    p.add_argument('--worker',type=Path);p.add_argument('--case',type=Path);p.add_argument('fd',type=int,nargs='?');a=p.parse_args()
    # Existing dispatcher invokes __file__ (its original v97_d9_run.py), whose
    # case/worker entry remains imported from this same cold PYTHONPATH.
    globals()[a.mode](a.root)
