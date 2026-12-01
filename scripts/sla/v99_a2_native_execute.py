"""Approved A2 cold binding to the original finite D9 dispatcher, no new scheduler."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_native_entry import entry
import v97_d9_prepare as preparation
import v97_d9_run as dispatch
import v99_native_execute as old

STAGE='V99/A2_NATIVE_ENTRY_01'
ROSTER='V99/A2_ROSTER_01.json'
NOISE='V99/A2_CUDA_NOISE_01.json'
CARD='V99_D9_F1_A2_QUAL_01'


def history(root):
    old.history(root)
    s=root/'V99/NATIVE_ENTRY_03';c=read(s/'STAGE_CLOSE_ACTUAL.json')
    assert c['known_native_ticks']==24203 and c['unknown_native_results']==0
    assert c['component_counts']==dict(START=12,COMPLETE=12)
    assert all(read(p)['status']=='CLOSED'for p in s.rglob('LEASE.json'))
    u=subprocess.run(['systemctl','--user','show','wm02-V99-T1-QUAL-02.service',
        '-p','MainPID','-p','ActiveState','-p','ControlGroup'],capture_output=True,text=True,check=True).stdout
    assert'MainPID=0'in u and'ActiveState=inactive'in u and'ControlGroup=\n'in u
    before=read(root/'V99/T1_NATIVE_SETTLEMENT_01/PUBLIC_ACTUAL.json')
    assert before['resources']['D9_GPU_seconds']+5400<=6000
    assert before['resources']['cumulative_experience']['experience_GPU_seconds']+5400<=16000
    return before


def prepare(root):
    history(root);grant=root/'V99/A2_USER_ALLOCATION_ACTUAL.json';g=read(grant)
    assert g['actual_grant']and g['V99_A2_actual_scientific_grant']
    assert g['approved_proposal_SHA']=='b1705aa452662f331a28ccfd8487cca32cc77c3c'
    assert sha(Path(g['approved_proposal']['path']))==g['approved_proposal']['sha256']
    previous=read(root/'V97/D9_ROSTER.json');bindings=read(Path(previous['source_bindings']['path']))
    assert sha(Path(previous['source_bindings']['path']))==previous['source_bindings']['sha256']
    first=dict(previous['cards'][0],id=CARD,policy_seed=531986000,
        source_unused_V96_slot='V99_ADDITIONAL_A2_NATIVE_01',source_slot_scene='NEW_SCIENTIFIC_SLOT_NOT_CRITIC')
    cards=[first]+previous['cards'][1:]
    write(root/'V99/A2_SOURCE_BINDINGS_01.private.json',dict(bindings,**{CARD:bindings['V97_D9_F1_FIT_01']}))
    roster=dict(previous,cards=cards,actual_grant=ref(grant),approved_proposal=g['approved_proposal'],
        original_roster=ref(root/'V97/D9_ROSTER.json'),v99_A2_qualification=True,
        source_bindings=ref(root/'V99/A2_SOURCE_BINDINGS_01.private.json'),
        caps=dict(requests=120,components=360,GPU_seconds=5400),
        actual_scientific_role='V99_A2_D9_F1_THEN_F2')
    write(root/ROSTER,roster)
    f,digest=old.rebound(preparation.prepare,[
        ("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),
        ("rp=root/'V97/D9_ROSTER.json'",f"rp=root/'{ROSTER}'"),
        ("remaining=int(6000-old['model_process_seconds']-old['noise_GPU_seconds'])","remaining=5390"),
        ("assert remaining>5400","assert remaining+10<=5400"),
        ("max_gpu_hours=remaining/3600","max_gpu_hours=1.5"),
        ("comparison_model=model,v97_roster=ref(rp),v97_root=str(root)",
         "comparison_model=model,v97_roster=ref(rp),v97_root=str(root),actual_scientific_role='V99_A2_D9_F1_THEN_F2'"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'"),
        ("terminal_fence_path='/dev/shm/V97-PREFLIGHT-NOT-ACTIVE/terminal'",
         "terminal_fence_path='/dev/shm/V99-A2-PREFLIGHT-NOT-ACTIVE/terminal',new_model_generations_budget=40")])
    f(root)
    write(root/STAGE/'A2_PREPARATION_ACTUAL.json',dict(source=ref(Path(__file__)),actual_grant=ref(grant),
        rebound_function_SHA256=digest,new_model_calls=0,physics_ticks=0,per_card_resident_GPU_cap_seconds=1800))


def proof_native(root):
    old.STAGE=STAGE;old.CARD=CARD;old.proof_native(root)
    p=read(root/STAGE/'STATIC_PREPARED.json')
    for row in p['cases'][1:]:assert entry().case_main(Path(row['spec']['path']),None,preflight=True)==0
    import v99_local_timing_candidate as a2
    import v99_genuine_only_selection as selector
    g=read(root/'V99/A2_USER_ALLOCATION_ACTUAL.json')
    assert sha(Path(a2.__file__))==g['A2_candidate_SHA256']
    assert sha(Path(selector.__file__))==g['genuine_selector_SHA256']
    proof=read(root/'V99/ACCEL_CPU_02/RESULT.private.json')
    assert len(proof['rows'])==29 and all(r['A2']['status']=='PASS'for r in proof['rows'])
    denied=selector.select(root/'V99/NATIVE_ENTRY_03/V99_D9_F1_T1_QUAL_01')
    assert denied['selected_genuine']==3 and denied['selected_continuation']==0 and not denied['genuine_only_selection_pass']
    write(root/STAGE/'A2_ALL_THREE_COLD_ENTRY_CPU_ACTUAL.json',dict(cases=p['cases'],
        unchanged_T1_real_archive_proof=ref(root/STAGE/'WORKER_BUNDLE_CPU_03_ACTUAL.json'),
        A2_candidate=ref(Path(a2.__file__)),genuine_selector=ref(Path(selector.__file__)),
        original_29_complete_entry_result_reused=ref(root/'V99/ACCEL_CPU_02/RESULT.private.json'),
        old_real_data_still_denied=True,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0))


def proof(root):
    old.STAGE=STAGE;old.CARD=CARD
    f,_=old.rebound(old.proof,[("str(Path(__file__))","str(Path(__file__).parent/'v99_a2_native_execute.py')")])
    f(root)


def noise(root):
    import jax
    import numpy as np
    from contextlib import closing
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    worker=read(root/STAGE/'WORKER_CANDIDATE.json');roster=read(root/ROSTER)
    assert jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
    prior=[]
    for n in ['V96/CUDA_NOISE.json','V97/D9_CUDA_NOISE.json','V98/D9_CUDA_NOISE.json','V99/T1_CUDA_NOISE.json']:
        prior+=read(root/n)['tensors']
    oldkeys={v['noise_id']for v in prior};oldhashes={v['gpu_sha256']for v in prior};rows=[]
    original=read(root/'V97/D9_CUDA_NOISE.json')
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):
        site=read(Path(worker['site_binding']['path']))
        resource=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        start=time.monotonic()
        for card in roster['cards']:
            for q in range(120):
                key=card['policy_seed']+q
                digest=hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(key),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
                if card['id']==CARD:assert key not in oldkeys and digest not in oldhashes
                else:
                    matches=[v for v in original['tensors']if v['case']==card['id']and v['query']==q]
                    assert len(matches)==1 and matches[0]['noise_id']==key and matches[0]['gpu_sha256']==digest
                rows.append(dict(case=card['id'],query=q,noise_id=key,gpu_sha256=digest))
        elapsed=time.monotonic()-start;assert elapsed<10
        write(root/NOISE,dict(plan=preparation.PLAN,roster=ref(root/ROSTER),tensors=rows,
            measured_GPU_seconds=elapsed,new_Q_tensors=120,verified_reused_F2_tensors=240,
            original_F2_noise_charge_not_repeated=True,new_GPU_verification_time_charged=True,
            resource_actual=resource,model_calls=0,physics_ticks=0,optimizer_updates=0))


def seal(root):
    f,_=old.rebound(preparation.seal,[("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'",2)])
    f(root)


def run(root):
    before=history(root)
    changes=[("out=root/'V97/D9_ENTRY_02'",f"out=root/'{STAGE}'"),
        ("assert 8+7+6+3==24 and 190265+249921<=856872 and 580+600<=2880 and 1350+1800<=8700",
         "assert 11+3<=26 and 227374+107109<=928278 and 588+120<=2960 and 1374+360<=8940"),
        ("cap_GPU_seconds=6000,cap_starts=3,cap_ticks=107109,cap_requests=120,cap_components=360",
         "cap_GPU_seconds=5400,cap_starts=3,cap_ticks=107109,cap_requests=120,cap_components=360,per_card_GPU_cap=1800"),
        ("noise=read(root/'V97/D9_CUDA_NOISE.json')",f"noise=read(root/'{NOISE}')"),
        ("prior_model_seconds=old_entry['model_process_seconds']","prior_model_seconds=0. # Historical D9 costs separately retained."),
        ("deadline=min(parent['deadline_epoch'],gpu_clock+6000-noise['measured_GPU_seconds']-prior_model_seconds)-180",
         "phase_start=gpu_clock if index==0 else values[-1]['card_terminal_epoch']\n            deadline=min(parent['deadline_epoch'],gpu_clock+5400-noise['measured_GPU_seconds'],phase_start+1800-(noise['measured_GPU_seconds'] if index==0 else 0))-180"),
        ("assert record['native_ticks']<=35703 and record['model_requests']<=40",
         "record['card_terminal_epoch']=time.time()\n                    record['card_GPU_seconds_before_worker_shutdown']=time.time()-phase_start+(noise['measured_GPU_seconds'] if index==0 else 0)\n                    assert record['card_GPU_seconds_before_worker_shutdown']<1800\n                    assert record['native_ticks']<=35703 and record['model_requests']<=40"),
        ("status='V97_D9_FINITE_STAGE_TERMINAL'","status='V99_A2_D9_FINITE_STAGE_TERMINAL'")]
    f,digest=old.rebound(dispatch.run,changes)
    write(root/STAGE/'A2_DISPATCH_BINDING_ACTUAL.json',dict(source=ref(Path(__file__)),actual_grant=ref(root/'V99/A2_USER_ALLOCATION_ACTUAL.json'),
        rebound_function_SHA256=digest,prior_D9_GPU_seconds=before['resources']['D9_GPU_seconds'],
        no_new_scheduler=True,no_automatic_F9=True))
    f(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','proof','proof_native','noise','seal','run']);p.add_argument('root',type=Path);a=p.parse_args();globals()[a.mode](a.root)
