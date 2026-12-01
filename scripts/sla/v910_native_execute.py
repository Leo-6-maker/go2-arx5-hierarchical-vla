"""V9.10 cold collection stages via the existing D9 dispatcher and Journal."""
import argparse
import os
from pathlib import Path
import subprocess
import time
from v94_r4_experience_prepare import read,ref,sha,write
import v97_d9_prepare as prep
import v97_d9_run as dispatch
from v97_d9_native_entry import entry
import v99_native_execute as original

INDEX=int(os.environ.get('V910_CARD_INDEX','0'))
assert INDEX in (0,1,2)
STAGE=f'V910/COLLECTION_ENTRY_0{INDEX+1}B'
ROSTER=f'V910/COLLECTION_ROSTER_0{INDEX+1}B.json'
NOISE=f'V910/COLLECTION_NOISE_0{INDEX+1}B.json'
CARD=['V99_D9_F1_COLLECT_ONLY_QUAL_01','V97_D9_F2_FIT_01','V97_D9_F2_HEAD_HELD_01'][INDEX]
WINDOW=[1000,1800,1800][INDEX]


def history(root):
    s=root/'V99/A2_NATIVE_ENTRY_01';c=read(s/'STAGE_CLOSE_ACTUAL.json')
    assert c['known_native_ticks']==22077 and c['unknown_native_results']==0
    assert all(read(p)['status']=='CLOSED'for p in s.rglob('LEASE.json'))
    u=subprocess.run(['systemctl','--user','show','wm02-V99-A2-D9-01.service','-p','MainPID','-p','ActiveState','-p','ControlGroup'],capture_output=True,text=True,check=True).stdout
    assert 'MainPID=0'in u and 'ActiveState=inactive'in u and 'ControlGroup=\n'in u
    totals=dict(starts=0,ticks=0,combos=0,components=0,GPU_seconds=0.)
    for i in range(INDEX):
        p=root/f'V910/COLLECTION_ENTRY_0{i+1}B';v=read(p/'STAGE_CLOSE_ACTUAL.json')
        assert v['unknown_native_results']==0 and len(v['results'])==1
        r=v['results'][0];assert r['safe_terminal']and r['data_gate']
        assert read(p/'NATIVE_DATA_ADMISSION_ACTUAL.json')['passed']
        if i<2:assert read(root/f'V910/COMMON_SUPPORT_0{i+1}_ACTUAL.json')['passed']
        assert all(read(q)['status']=='CLOSED'for q in p.rglob('LEASE.json'))
        totals['starts']+=len(v['started_cards']);totals['ticks']+=v['known_native_ticks']
        totals['combos']+=sum(x['model_requests']for x in v['results']);totals['components']+=v['component_counts']['START']
        totals['GPU_seconds']+=v['model_process_seconds']+v['noise_GPU_seconds']
    assert totals['starts']+1<=3 and totals['ticks']+35703<=107109
    assert totals['combos']+40<=120 and totals['components']+120<=360
    return totals


def prepare(root):
    prior=history(root);grant=root/f'V910/USER_TASK_ALLOCATION_0{INDEX+1}_ACTUAL.json';g=read(grant)
    assert g['actual_grant']and g['V910_actual_task_grant']and g['engineering_aggregate_caps_unbounded']
    assert g['approved_proposal_SHA']=='c74b489d9057ae519a71d0b4231a2fd3b0894cbc'
    assert sha(Path(g['approved_proposal']['path']))==g['approved_proposal']['sha256']
    previous=read(root/'V97/D9_ROSTER.json');bindings=read(Path(previous['source_bindings']['path']))
    assert sha(Path(previous['source_bindings']['path']))==previous['source_bindings']['sha256']
    first=dict(previous['cards'][0],id='V99_D9_F1_COLLECT_ONLY_QUAL_01',policy_seed=531987000,
        source_unused_V96_slot='V910_ADDITIONAL_COLLECTION_QUAL_01',source_slot_scene='NEW_SCIENTIFIC_SLOT_NOT_CRITIC')
    cards=([first]+previous['cards'][1:])[INDEX:INDEX+1]
    target=root/f'V910/SOURCE_BINDINGS_0{INDEX+1}.private.json'
    value=dict(bindings,**{first['id']:bindings['V97_D9_F1_FIT_01']})
    if target.exists():assert read(target)==value
    else:write(target,value)
    roster=dict(previous,cards=cards,actual_grant=ref(grant),approved_proposal=g['approved_proposal'],
        original_roster=ref(root/'V97/D9_ROSTER.json'),v910_collection_only=True,collection_card_index=INDEX,
        engineering_role='V910_ENGINEERING',source_bindings=ref(target),
        caps=dict(requests=40,components=120,GPU_seconds=WINDOW),actual_scientific_role='V910_COLLECTION_ONLY')
    write(root/ROSTER,roster)
    f,digest=original.rebound(prep.prepare,[
        ("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),("rp=root/'V97/D9_ROSTER.json'",f"rp=root/'{ROSTER}'"),
        ("remaining=int(6000-old['model_process_seconds']-old['noise_GPU_seconds'])",f"remaining={WINDOW-5}"),
        ("assert remaining>5400",f"assert remaining+5=={WINDOW}"),
        ("max_gpu_hours=remaining/3600",f"max_gpu_hours={WINDOW}/3600"),
        ("native_request_cap=3,native_tick_cap=107109,generation_cap=120","native_request_cap=1,native_tick_cap=35703,generation_cap=40"),
        ("comparison_model=model,v97_roster=ref(rp),v97_root=str(root)","comparison_model=model,v97_roster=ref(rp),v97_root=str(root),actual_scientific_role='V910_COLLECTION_ONLY',engineering_accounting_role='V910_ENGINEERING'"),
        ("role='V97_D9_ASSISTED',registry_scope='V97_D9_ASSISTED'","role='V910_ENGINEERING',registry_scope='V910_ENGINEERING'"),
        ("unified_requests_budget=120","unified_requests_budget=40"),
        ("new_complete_generations_budget=120,comparison_noise_cardinality=360","new_complete_generations_budget=40,comparison_noise_cardinality=120"),
        ("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'"),
        ("new_physical_requests_budget=3,new_native_tick_budget=107109,new_model_generations_budget=120","new_physical_requests_budget=1,new_native_tick_budget=35703,new_model_generations_budget=40"),
        ("terminal_fence_path='/dev/shm/V97-PREFLIGHT-NOT-ACTIVE/terminal'","terminal_fence_path='/dev/shm/V910-PREFLIGHT-NOT-ACTIVE/terminal',new_model_generations_budget=40")])
    f(root)
    write(root/STAGE/'TASK_BINDING_ACTUAL.json',dict(source=ref(Path(__file__)),actual_grant=ref(grant),rebound_SHA256=digest,
        prior_first_batch_usage=prior,old_engineering_usage_not_reset=True,
        aggregate_engineering_cap=None,finite_job_GPU_window_s=WINDOW,new_physics=0,new_model_calls=0))


def proof_native(root):
    original.STAGE=STAGE;original.CARD=CARD;original.proof_native(root)
    import v97_d9_episode as ep
    import v910_collection_terminal as terminal
    assert 'collection'in ep.episode.__code__.co_varnames
    g=read(root/f'V910/USER_TASK_ALLOCATION_0{INDEX+1}_ACTUAL.json')
    assert sha(Path(terminal.__file__))==g['terminal_helper_SHA256']
    v=read(root/'V910/TERMINAL_CPU_01/RESULT.private.json')
    assert v['real_phase_replay_queries']==66 and v['fixtures']['genuine_count_fixtures']==[
        dict(fixture_count=8,selection_pass=False),dict(fixture_count=9,selection_pass=False),dict(fixture_count=10,selection_pass=True)]
    write(root/STAGE/'COLLECTION_COLD_ENTRY_CPU_ACTUAL.json',dict(source=ref(Path(ep.__file__)),helper=ref(Path(terminal.__file__)),
        affected_terminal_checks=ref(root/'V910/TERMINAL_CPU_01/RESULT.private.json'),
        collection_branch_bound=True,no_aggregate_engineering_cap=True,finite_window_s=WINDOW,
        task_and_collection_success_separate=True,model_calls=0,physics_ticks=0,optimizer_updates=0))


def proof(root):
    original.STAGE=STAGE;original.CARD=CARD
    f,_=original.rebound(original.proof,[("str(Path(__file__))","str(Path(__file__).parent/'v910_native_execute.py')")])
    f(root)


def noise(root):
    import jax,numpy as np,hashlib
    from contextlib import closing
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    w=read(root/STAGE/'WORKER_CANDIDATE.json');r=read(root/ROSTER)
    prior_task_noise=root/f'V910/COLLECTION_NOISE_0{INDEX+1}.json'
    if prior_task_noise.exists():
        value=read(prior_task_noise)
        assert len(value['tensors'])==120 and all(x['case']==CARD and x['noise_id']==r['cards'][0]['policy_seed']+x['query']for x in value['tensors'])
        value=dict(value,roster=ref(root/ROSTER),reused_from=ref(prior_task_noise),new_GPU_seconds=0,
            original_charge_once=True,prelaunch_scope_metadata_repair=True)
        write(root/NOISE,value);return
    assert jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
    previous=read(root/'V99/A2_CUDA_NOISE_01.json')['tensors']
    other=read(root/'V96/CUDA_NOISE.json')['tensors']+previous
    with closing(OwnerLock(Path(w['neural_owner_lock']))):
        site=read(Path(w['site_binding']['path']));resource=check_gpu(w['GPU_uuid'],w['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        start=time.monotonic();rows=[]
        for q in range(120):
            key=r['cards'][0]['policy_seed']+q
            digest=hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(key),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
            if INDEX==0:assert all(v['noise_id']!=key and v['gpu_sha256']!=digest for v in other)
            else:assert any(v['case']==CARD and v['query']==q and v['noise_id']==key and v['gpu_sha256']==digest for v in previous)
            rows.append(dict(case=CARD,query=q,noise_id=key,gpu_sha256=digest))
        elapsed=time.monotonic()-start;assert elapsed<5
        write(root/NOISE,dict(plan=prep.PLAN,roster=ref(root/ROSTER),tensors=rows,measured_GPU_seconds=elapsed,
            old_F2_noise_reused=INDEX>0,old_generation_not_recharged=True,verification_time_charged=True,
            resource_actual=resource,model_calls=0,physics_ticks=0,optimizer_updates=0))


def seal(root):
    f,_=original.rebound(prep.seal,[("o=root/'V97/D9_ENTRY_02'",f"o=root/'{STAGE}'"),("root/'V97/D9_CUDA_NOISE.json'",f"root/'{NOISE}'",2)])
    f(root)


def run(root):
    totals=history(root)
    changes=[("out=root/'V97/D9_ENTRY_02'",f"out=root/'{STAGE}'"),
        ("assert time.time()+2500<parent['deadline_epoch']<=1796445712","assert time.time()+300<parent['deadline_epoch']<=1796445712"),
        ("assert conservative_global+16000+3600<=320*3600","assert roster['engineering_role']=='V910_ENGINEERING' # Historical estimate retained, not an engineering cap."),
        ("assert 8+7+6+3==24 and 190265+249921<=856872 and 580+600<=2880 and 1350+1800<=8700","assert len(roster['cards'])==1 and roster['caps']['requests']==40 and roster['caps']['components']==120"),
        ("assert 1332.7027830155566+16000<=18000 and 3374.1227971492335+16000<=43200","assert roster['engineering_role']=='V910_ENGINEERING' # Do not reset or cap historical engineering costs."),
        ("cap_GPU_seconds=6000,cap_starts=3,cap_ticks=107109,cap_requests=120,cap_components=360",f"cap_GPU_seconds={WINDOW},cap_starts=1,cap_ticks=35703,cap_requests=40,cap_components=120,engineering_role='V910_ENGINEERING',engineering_aggregate_cap=None"),
        ("noise=read(root/'V97/D9_CUDA_NOISE.json')",f"noise=read(root/'{NOISE}')"),
        ("prior_model_seconds=old_entry['model_process_seconds']","prior_model_seconds=0. # Previous jobs retained in original Journals, not reset."),
        ("gpu_clock+6000-noise['measured_GPU_seconds']-prior_model_seconds",f"gpu_clock+{WINDOW}-noise['measured_GPU_seconds']"),
        ("assert record['native_ticks']<=35703 and record['model_requests']<=40",
         "from v97_f9_dataset_contract import audit_native\n                    per_card=audit_native([folder])['episodes'][0]\n                    durable_write(out/'NATIVE_DATA_ADMISSION_ACTUAL.json',per_card)\n                    record['data_gate']=bool(record['data_gate']and per_card['passed'])\n                    record['original_native_data_admission']=per_card\n                    assert record['native_ticks']<=35703 and record['model_requests']<=40"),
        ("else:reason='D9_THREE_TERMINAL_REQUIRES_DATA_ADMISSION_BEFORE_F9'","else:reason='V910_ONE_COLLECTION_NATIVE_TERMINAL_CACHE_SUPPORT_PENDING'"),
        ("status='V97_D9_FINITE_STAGE_TERMINAL'","status='V910_COLLECTION_STAGE_TERMINAL'"),
        ("reason.startswith('D9_THREE')","reason.startswith('V910_ONE')")]
    f,digest=original.rebound(dispatch.run,changes)
    write(root/STAGE/'DISPATCH_BINDING_ACTUAL.json',dict(source=ref(Path(__file__)),rebound_SHA256=digest,
        engineering_role='V910_ENGINEERING',aggregate_cap=None,finite_GPU_seconds=WINDOW,
        same_existing_dispatcher_and_Journal=True,prior_first_batch_usage=totals,
        F2_requires_independent_common_support_cache=True,no_automatic_F9=True))
    f(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','proof','proof_native','noise','seal','run']);p.add_argument('root',type=Path);a=p.parse_args();globals()[a.mode](a.root)
