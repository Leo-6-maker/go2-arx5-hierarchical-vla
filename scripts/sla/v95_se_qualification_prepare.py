"""Seal real CUDA draws and first-two-only qualification stage; no model or physics."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_native import ORIGINAL
from v95_se_native_entry import entry,role,validate_case
from v94_r4_experience_entry_repair import historical_ref


def noise(root):
    import jax
    import numpy as np
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    s=root/'V95/SE_NATIVE_01';w=read(s/'WORKER_CANDIDATE.json');reg=read(s/'COMPARISON.json')
    r=role(reg);assert not(s/'CUDA_NOISE.json').exists()and not(s/'control/LEASE.json').exists()
    assert jax.default_backend()=='gpu'and len(jax.local_devices())==1 and not jax.config.jax_enable_x64
    assert os.environ['CUDA_VISIBLE_DEVICES']==w['GPU_uuid']and os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']=='0.75'
    with closing(OwnerLock(Path(w['neural_owner_lock']))):
        site=read(Path(w['site_binding']['path']));resource=check_gpu(w['GPU_uuid'],w['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        before=time.monotonic();oldspec=read(ORIGINAL/'worker/EXECUTION_SPEC.json');bank=read(Path(oldspec['sample_noise']['path']))
        def fingerprint(seed):
            import hashlib
            return hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(seed),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
        sentinel=[bank['tensors'][i]for i in [0,len(bank['tensors'])//2,-1]]
        assert all(fingerprint(x['noise_id'])==x['gpu_sha256']for x in sentinel)
        prior=root/'V93/REC_R4_ROUND01_TECH02/COMPONENT_CALLS.jsonl'
        used={x['noise_id']for x in map(json.loads,prior.read_text().splitlines())if x['kind']=='START'}
        rows=[];ids=set();digests=set()
        for card in r['cards']:
            for q in range(120):
                seed=(card['policy_seed']+q)%2**31;digest=fingerprint(seed)
                assert seed not in used and seed not in ids and digest not in digests
                ids.add(seed);digests.add(digest);rows.append(dict(case=card['id'],query=q,noise_id=seed,gpu_sha256=digest))
        assert len(rows)==1440
        write(s/'CUDA_NOISE.json',dict(plan=reg['plan'],role='F7_B_TRAIN_ONLY_SAFE_EXPLORATION',roster=reg['v95_roster'],
            tensors=rows,actual_R4_used_keys_overlap=0,unused_historical_planned_keys_may_overlap=True,
            no_R1_unused_card_authority_added=True,old_three_sampler_sentinels_match=True,
            measured_GPU_seconds=time.monotonic()-before,resource_actual=resource,model_calls=0,physics_ticks=0,optimizer_updates=0))
        print('SE1440_REAL_CUDA_DRAWS_NO_USED_R4_KEY_OVERLAP_ZERO_NEURAL')


def prepare(root):
    source=root/'V95/SE_NATIVE_01';reg=read(source/'COMPARISON.json');r=role(reg)
    assert read(source/'CUDA_NOISE.json')['actual_R4_used_keys_overlap']==0
    out=root/'V95/SE_QUALIFICATION_01';assert not out.exists()
    m=entry();historical,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(out);dirs(out/'worker');(out/'worker/ipc').mkdir()
    deadline=min(read(source/'AUTHORITY_ABI_COMPAT.json')['deadline_epoch'],time.time()+4800,1796445712)
    assert deadline-time.time()>3000
    write(out/'COMPARISON.json',reg)
    authority=dict(read(source/'AUTHORITY_ABI_COMPAT.json'),deadline_epoch=deadline,native_request_cap=2,native_tick_cap=71406,
        generation_cap=240,case_ids=[x['id']for x in r['cards'][:2]],stage='FIRST_TWO_INCLUDED_SE_QUALIFICATIONS_ONLY')
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    changes=dict(campaign_root=str(out),mobile_group=str(out),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'))
    worker=dict(read(source/'WORKER_CANDIDATE.json'),**changes,registered_root=str(out/'worker'),live_root=str(out/'worker'),
        ipc_root=str(out/'worker/ipc'),max_walltime_s=4800,max_gpu_hours=4800/3600,
        unified_requests_budget=240,new_complete_generations_budget=240,compilation_cache_dir=str(out/'worker/cache'),
        sample_noise=ref(source/'CUDA_NOISE.json'))
    site=read(source/'worker/SITE.json');site.update(allocation=dict(site['allocation'],campaign_root=str(out)),
        allocation_deadline_epoch=deadline+120,paths=dict(site['paths'],compilation_cache_dir=str(out/'worker/cache')))
    write(out/'worker/SITE.json',site);worker['site_binding']=ref(out/'worker/SITE.json')
    for k in ['tmp','logs','cache','data']:worker[k]=str(out/'worker'/k)
    worker['gpu_environment']=dict(worker['gpu_environment'],TMPDIR=str(out/'worker/tmp'),XDG_CACHE_HOME=str(out/'worker/cache'))
    worker['native_environment']=worker['gpu_environment'];write(out/'WORKER_PREPARED.json',worker)
    parent=dict(read(source/'PARENT_CANDIDATE.json'),**changes,registered_root=str(out),
        cases=[str(out/c['id']/'PREPARED_SPEC.json')for c in r['cards'][:2]],new_physical_requests_budget=2,
        new_native_tick_budget=71406,new_model_generations_budget=240,resident_server_spec=ref(out/'WORKER_PREPARED.json'))
    for k in ['tmp','logs','cache','data']:parent[k]=str(out/k)
    write(out/'PARENT_PREPARED.json',parent)
    cases=[]
    for card,row in zip(r['cards'][:2],reg['schedule'][:2],strict=True):
        folder=out/card['id'];dirs(folder);case=read(source/card['id']/'PREFLIGHT_SPEC.json')
        panel=read(Path(case['registered_panel']['path']));write(folder/'PANEL.json',panel)
        case.update(**changes,registered_root=str(folder),registered_panel=ref(folder/'PANEL.json'),resident_server_spec=ref(out/'WORKER_PREPARED.json'))
        case['native_environment']=dict(case['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        for k in ['tmp','logs','cache','data']:case[k]=str(folder/k)
        validate_case(case,reg,row,base);p=folder/'PREPARED_SPEC.json';write(p,case);cases.append(dict(id=card['id'],spec=ref(p)))
    write(out/'PREPARED_ENTRY.json',dict(parent=ref(out/'PARENT_PREPARED.json'),worker=ref(out/'WORKER_PREPARED.json'),cases=cases,
        role_total=12,current_stage_max_starts=2,current_stage_max_ticks=71406,first_then_second_conditional=True,
        remaining10_not_automatically_dispatched=True,first_two_included_in_role12=True,model_calls=0,physics_ticks=0,
        original_control_physics_and_STOP_unchanged=True,no_ACTIVE_registration=True,source=ref(Path(__file__))))
    print('SE_FIRST_TWO_ONLY_STAGE_PREPARED_WITH_REAL_NOISE_AND_CLEANUP_MARGIN')


def native_preflight(root):
    out=root/'V95/SE_QUALIFICATION_01';prepared=read(out/'PREPARED_ENTRY.json');m=entry()
    for row in prepared['cases']:
        p=Path(row['spec']['path']);assert sha(p)==row['spec']['sha256'];assert m.case_main(p,None,preflight=True)==0
    write(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json',dict(status='SE_FIRST_TWO_REAL_NOISE_ENTRY_CPU_PASS_NOT_PHYSICS',
        cases=prepared['cases'],interpreter=sys.executable,source=ref(Path(__file__)),model_calls=0,physics_ticks=0,
        actual_physical_qualifications_still_due=2,first_two_included=True,unchanged_original_hard_safety=True))
    print('SE_FIRST_TWO_REAL_NATIVE_INTERPRETER_CPU_PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['noise','prepare','native_preflight']);p.add_argument('root',type=Path)
    a=p.parse_args();globals()[a.mode](a.root)
