"""Actual V97 allocation -> cold finite D9 entries; no activation in prepare/CPU."""
import argparse
import hashlib
from pathlib import Path
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_native import ORIGINAL
from v94_r4_experience_entry_repair import historical_ref
from v97_d9_native_entry import PLAN,entry,role,case_fields,validate_case,component_manifest


def roster(root):
    o=root/'V97';g=read(o/'USER_ALLOCATION_ACTUAL.json');p=read(o/'PLAN/REGISTRY.json')
    assert g['actual_grant']and g['approved_plan_SHA']==PLAN and len(p['all_new_native_ids'])==7
    assert not p['actual_V97_scientific_grant'] # Immutable proposal, grant is separate.
    prior=read(root/'V96/ROSTER.json');closed=read(root/'V96/ENTRY_02/STAGE_CLOSE_ACTUAL.json')
    assert closed['known_native_ticks']==79665 and closed['unknown_native_results']==0
    cards=[dict(c,execution_authorized=True)for c in p['all_new_native_ids'][:3]]
    assert all(c['source_unused_V96_slot']not in closed['started_cards']for c in cards)
    binding=root/'V97/SCOPE_PREP_01/PRIVATE_SOURCE_BINDINGS.json';assert binding.exists()
    value=dict(schema='V97_ACTUALLY_GRANTED_D9_ROSTER',actual_grant=ref(o/'USER_ALLOCATION_ACTUAL.json'),
        approved_proposal=ref(o/'PLAN/REGISTRY.json'),source_bindings=ref(binding),
        behavior=prior['behavior'],caps=dict(requests=120,components=360,GPU_seconds=6000),cards=cards,
        assisted_not_natural=True,all_STOP_or_unknown_pauses_remainder=True,original_heldout6_unstarted=True,
        all_lower_control_frozen=True,source=ref(Path(__file__)))
    write(o/'D9_ROSTER.json',value);print('V97_ACTUAL_GRANT_THREE_D9_MEMBERS_ZERO_EFFECTS')


def prepare(root):
    o=root/'V97/D9_ENTRY_02';assert not o.exists()
    rp=root/'V97/D9_ROSTER.json';r=read(rp)
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(o);dirs(o/'worker');(o/'worker/ipc').mkdir()
    old=read(ORIGINAL/'COMPARISON.json');b=r['behavior']
    model=dict(path=str(Path(b['Control_inference']['path']).parent),sha256=b['Control_inference']['sha256'])
    reg=dict(plan=PLAN,v97_role='D9_ASSISTED_NOT_NATURAL',v97_roster=ref(rp),
        v4_block='LONG_HOLD',v4_model_role='V97_D9_F7B_FROZEN',comparison_model=model,zero_training=True,
        qualified_transport_spec=old['qualified_transport_spec'],qualification_sha256=old['qualification_sha256'],
        case_router_sha256=old['case_router_sha256'],episode_sha256=old['episode_sha256'],hold_request_sha256=old['hold_request_sha256'],
        place_scope_sha256=hashlib.sha256(m.place_scope_source((Path(template['source_root'])/m.MULTITASK_SCOPE).read_bytes()).encode()).hexdigest(),
        schedule=[dict(id=c['id'],task='HOLD_BLUE',link='L1',policy_seed=c['policy_seed'],max_ticks=35703,
            policy_queries=120,wall_limit_s=1800)for c in r['cards']])
    identity=component_manifest(reg)['checkpoint_sha256']
    for row in reg['schedule']:row['checkpoint']=identity
    write(o/'COMPARISON.json',reg)
    old=read(root/'V97/D9_ENTRY_01/STAGE_CLOSE_ACTUAL.json')
    assert old['started_cards']==[] and old['known_native_ticks']==0 and old['component_counts']==dict(START=0,COMPLETE=0)
    assert old['unknown_native_results']==0
    assert all(read(p)['status']=='CLOSED' for p in (root/'V97/D9_ENTRY_01').rglob('LEASE.json'))
    remaining=int(6000-old['model_process_seconds']-old['noise_GPU_seconds'])
    assert remaining>5400
    deadline=min(time.time()+remaining,1796445712)
    authority=dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'),deadline_epoch=deadline,
        actual_V97_user_allocation=r['actual_grant'],V97_roster=ref(rp),
        new_scientific_role='V97_D9_ASSISTED_CORRECTION_NOT_NATURAL',compatibility_only_original_native_ABI=True,
        native_request_cap=3,native_tick_cap=107109,generation_cap=120,
        case_ids=[c['id']for c in r['cards']],split='V97_AUXILIARY_CORRECTION',all_physical_STOP_pauses_remainder=True)
    write(o/'AUTHORITY_ABI_COMPAT.json',authority)
    changes=dict(campaign_root=str(o),mobile_group=str(o),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(o/'COMPARISON.json'),sim_only_project_authorization=ref(o/'AUTHORITY_ABI_COMPAT.json'),
        comparison_model=model,v97_roster=ref(rp),v97_root=str(root))
    worker=dict(read(ORIGINAL/'worker/EXECUTION_SPEC.json'),**changes,registered_root=str(o/'worker'),live_root=str(o/'worker'),
        ipc_root=str(o/'worker/ipc'),max_walltime_s=remaining,max_gpu_hours=remaining/3600,unified_requests_budget=120,
        new_complete_generations_budget=120,comparison_noise_cardinality=360,compilation_cache_dir=str(o/'worker/cache'))
    site=read(ORIGINAL/'worker/SITE.json');site.update(allocation=dict(site['allocation'],campaign_root=str(o)),
        allocation_deadline_epoch=deadline+120,paths=dict(site['paths'],compilation_cache_dir=str(o/'worker/cache')))
    write(o/'worker/SITE.json',site);worker['site_binding']=ref(o/'worker/SITE.json')
    worker['sample_noise']=dict(path=str(root/'V97/D9_CUDA_NOISE.json'),sha256='PENDING_REAL_CUDA_NO_NETWORK')
    for k in ['tmp','logs','cache','data']:worker[k]=str(o/'worker'/k)
    worker['gpu_environment']=dict(worker['gpu_environment'],TMPDIR=str(o/'worker/tmp'),XDG_CACHE_HOME=str(o/'worker/cache'))
    worker['native_environment']=worker['gpu_environment'];write(o/'WORKER_CANDIDATE.json',worker)
    parent=dict(read(ORIGINAL/'EXECUTION_SPEC.json'),**changes,registered_root=str(o),role='V97_D9_ASSISTED',registry_scope='V97_D9_ASSISTED',
        resident_server_spec=ref(o/'WORKER_CANDIDATE.json'),cases=[str(o/c['id']/'PREPARED_SPEC.json')for c in r['cards']],
        new_physical_requests_budget=3,new_native_tick_budget=107109,new_model_generations_budget=120)
    for k in ['tmp','logs','cache','data']:parent[k]=str(o/k)
    write(o/'PARENT_CANDIDATE.json',parent)
    cases=[]
    for row in reg['schedule']:
        folder=o/row['id'];dirs(folder);fields,item=case_fields(template,reg,row);write(folder/'PANEL.json',[item])
        native=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        case=dict(template,**changes,**fields,registered_root=str(folder),interface_comparison_link='L1',
            comparison_original_case=historical_ref()[0],registered_panel=ref(folder/'PANEL.json'),
            resident_server_spec=ref(o/'WORKER_CANDIDATE.json'),native_environment=native,
            terminal_fence_path='/dev/shm/V97-PREFLIGHT-NOT-ACTIVE/terminal')
        for k in ['tmp','logs','cache','data']:case[k]=str(folder/k)
        validate_case(case,reg,row,base);f=folder/'PREPARED_SPEC.json';write(f,case);cases.append(dict(id=row['id'],spec=ref(f)))
    write(o/'STATIC_PREPARED.json',dict(cases=cases,worker=ref(o/'WORKER_CANDIDATE.json'),parent=ref(o/'PARENT_CANDIDATE.json'),
        no_ACTIVE_leases=True,new_physics=0,new_model=0,new_optimizer=0,source=ref(Path(__file__))))
    print('V97_D9_THREE_COLD_ENTRIES_PREPARED_ZERO_EFFECTS')


def native_preflight(root):
    o=root/'V97/D9_ENTRY_02';m=entry();p=read(o/'STATIC_PREPARED.json')
    for row in p['cases']:
        f=Path(row['spec']['path']);assert sha(f)==row['spec']['sha256'];assert m.case_main(f,None,preflight=True)==0
    write(o/'NATIVE_INTERPRETER_CPU_ACTUAL.json',dict(status='V97_D9_THREE_ORIGINAL_ENTRY_CPU_PASS_NOT_PHYSICS',
        cases=p['cases'],model_calls=0,physics_ticks=0,optimizer_updates=0,no_ACTIVE_leases=True,
        actual_bidirectional_native_handoff_qualification='NOT_RUN',source=ref(Path(__file__))))
    print('V97_D9_THREE_NATIVE_INTERPRETER_CPU_PASS_ZERO_EFFECTS')


def noise(root):
    import jax
    import numpy as np
    from contextlib import closing
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    o=root/'V97';r=read(o/'D9_ROSTER.json');w=read(o/'D9_ENTRY_01/WORKER_CANDIDATE.json')
    assert not(o/'D9_CUDA_NOISE.json').exists()and jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
    with closing(OwnerLock(Path(w['neural_owner_lock']))):
        site=read(Path(w['site_binding']['path']));resources=check_gpu(w['GPU_uuid'],w['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        start=time.monotonic()
        old=read(root/'V96/CUDA_NOISE.json')['tensors']
        old_keys={x['noise_id']for x in old};old_hashes={x['gpu_sha256']for x in old}
        original=read(Path(read(ORIGINAL/'worker/EXECUTION_SPEC.json')['sample_noise']['path']))['tensors']
        draw=lambda seed:hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(seed),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
        assert all(draw(x['noise_id'])==x['gpu_sha256']for x in [original[0],original[len(original)//2],original[-1]])
        used=set();rows=[]
        for card in r['cards']:
            for q in range(120):
                seed=card['policy_seed']+q;digest=draw(seed)
                assert seed not in old_keys and digest not in old_hashes and digest not in used
                used.add(digest);rows.append(dict(case=card['id'],query=q,noise_id=seed,gpu_sha256=digest))
        write(o/'D9_CUDA_NOISE.json',dict(plan=PLAN,roster=ref(o/'D9_ROSTER.json'),tensors=rows,
            measured_GPU_seconds=time.monotonic()-start,resource_actual=resources,model_calls=0,physics_ticks=0,optimizer_updates=0,
            old_V96_1920_keys_and_hashes_disjoint=True,source=ref(Path(__file__))))
    print('V97_D9_360_CUDA_NOISE_KEYS_NO_NEURAL_OR_PHYSICS')


def seal(root):
    o=root/'V97/D9_ENTRY_02';w=read(o/'WORKER_CANDIDATE.json');w['sample_noise']=ref(root/'V97/D9_CUDA_NOISE.json')
    write(o/'WORKER_PREPARED.json',w);p=read(o/'PARENT_CANDIDATE.json');p['resident_server_spec']=ref(o/'WORKER_PREPARED.json')
    write(o/'PARENT_PREPARED.json',p);rows=[]
    for c in read(o/'STATIC_PREPARED.json')['cases']:
        f=Path(c['spec']['path']);s=read(f);s['resident_server_spec']=ref(o/'WORKER_PREPARED.json');target=f.parent/'SEALED_SPEC.json'
        write(target,s);rows.append(dict(id=c['id'],spec=ref(target)))
    write(o/'PREPARED_ENTRY.json',dict(parent=ref(o/'PARENT_PREPARED.json'),worker=ref(o/'WORKER_PREPARED.json'),cases=rows,
        true_noise=ref(root/'V97/D9_CUDA_NOISE.json'),no_ACTIVE_leases=True,model_calls=0,physics_ticks=0))
    print('V97_D9_FINITE_ENTRY_SEALED_NO_ACTIVE_LEASE')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['roster','prepare','native_preflight','noise','seal']);p.add_argument('root',type=Path)
    a=p.parse_args();globals()[a.mode](a.root)
