"""Cold D0 Teacher/B0 complete-task registration; no World in prepare/proof."""
import argparse
from contextlib import closing
import hashlib
import inspect
import os
from pathlib import Path
import time
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_native import ORIGINAL
from v94_r4_experience_entry_repair import historical_ref
from v914_native_entry import PLAN,entry,role,case_fields,validate_case,component_manifest


def prepare(root):
    target=root/'V914';target.mkdir(mode=0o700,exist_ok=True)
    binding=target/'TASK_FIRST_BINDING_ACTUAL.json'
    assert not binding.exists()
    write(binding,dict(actual_grant=True,plan_SHA=PLAN,actual_user_attachment='bbd6f672-bab9-47ea-8099-27888c1dd9d5/Pasted text.txt',
        original_V913_plan='b4a4e515f5ec1c3333bd1808a47836c5afd5f5da',same_owner='EXISTING_LOCAL_PC',
        V913_prior_native_starts=0,new_native_max_all_roles=60,new_native_pool_not_added=True,
        D0_caps=dict(starts=8,ticks=285624,requests=480,components=1440),
        remaining_discovery_caps=dict(D1=4,D2=8,D3=4),FAST=12,GATE=24,
        prior_real_PBS='744326.hopper-m-02',prior_job_terminal='F_Exit0',prior_first4_formal=400,
        formal_actual_before=3100,formal_actual_after_first4=3500,formal_total_cap=9250,
        retain_M5_original_100_gate_then_conditional250=True,unstarted_M4_M6_heads_deprioritized=True,
        old_R1_conditional150_closed=True,original_deadline_epoch=1796445712,
        no_controller_or_physical_safety_change=True,scope='COMPLETE_TASK_DIAGNOSTIC_NOT_NEW_TRAINING_DATA',epoch=time.time()))
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model import multitask_teacher_episode_v6 as te,multitask_teacher_v6 as tm
    Teacher_sources=dict(episode=ref(Path(te.__file__)),planner=ref(Path(tm.__file__)))
    source=read(root/'V97/D9_ROSTER.json');bindings=read(Path(source['source_bindings']['path']))
    oldcards=read(root/'V96/ROSTER.json')['cards'];desired=['CHV1-TRAIN-F1-G03','CHV1-TRAIN-F2-G01','CHV1-TRAIN-F1-G02','CHV1-TRAIN-F2-G02']
    specs={}
    for b in bindings.values():
        p=Path(b['Teacher_spec']['path']);s=read(p);assert sha(p)==b['Teacher_spec']['sha256'];specs[s['mobile_condition']['layout']]=ref(p)
    for c in oldcards:
        p=Path(c['source_teacher_spec']['path']);s=read(p)
        if s['mobile_condition']['layout']in desired:specs[s['mobile_condition']['layout']]=ref(p)
    cards=[];history=[]
    for i,scene in enumerate(desired):
        sr=specs[scene];teacher=read(Path(sr['path']));case=Path(sr['path']).parent;result=read(case/'RESULT.private.json')
        # Old full Teacher records lack current whole-step terminal STOP. They
        # are context only, not silently reused as exactly matched fresh arms.
        missing=[k for k in ['terminal_step_library','terminal_step_sha256','terminal_planner_path','terminal_planner_sha256']if teacher.get(k)!=template.get(k)]
        history.append(dict(scene=scene,Teacher_spec=sr,Teacher_result=ref(case/'RESULT.private.json'),
            prior_success=result['detail']['score']['task_success'],reused_as_D0_arm=False,
            reuse_refusal='CURRENT_WHOLE_STEP_STOP_IDENTITY_DIFFERS'if missing else'FRESH_TASK_MATCH',differences=missing))
        assert missing and not result['unsafe']and not result['technical_failure']and result['shutdown_clean']
        for condition in ['TEACHER','B0']:
            cards.append(dict(id=f'V914_D0_{i:02d}_{condition}',scene_index=i,scene_name=scene,condition_role=condition,
                source_teacher_spec=sr,source_scene=ref(Path(teacher['model_path'])),family=teacher['mobile_condition']['family'],
                reset=teacher['mobile_condition']['reset'],policy_seed=531914000+1000*i if condition=='B0'else None,
                max_ticks=35703,maximum_queries=120,natural=True,Teacher_takeover=False,critic_role='DIAGNOSTIC_NO_FIT',phase='D0_COMPLETE_TASK'))
    roster=target/'D0_ROSTER.json'
    write(roster,dict(plan_SHA=PLAN,actual_grant=ref(binding),behavior=source['behavior'],Teacher_sources=Teacher_sources,
        cards=cards,caps=dict(starts=8,ticks=285624,requests=480,components=1440),history=history,
        task_limits=dict(base_m=.080,lift_m=.020,hold_s=1.),
        seed_mapping='531914000+1000*scene_index: original adjacent roots overlap query0..119; fixed before new outputs',
        all_lower_control_frozen=True,no_future_training_admission=True))
    out=target/'D0_01';assert not out.exists()
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(out);dirs(out/'worker');(out/'worker/ipc').mkdir()
    previous=read(ORIGINAL/'COMPARISON.json');behavior=source['behavior']
    model=dict(path=str(Path(behavior['Control_inference']['path']).parent),sha256=behavior['Control_inference']['sha256'])
    reg=dict(plan=PLAN,v914_role='D0_TEACHER_B0_COMPLETE_TASK',v914_roster=ref(roster),v4_block='LONG_HOLD',v4_model_role='V914_D0_TASK',
        comparison_model=model,zero_training=True,**{k:previous[k]for k in ['qualified_transport_spec','qualification_sha256','case_router_sha256','episode_sha256','hold_request_sha256']},
        place_scope_sha256=hashlib.sha256(m.place_scope_source((Path(template['source_root'])/m.MULTITASK_SCOPE).read_bytes()).encode()).hexdigest(),
        schedule=[dict(id=c['id'],task='HOLD_BLUE',link='L1',policy_seed=c['policy_seed'],max_ticks=35703,policy_queries=120,wall_limit_s=1800)for c in cards])
    ident=component_manifest(reg)['checkpoint_sha256']
    for row in reg['schedule']:row['checkpoint']=ident
    write(out/'COMPARISON.json',reg)
    deadline=min(time.time()+15840,1796445712-300)
    authority=dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'),deadline_epoch=deadline,actual_V914_user_allocation=ref(binding),V914_roster=ref(roster),
        new_scientific_role='V914_COMPLETE_TASK_TEACHER_OR_B0_NO_TAKEOVER',compatibility_only_original_native_ABI=True,
        native_request_cap=8,native_tick_cap=285624,generation_cap=480,case_ids=[c['id']for c in cards],split='TASK_DIAGNOSTIC_NO_FIT')
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    changes=dict(campaign_root=str(out),mobile_group=str(out),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'),
        comparison_model=model,v914_roster=ref(roster),v914_root=str(root))
    worker=dict(read(ORIGINAL/'worker/EXECUTION_SPEC.json'),**changes,registered_root=str(out/'worker'),live_root=str(out/'worker'),ipc_root=str(out/'worker/ipc'),
        max_walltime_s=15600,max_gpu_hours=15600/3600,unified_requests_budget=480,new_complete_generations_budget=480,comparison_noise_cardinality=480,
        compilation_cache_dir=str(out/'worker/cache'))
    site=read(ORIGINAL/'worker/SITE.json');site.update(allocation=dict(site['allocation'],campaign_root=str(out)),allocation_deadline_epoch=deadline+120,
        paths=dict(site['paths'],compilation_cache_dir=str(out/'worker/cache')))
    write(out/'worker/SITE.json',site);worker['site_binding']=ref(out/'worker/SITE.json')
    worker['sample_noise']=dict(path=str(target/'D0_CUDA_NOISE.json'),sha256='PENDING_REAL_CUDA_NO_NEURAL')
    for k in ['tmp','logs','cache','data']:worker[k]=str(out/'worker'/k)
    worker['gpu_environment']=dict(worker['gpu_environment'],TMPDIR=str(out/'worker/tmp'),XDG_CACHE_HOME=str(out/'worker/cache'))
    worker['native_environment']=worker['gpu_environment'];write(out/'WORKER_CANDIDATE.json',worker)
    parent=dict(read(ORIGINAL/'EXECUTION_SPEC.json'),**changes,registered_root=str(out),role='V914_D0_TASK',registry_scope='V914_D0_TASK',
        resident_server_spec=ref(out/'WORKER_CANDIDATE.json'),cases=[str(out/c['id']/'PREPARED_SPEC.json')for c in cards],
        new_physical_requests_budget=8,new_native_tick_budget=285624,new_model_generations_budget=480)
    for k in ['tmp','logs','cache','data']:parent[k]=str(out/k)
    write(out/'PARENT_CANDIDATE.json',parent);cases=[]
    for row in reg['schedule']:
        folder=out/row['id'];dirs(folder);fields,item=case_fields(template,reg,row);write(folder/'PANEL.json',[item])
        env=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        case=dict(template,**changes,**fields,registered_root=str(folder),interface_comparison_link='L1',comparison_original_case=historical_ref()[0],
            registered_panel=ref(folder/'PANEL.json'),resident_server_spec=ref(out/'WORKER_CANDIDATE.json'),native_environment=env,
            terminal_fence_path='/dev/shm/V914-D0-PREFLIGHT-NOT-ACTIVE/terminal')
        if fields['v914_condition_role']=='TEACHER':case.pop('comparison_policy_seed',None)
        for k in ['tmp','logs','cache','data']:case[k]=str(folder/k)
        validate_case(case,reg,row,base);p=folder/'PREPARED_SPEC.json';write(p,case);cases.append(dict(id=row['id'],spec=ref(p)))
    write(out/'STATIC_PREPARED.json',dict(parent=ref(out/'PARENT_CANDIDATE.json'),worker=ref(out/'WORKER_CANDIDATE.json'),cases=cases,
        Teacher_sources=Teacher_sources,physical_fields_identical_to_qualified_template=True,new_physics=0,new_model_calls=0,source=ref(Path(__file__))))
    print('V914_D0_EIGHT_TASK_ARMS_COLD_PREPARED_NO_ACTIVE_LEASE',flush=True)


def proof(root):
    import ast
    from v96_f7b_provider import Provider as OriginalProvider
    from v914_provider import Provider
    a=ast.dump(ast.parse(inspect.getsource(OriginalProvider.predict).lstrip()),include_attributes=False)
    b=ast.dump(ast.parse(inspect.getsource(Provider.predict).lstrip()),include_attributes=False)
    assert a==b
    out=root/'V914/D0_01';m=entry();p=read(out/'STATIC_PREPARED.json')
    for row in p['cases']:
        sp=Path(row['spec']['path']);assert sha(sp)==row['spec']['sha256'];assert m.case_main(sp,None,preflight=True)==0
    write(out/'NATIVE_CPU_QUALIFICATION_ACTUAL.json',dict(passed=True,actual_full_native_entry_cases=8,
        original_B0_predict_AST_identical=True,original_full_Teacher_episode_source=p['Teacher_sources'],
        original_STOP_and_physical_sources_preserved=True,model_calls=0,optimizer_updates=0,physics_ticks=0,
        not_live_task_success_or_native_qualification_replacement=True,source=ref(Path(__file__))))
    print('V914_D0_ACTUAL_NATIVE_INTERPRETER_SCOPE_AND_PREDICT_PASS',flush=True)


def noise(root):
    import jax
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    assert jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
    out=root/'V914';worker=read(out/'D0_01/WORKER_CANDIDATE.json');r=read(out/'D0_ROSTER.json');used=set()
    for sub in ['V95','V96','V97','V98','V99','V910']:
        for p in (root/sub).glob('*NOISE*.json'):
            v=read(p)
            for x in v.get('tensors',[]):used.add(x['noise_id'])
    rows=[];keys=set();t=time.monotonic()
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):
        site=read(Path(worker['site_binding']['path']));resources=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        for c in r['cards']:
            if c['condition_role']!='B0':continue
            for query in range(120):
                seed=c['policy_seed']+query;assert seed not in used and seed not in keys;keys.add(seed)
                noise=np.asarray(jax.random.normal(jax.random.PRNGKey(seed),(1,40,32),dtype=np.float32))
                rows.append(dict(case=c['id'],query=query,noise_id=seed,gpu_sha256=hashlib.sha256(noise.tobytes()).hexdigest()))
        write(out/'D0_CUDA_NOISE.json',dict(plan=PLAN,roster=ref(out/'D0_ROSTER.json'),tensors=rows,actual_GPU_seconds=time.monotonic()-t,
            original_consumed_noise_overlap=0,model_calls=0,optimizer_updates=0,physics_ticks=0,resources=resources))
    w=read(out/'D0_01/WORKER_CANDIDATE.json');w['sample_noise']=ref(out/'D0_CUDA_NOISE.json');write(out/'D0_01/WORKER_PREPARED.json',w)
    p=read(out/'D0_01/PARENT_CANDIDATE.json');p['resident_server_spec']=ref(out/'D0_01/WORKER_PREPARED.json');write(out/'D0_01/PARENT_PREPARED.json',p)
    cases=[]
    for row in read(out/'D0_01/STATIC_PREPARED.json')['cases']:
        sp=Path(row['spec']['path']);s=read(sp);s['resident_server_spec']=ref(out/'D0_01/WORKER_PREPARED.json')
        dest=sp.parent/'SEALED_SPEC.json';write(dest,s);cases.append(dict(id=row['id'],spec=ref(dest)))
    write(out/'D0_01/PREPARED_ENTRY.json',dict(parent=ref(out/'D0_01/PARENT_PREPARED.json'),worker=ref(out/'D0_01/WORKER_PREPARED.json'),cases=cases))
    print('V914_D0_480_REAL_NOISE_KEYS_AND_COLD_CAPSULES_SEALED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['prepare','proof','noise']);a=p.parse_args();globals()[a.mode](a.root)
