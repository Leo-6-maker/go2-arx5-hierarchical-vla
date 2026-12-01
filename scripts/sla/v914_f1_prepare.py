"""Cold-bind the explicitly approved two-card F1 pilot; no physics or forwards."""
import argparse
import ast
import hashlib
import inspect
import math
from pathlib import Path
import time
from v94_r4_experience_prepare import read,ref,write
from v94_r4_experience_native import ORIGINAL
from v94_r4_experience_entry_repair import historical_ref
from v914_f1_native import entry,fields,validate,manifest,role,qualified_episode_source


def run(root):
    out=root/'V914/F1_ONLY_TECH02';m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(out);dirs(out/'worker');(out/'worker/ipc').mkdir()
    approval=dict(actual_grant=True,proposal_commit='24c8d290ed4adfd6622324232868374d3ae8169e',
        technical_successor_proposal_commit='8b62bc18b8fa1e69b4763e9c219f7a99f4b107aa',
        user_question_id='call_46dd7ca949ec4f418dfd4d56a6ade252',user_answer='批准技术后继两卡，按登记执行',
        latest_standing_instruction='不用申请，无人值守自主推进',
        native_starts_max=2,native_ticks_total_max=71406,neural_requests_total_max=240,neural_components_total_max=720,
        optimizer_updates=0,original_D2_slots_used=2,original_D2_slot_cap=8,no_additional_sample_pool=True,
        first_card_failure_closes_second=True,original_global_D2_still_failed=True,epoch=time.time())
    write(out/'ACTUAL_F1_SCIENTIFIC_ALLOCATION.json',approval)
    old=read(root/'V914/D0_ROSTER.json');source=next(c for c in old['cards']if c['id']=='V914_D0_00_B0')
    assert read(root/'V914/F1_ONLY_01/STAGE_CLOSE_ACTUAL.json')['known_ticks']==6703
    assert all(read(root/'V914/F1_ONLY_01'/p)['status']=='CLOSED'for p in ['control/LEASE.json','worker/control/LEASE.json'])
    cards=[dict(source,id='V914_F1_TECH02_'+condition,scientific_condition=condition,condition_role='B0')for condition in ['C6','C0']]
    roster=dict(old,cards=cards,caps=dict(starts=2,ticks=71406,requests=240,components=720),
        F1_only_allocation=ref(out/'ACTUAL_F1_SCIENTIFIC_ALLOCATION.json'),
        technical_successor=True,prior_closed_technical_result=ref(root/'V914/F1_TECHNICAL_RESULT_01/F1_TECHNICAL_RESULT_ACTUAL.json'),
        actual_callsite_qualification=ref(root/'V914/F1_REPAIR_CPU_03/ACTUAL.json'),
        original_D2_response_gate=ref(root/'V914/D3_F2_REPLICATION_01/D2_RESPONSE_QUALIFICATION_ACTUAL.json'),
        models=read(root/'V914/RESPONSE_01/RESPONSE_MODEL_ACTUAL.json')['models'],
        selector_source=ref(root/'V914/CODE_LIVE_SELECTOR_02/v914_live_selector.py'),
        ports=[ref(root/'V914/LIVE_SELECTOR_QUAL_02/ACTUAL.json'),ref(root/'V914/LIVE_NATIVE_QUAL_02/ACTUAL.json')],
        no_teacher_takeover=True,not_FAST_or_GATE=True,shared_B0_not_rerun=True)
    write(out/'ROSTER.json',roster);prior=read(root/'V914/D0_03/COMPARISON.json')
    reg=dict(prior,v914_role='F1_ONLY_RESPONSE_TASK',v914_roster=ref(out/'ROSTER.json'),
        episode_sha256=hashlib.sha256(qualified_episode_source((Path(template['source_root'])/m.V6).read_bytes()).encode()).hexdigest(),
        schedule=[dict(id=c['id'],task='HOLD_BLUE',link='L1',policy_seed=c['policy_seed'],max_ticks=35703,policy_queries=120,wall_limit_s=1800)for c in cards])
    identity=manifest(reg)['checkpoint_sha256']
    for row in reg['schedule']:row['checkpoint']=identity
    write(out/'COMPARISON.json',reg);wall=5000;deadline=min(time.time()+wall-120,1796445712-300)
    authority=dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'),deadline_epoch=deadline,actual_V914_user_allocation=old['actual_grant'],
        V914_roster=ref(out/'ROSTER.json'),actual_F1_only_allocation=ref(out/'ACTUAL_F1_SCIENTIFIC_ALLOCATION.json'),
        native_request_cap=2,native_tick_cap=71406,generation_cap=240,case_ids=[c['id']for c in cards],
        split='F1_ONLY_EXPOSED_TASK_DIAGNOSTIC_NO_FIT',compatibility_only_original_native_ABI=True)
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    changes=dict(campaign_root=str(out),mobile_group=str(out),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'),
        comparison_model=reg['comparison_model'],v914_roster=ref(out/'ROSTER.json'),v914_root=str(root))
    worker=dict(read(root/'V914/D0_03/WORKER_PREPARED.json'),**changes,registered_root=str(out/'worker'),live_root=str(out/'worker'),
        ipc_root=str(out/'worker/ipc'),max_walltime_s=wall,max_gpu_hours=math.nextafter(wall/3600,float('inf')),
        unified_requests_budget=240,new_complete_generations_budget=240,comparison_noise_cardinality=480,
        compilation_cache_dir=str(out/'worker/cache'))
    site=read(root/'V914/D0_03/worker/SITE.json');site.update(allocation=dict(site['allocation'],campaign_root=str(out)),
        allocation_deadline_epoch=deadline+120,paths=dict(site['paths'],compilation_cache_dir=str(out/'worker/cache')))
    write(out/'worker/SITE.json',site);worker['site_binding']=ref(out/'worker/SITE.json')
    for k in ['tmp','logs','cache','data']:worker[k]=str(out/'worker'/k)
    worker['gpu_environment']=dict(worker['gpu_environment'],TMPDIR=str(out/'worker/tmp'),XDG_CACHE_HOME=str(out/'worker/cache'))
    worker['native_environment']=worker['gpu_environment'];write(out/'WORKER_PREPARED.json',worker)
    parent=dict(read(root/'V914/D0_03/PARENT_PREPARED.json'),**changes,registered_root=str(out),role='V914_APPROVED_F1_ONLY_TASK',
        registry_scope='V914_APPROVED_F1_ONLY_TASK',resident_server_spec=ref(out/'WORKER_PREPARED.json'),
        cases=[str(out/c['id']/'PREPARED_SPEC.json')for c in cards],new_physical_requests_budget=2,new_native_tick_budget=71406,new_model_generations_budget=240)
    for k in ['tmp','logs','cache','data']:parent[k]=str(out/k)
    write(out/'PARENT_PREPARED.json',parent);cases=[]
    for row in reg['schedule']:
        folder=out/row['id'];dirs(folder);f,item=fields(template,reg,row);write(folder/'PANEL.json',[item])
        env=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        spec=dict(template,**changes,**f,registered_root=str(folder),interface_comparison_link='L1',comparison_original_case=historical_ref()[0],
            registered_panel=ref(folder/'PANEL.json'),resident_server_spec=ref(out/'WORKER_PREPARED.json'),native_environment=env,
            terminal_fence_path='/dev/shm/V914-F1-PREFLIGHT-NOT-ACTIVE/terminal')
        for k in ['tmp','logs','cache','data']:spec[k]=str(folder/k)
        validate(spec,reg,row,base);p=folder/'PREPARED_SPEC.json';write(p,spec)
        assert m.case_main(p,None,preflight=True)==0;cases.append(dict(id=row['id'],spec=ref(p)))
    write(out/'PREPARED_ENTRY.json',dict(parent=ref(out/'PARENT_PREPARED.json'),worker=ref(out/'WORKER_PREPARED.json'),cases=cases,
        actual_native_interpreter=__import__('sys').executable,two_actual_native_entries_passed=True,
        no_new_physics_or_neural_calls=True,actual_F1_allocation=ref(out/'ACTUAL_F1_SCIENTIFIC_ALLOCATION.json'),
        source=ref(Path(__file__))))
    write(out/'NATIVE_ENTRY_CPU_ONLY_ACTUAL.json',dict(passed=True,cases=cases,actual_interpreter=__import__('sys').executable,
        no_new_physics_or_neural_calls=True,only_task_membership_and_selector_hook_changed=True))
    print('V914_APPROVED_F1_TWO_REAL_NATIVE_CPU_ENTRIES_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
