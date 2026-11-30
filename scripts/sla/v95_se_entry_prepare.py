"""Prepare all fixed SE entries and run the ORIGINAL native CPU preflight; zero physics."""
import argparse
from pathlib import Path
import sys
import time
from v94_r4_experience_prepare import read,ref,sha,write,WORK
from v94_r4_experience_native import TEMPLATE_CASE,ORIGINAL
from v94_r4_experience_entry_repair import historical_ref
from v95_se_native_entry import entry,case_fields,validate_case,component_manifest,PLAN


def prepare(root):
    o=root/'V95/SE_NATIVE_01';assert not o.exists()
    roster_path=root/'V95/SE0_01/ROSTER.json';roster=read(roster_path)
    actual=read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json');assert actual['all_leases_closed']and actual['original_R2_not_started']
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(o);dirs(o/'worker');(o/'worker/ipc').mkdir()
    oldreg=read(ORIGINAL/'COMPARISON.json')
    model=dict(path=str(Path(roster['behavior']['Control_inference']['path']).parent),sha256=roster['behavior']['Control_inference']['sha256'])
    reg=dict(plan=PLAN,v95_role='F7_B_TRAIN_ONLY_SAFE_EXPLORATION',v95_roster=ref(roster_path),
        v4_block='LONG_HOLD',v4_model_role='F7B_TRAIN_SAFE_EXPLORATION',comparison_model=model,
        qualified_transport_spec=oldreg['qualified_transport_spec'],qualification_sha256=oldreg['qualification_sha256'],
        case_router_sha256=oldreg['case_router_sha256'],episode_sha256=oldreg['episode_sha256'],
        hold_request_sha256=oldreg['hold_request_sha256'],zero_training=True,
        place_scope_sha256=__import__('hashlib').sha256(m.place_scope_source((Path(template['source_root'])/m.MULTITASK_SCOPE).read_bytes()).encode()).hexdigest(),
        schedule=[dict(id=c['id'],task='HOLD_BLUE',link='L1',policy_seed=c['policy_seed'],max_ticks=35703,
                       policy_queries=120,wall_limit_s=1800)for c in roster['cards']])
    identity=component_manifest(reg)['checkpoint_sha256']
    for row in reg['schedule']:row['checkpoint']=identity
    write(o/'COMPARISON.json',reg)
    deadline=min(time.time()+6*3600,1796445712)
    authority=dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'),deadline_epoch=deadline,
        actual_V95_user_allocation=roster['actual_grant'],V95_roster=ref(roster_path),
        new_scientific_role='TRAIN_ONLY_SAFE_EXPLORATION_NO_RELEASE_PROMOTION',compatibility_only_original_native_ABI=True,
        native_request_cap=12,native_tick_cap=428436,generation_cap=1440,case_ids=[c['id']for c in roster['cards']],split='TRAIN_SAFE_EXPLORATION')
    write(o/'AUTHORITY_ABI_COMPAT.json',authority)
    changes=dict(campaign_root=str(o),mobile_group=str(o),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(o/'COMPARISON.json'),sim_only_project_authorization=ref(o/'AUTHORITY_ABI_COMPAT.json'),
        comparison_model=model,v95_roster=ref(roster_path),v95_root=str(root))
    worker=dict(read(ORIGINAL/'worker/EXECUTION_SPEC.json'),**changes,registered_root=str(o/'worker'),live_root=str(o/'worker'),
        ipc_root=str(o/'worker/ipc'),max_walltime_s=21600,max_gpu_hours=6,unified_requests_budget=1440,
        new_complete_generations_budget=1440,comparison_noise_cardinality=1440,compilation_cache_dir=str(o/'worker/cache'))
    site=read(ORIGINAL/'worker/SITE.json');site.update(allocation=dict(site['allocation'],campaign_root=str(o)),
        allocation_deadline_epoch=deadline+120,paths=dict(site['paths'],compilation_cache_dir=str(o/'worker/cache')))
    write(o/'worker/SITE.json',site);worker['site_binding']=ref(o/'worker/SITE.json')
    worker['sample_noise']=dict(path=str(o/'REAL_CUDA_NOISE_BANK_NOT_YET_SEALED.json'),sha256='PENDING_GPU_PRNG_NO_NEURAL_CALLS')
    for k in ['tmp','logs','cache','data']:worker[k]=str(o/'worker'/k)
    worker['gpu_environment']=dict(worker['gpu_environment'],TMPDIR=str(o/'worker/tmp'),XDG_CACHE_HOME=str(o/'worker/cache'))
    worker['native_environment']=worker['gpu_environment'];write(o/'WORKER_CANDIDATE.json',worker)
    parent=dict(read(ORIGINAL/'EXECUTION_SPEC.json'),**changes,registered_root=str(o),
        role='V95_F7B_TRAIN_ONLY_SAFE_EXPLORATION',registry_scope='V95_F7B_TRAIN_ONLY_SAFE_EXPLORATION',
        resident_server_spec=ref(o/'WORKER_CANDIDATE.json'),cases=[str(o/c['id']/'PREFLIGHT_SPEC.json')for c in roster['cards']],
        new_physical_requests_budget=12,new_native_tick_budget=428436,new_model_generations_budget=1440)
    for k in ['tmp','logs','cache','data']:parent[k]=str(o/k)
    write(o/'PARENT_CANDIDATE.json',parent)
    cases=[]
    for row in reg['schedule']:
        folder=o/row['id'];dirs(folder);fields,item=case_fields(template,reg,row);write(folder/'PANEL.json',[item])
        native=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        case=dict(template,**changes,**fields,registered_root=str(folder),interface_comparison_link='L1',
            comparison_original_case=historical_ref()[0],registered_panel=ref(folder/'PANEL.json'),
            resident_server_spec=ref(o/'WORKER_CANDIDATE.json'),native_environment=native,
            terminal_fence_path='/dev/shm/V95-SE-PREFLIGHT-ONLY/terminal')
        for k in ['tmp','logs','cache','data']:case[k]=str(folder/k)
        validate_case(case,reg,row,base)
        p=folder/'PREFLIGHT_SPEC.json';write(p,case);cases.append(dict(id=row['id'],spec=ref(p)))
    write(o/'STATIC_PREPARED.json',dict(cases=cases,worker=ref(o/'WORKER_CANDIDATE.json'),parent=ref(o/'PARENT_CANDIDATE.json'),
        original_native_worker_physical_sources_unchanged=True,new_model_factory_only_source_SHA256=m.v95_worker_source_SHA256,
        no_ACTIVE_leases=True,model_calls=0,physics_ticks=0,optimizer_updates=0,source=ref(Path(__file__))))
    print('SE12_STATIC_NATIVE_ROLE_PREPARED_ZERO_PHYSICS_NO_NOISE_BANK_YET')


def native_preflight(root):
    o=root/'V95/SE_NATIVE_01';prepared=read(o/'STATIC_PREPARED.json');m=entry()
    for row in prepared['cases']:
        p=Path(row['spec']['path']);assert sha(p)==row['spec']['sha256'];assert m.case_main(p,None,preflight=True)==0
    write(o/'NATIVE_INTERPRETER_CPU_ACTUAL.json',dict(status='V95_SE12_ORIGINAL_NATIVE_INTERPRETER_CPU_ENTRY_PASS_NOT_REAL_QUALIFICATION',
        cases=prepared['cases'],interpreter=sys.executable,entry_source=ref(Path(__file__)),
        physical_source_transformations='ORIGINAL_R4_QUALIFIED_CASE_ROUTER_AND_L1_ONLY_UNCHANGED',
        worker_model_factory_only_transformation_SHA256=m.v95_worker_source_SHA256,
        old_F7_science_FAIL_preserved=True,front_two_actual_qualifications='NOT_STARTED_REQUIRED',
        actual_live_worker_import_site_prng_lease_resource_preflight='STILL_REQUIRED_BEFORE_DISPATCH',
        no_ACTIVE_leases=True,network_calls=0,optimizer_updates=0,physics_ticks=0))
    print('SE12_ORIGINAL_NATIVE_CPU_PASS_NOT_ACTUAL_PHYSICAL_QUALIFICATION')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','native_preflight']);p.add_argument('root',type=Path)
    a=p.parse_args();globals()[a.mode](a.root)
