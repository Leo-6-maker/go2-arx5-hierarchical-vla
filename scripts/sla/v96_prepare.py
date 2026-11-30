"""Bind the actual V96 sixteen-card grant to the existing finite native runner."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_native import ORIGINAL
from v94_r4_experience_entry_repair import historical_ref
from v96_native_entry import PLAN,entry,case_fields,validate_case,component_manifest


def roster(root):
    target=root/'V96';g=read(target/'USER_ALLOCATION_ACTUAL.json');plan_path=target/'PLAN/REGISTRY.json';plan=read(plan_path)
    assert g['actual_grant']and g['plan_SHA']==PLAN and g['callable_caps']==plan['DATA19']['callable_cap']
    old_path=root/'V95/PROPOSED_NATURAL_DATA19_02/REGISTRY_PROPOSED.json';old=read(old_path)
    raw=old_path.read_bytes();blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    assert blob==plan['original_data19_proposal']['blob_sha']=='e42c08ceee659c61a10fe70ffb4d87daa77522e9'
    original={c['id']:c for c in old['cards']};cards=[]
    for phase in plan['DATA19']['phases']:
        if phase['id']=='Q_G00':continue
        for name in phase['card_ids']:
            card=dict(original[name]);locked,=[x for x in plan['DATA19']['original_cards']if x['id']==name]
            for key in ['id','unused_original_slot','reset','family','critic_role','policy_seed','max_ticks','maximum_queries']:
                assert card[key]==locked[key]
            assert card['source_scene']['sha256']==locked['scene_SHA256']
            assert sha(Path(card['source_scene']['path']))==locked['scene_SHA256']
            assert locked['scene']!='CHV1-TRAIN-F2-G00'
            teacher=read(Path(card['source_teacher_spec']['path']));assert sha(Path(card['source_teacher_spec']['path']))==card['source_teacher_spec']['sha256']
            assert teacher['mobile_condition']['layout']==locked['scene'] and teacher['collection_split']=='TRAIN'
            card.update(phase=phase['id'],scene_name=locked['scene'],execution_authorized=True)
            cards.append(card)
    assert len(cards)==16 and [int(c['id'][-2:])for c in cards]==g['callable_card_suffixes']
    assert sum(c['max_ticks']for c in cards)==571248
    for key in ['Control_complete','Control_inference','head_binding','head_complete']:
        a=old['behavior'][key];assert sha(Path(a['path']))==a['sha256']
    value=dict(schema='V96_ACTUALLY_GRANTED_GUARDED_NATURAL_ROSTER',actual_grant=ref(target/'USER_ALLOCATION_ACTUAL.json'),
        plan_registry=ref(plan_path),source_original_proposal=ref(old_path),source_original_Git_blob=blob,
        source_proposal_not_permission=True,behavior=old['behavior'],caps=g['callable_caps'],cards=cards,
        phases=[x for x in plan['DATA19']['phases']if x['id']!='Q_G00'],quarantine_suffixes=[3,14,18],
        quarantine_scene='CHV1-TRAIN-F2-G00',any_physical_STOP_pauses_remainder=True,
        no_known_pair_exception=True,all_original_lower_control_and_physics_frozen=True,source=ref(Path(__file__)))
    write(target/'ROSTER.json',value)
    print('V96_ACTUAL_ROSTER16_PRELOCKED_QUARANTINE3_NO_NATIVE_DISPATCH')


def prepare(root):
    o=root/'V96/ENTRY_02';assert not o.exists();rp=root/'V96/ROSTER.json';roster=read(rp)
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(o);dirs(o/'worker');(o/'worker/ipc').mkdir()
    prior=read(root/'V95/SE_QUALIFICATION_01/STAGE_CLOSE_ACTUAL.json')
    assert prior['remaining10_not_started'] and prior['unknown_native_results']==0
    assert all(read(p)['status']=='CLOSED'for p in(root/'V95/SE_QUALIFICATION_01').rglob('LEASE.json'))
    oldreg=read(ORIGINAL/'COMPARISON.json')
    model=dict(path=str(Path(roster['behavior']['Control_inference']['path']).parent),sha256=roster['behavior']['Control_inference']['sha256'])
    reg=dict(plan=PLAN,v96_role='GUARDED_F7B_NATURAL_TRAIN',v96_roster=ref(rp),
        v4_block='LONG_HOLD',v4_model_role='F7B_TRAIN_GUARDED_V96',comparison_model=model,
        qualified_transport_spec=oldreg['qualified_transport_spec'],qualification_sha256=oldreg['qualification_sha256'],
        case_router_sha256=oldreg['case_router_sha256'],episode_sha256=oldreg['episode_sha256'],
        hold_request_sha256=oldreg['hold_request_sha256'],zero_training=True,
        place_scope_sha256=hashlib.sha256(m.place_scope_source((Path(template['source_root'])/m.MULTITASK_SCOPE).read_bytes()).encode()).hexdigest(),
        schedule=[dict(id=c['id'],task='HOLD_BLUE',link='L1',policy_seed=c['policy_seed'],max_ticks=35703,
                       policy_queries=120,wall_limit_s=1800,phase=c['phase'])for c in roster['cards']])
    identity=component_manifest(reg)['checkpoint_sha256']
    for row in reg['schedule']:row['checkpoint']=identity
    write(o/'COMPARISON.json',reg)
    technical=read(root/'V96/ENTRY01_ZERO_NATIVE_RECONCILED_ACTUAL.json')
    assert technical['actual_native_World_starts']==technical['neural_component_START']==0
    deadline=min(technical['original_scientific_deadline_epoch'],1796445712)
    remaining_GPU_seconds=int(18000-technical['charged_V96_GPU_seconds'])
    authority=dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'),deadline_epoch=deadline,
        actual_V96_user_allocation=roster['actual_grant'],V96_roster=ref(rp),
        new_scientific_role='V96_GUARDED_NATURAL_TRAIN_NO_RELEASE_PROMOTION',compatibility_only_original_native_ABI=True,
        native_request_cap=16,native_tick_cap=571248,generation_cap=1920,case_ids=[c['id']for c in roster['cards']],
        quarantine_suffixes=[3,14,18],split='TRAIN_GUARDED_V96',all_physical_STOP_pauses_remainder=True)
    write(o/'AUTHORITY_ABI_COMPAT.json',authority)
    changes=dict(campaign_root=str(o),mobile_group=str(o),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(o/'COMPARISON.json'),sim_only_project_authorization=ref(o/'AUTHORITY_ABI_COMPAT.json'),
        comparison_model=model,v96_roster=ref(rp),v96_root=str(root))
    worker=dict(read(ORIGINAL/'worker/EXECUTION_SPEC.json'),**changes,registered_root=str(o/'worker'),live_root=str(o/'worker'),
        ipc_root=str(o/'worker/ipc'),max_walltime_s=remaining_GPU_seconds,max_gpu_hours=remaining_GPU_seconds/3600,unified_requests_budget=1920,
        new_complete_generations_budget=1920,comparison_noise_cardinality=1920,compilation_cache_dir=str(o/'worker/cache'))
    site=read(ORIGINAL/'worker/SITE.json');site.update(allocation=dict(site['allocation'],campaign_root=str(o)),
        allocation_deadline_epoch=deadline+120,paths=dict(site['paths'],compilation_cache_dir=str(o/'worker/cache')))
    write(o/'worker/SITE.json',site);worker['site_binding']=ref(o/'worker/SITE.json')
    worker['sample_noise']=dict(path=str(root/'V96/CUDA_NOISE.json'),sha256='PENDING_REAL_CUDA_NO_NETWORK')
    for k in ['tmp','logs','cache','data']:worker[k]=str(o/'worker'/k)
    worker['gpu_environment']=dict(worker['gpu_environment'],TMPDIR=str(o/'worker/tmp'),XDG_CACHE_HOME=str(o/'worker/cache'))
    worker['native_environment']=worker['gpu_environment'];write(o/'WORKER_CANDIDATE.json',worker)
    parent=dict(read(ORIGINAL/'EXECUTION_SPEC.json'),**changes,registered_root=str(o),role='V96_F7B_GUARDED_NATURAL_TRAIN',
        registry_scope='V96_F7B_GUARDED_NATURAL_TRAIN',resident_server_spec=ref(o/'WORKER_CANDIDATE.json'),
        cases=[str(o/c['id']/'PREPARED_SPEC.json')for c in roster['cards']],
        new_physical_requests_budget=16,new_native_tick_budget=571248,new_model_generations_budget=1920)
    for k in ['tmp','logs','cache','data']:parent[k]=str(o/k)
    write(o/'PARENT_CANDIDATE.json',parent)
    cases=[]
    for row in reg['schedule']:
        folder=o/row['id'];dirs(folder);fields,item=case_fields(template,reg,row);write(folder/'PANEL.json',[item])
        native=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        case=dict(template,**changes,**fields,registered_root=str(folder),interface_comparison_link='L1',
            comparison_original_case=historical_ref()[0],registered_panel=ref(folder/'PANEL.json'),
            resident_server_spec=ref(o/'WORKER_CANDIDATE.json'),native_environment=native,
            terminal_fence_path='/dev/shm/V96-PREFLIGHT-NOT-ACTIVE/terminal')
        for k in ['tmp','logs','cache','data']:case[k]=str(folder/k)
        validate_case(case,reg,row,base);p=folder/'PREPARED_SPEC.json';write(p,case);cases.append(dict(id=row['id'],spec=ref(p)))
    write(o/'STATIC_PREPARED.json',dict(cases=cases,worker=ref(o/'WORKER_CANDIDATE.json'),parent=ref(o/'PARENT_CANDIDATE.json'),
        original_physical_sources_unchanged=True,new_model_factory_only_source_SHA256=m.v96_worker_source_SHA256,
        no_ACTIVE_leases=True,model_calls=0,physics_ticks=0,optimizer_updates=0,source=ref(Path(__file__))))
    print('V96_16_ORIGINAL_NATIVE_ENTRIES_PREPARED_WITHOUT_ACTIVE_LEASE')


def native_preflight(root):
    o=root/'V96/ENTRY_02';prepared=read(o/'STATIC_PREPARED.json');m=entry()
    for row in prepared['cases']:
        p=Path(row['spec']['path']);assert sha(p)==row['spec']['sha256'];assert m.case_main(p,None,preflight=True)==0
    write(o/'NATIVE_INTERPRETER_CPU_ACTUAL.json',dict(status='V96_16_ORIGINAL_NATIVE_CPU_ENTRY_PASS_NOT_PHYSICS',
        cases=prepared['cases'],interpreter=sys.executable,source=ref(Path(__file__)),network_calls=0,physics_ticks=0,
        optimizer_updates=0,quarantine_never_entered=True,actual_safety_and_stage_consumption_still_required=True))
    print('V96_16_ACTUAL_NATIVE_INTERPRETER_CPU_PASS')


def noise(root):
    import jax
    import numpy as np
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    o=root/'V96';w=read(o/'ENTRY_01/WORKER_CANDIDATE.json');roster=read(o/'ROSTER.json')
    assert not(o/'CUDA_NOISE.json').exists()and not(o/'ENTRY_01/control/LEASE.json').exists()
    assert jax.default_backend()=='gpu'and len(jax.local_devices())==1 and not jax.config.jax_enable_x64
    with closing(OwnerLock(Path(w['neural_owner_lock']))):
        site=read(Path(w['site_binding']['path']));resource=check_gpu(w['GPU_uuid'],w['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
        before=time.monotonic();used=set()
        old=read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')['cards']+read(root/'V95/SE_QUALIFICATION_01/STAGE_CLOSE_ACTUAL.json')['results']
        for card in old:
            for p in(Path(card['result']['path']).parent/'native-01/g7-queries').glob('*/MODEL_REQUEST.private.json'):used.add(read(p)['noise_id'])
        assert len(used)==329
        def fingerprint(seed):return hashlib.sha256(np.asarray(jax.random.normal(jax.random.PRNGKey(seed),(1,40,32),dtype=np.float32)).tobytes()).hexdigest()
        bank=read(Path(read(ORIGINAL/'worker/EXECUTION_SPEC.json')['sample_noise']['path']))
        assert all(fingerprint(x['noise_id'])==x['gpu_sha256']for x in[bank['tensors'][0],bank['tensors'][len(bank['tensors'])//2],bank['tensors'][-1]])
        rows=[];keys=set();hashes=set()
        for card in roster['cards']:
            for q in range(120):
                seed=card['policy_seed']+q;digest=fingerprint(seed)
                assert seed not in used and seed not in keys and digest not in hashes
                keys.add(seed);hashes.add(digest);rows.append(dict(case=card['id'],query=q,noise_id=seed,gpu_sha256=digest))
        assert len(rows)==1920
        write(o/'CUDA_NOISE.json',dict(plan=PLAN,roster=ref(o/'ROSTER.json'),tensors=rows,old329_consumed_overlap=0,
            measured_GPU_seconds=time.monotonic()-before,resource_actual=resource,old_three_sampler_sentinels_match=True,
            model_calls=0,physics_ticks=0,optimizer_updates=0,source=ref(Path(__file__))))
    print('V96_1920_REAL_CUDA_NOISE_NO_NEURAL_OR_PHYSICS')


def seal(root):
    o=root/'V96/ENTRY_02';w=read(o/'WORKER_CANDIDATE.json');w['sample_noise']=ref(root/'V96/CUDA_NOISE.json')
    write(o/'WORKER_PREPARED.json',w);p=read(o/'PARENT_CANDIDATE.json');p['resident_server_spec']=ref(o/'WORKER_PREPARED.json')
    write(o/'PARENT_PREPARED.json',p)
    rows=[]
    for c in read(o/'STATIC_PREPARED.json')['cases']:
        f=Path(c['spec']['path']);s=read(f);s['resident_server_spec']=ref(o/'WORKER_PREPARED.json')
        target=f.parent/'SEALED_SPEC.json';write(target,s);rows.append(dict(id=c['id'],spec=ref(target)))
    write(o/'PREPARED_ENTRY.json',dict(parent=ref(o/'PARENT_PREPARED.json'),worker=ref(o/'WORKER_PREPARED.json'),cases=rows,
        true_noise=ref(root/'V96/CUDA_NOISE.json'),quarantine_never_prepared=True,model_calls=0,physics_ticks=0,source=ref(Path(__file__))))
    print('V96_16_SEALED_ENTRY_NO_ACTIVE_LEASE')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['roster','prepare','native_preflight','noise','seal']);p.add_argument('root',type=Path)
    a=p.parse_args();globals()[a.mode](a.root)
