"""The unstarted D0 F2 Teacher arm on a fresh owner lease, never a B0 retry."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
from v94_r4_experience_prepare import read,ref,write,sha
from v94_r4_experience_entry_repair import historical_ref
from v914_native_entry import entry,validate_case


def prepare(root,ident='V914_D0_02_TEACHER'):
    assert ident in ['V914_D0_02_TEACHER','V914_D0_03_TEACHER']
    old=root/'V914/D0_03';out=root/('V914/D0_TEACHER_FOLLOWUP_'+ident[-10:-8]);closed=read(old/'STAGE_CLOSE_ACTUAL.json')
    assert ident in closed['remaining_unstarted']and closed['unknown_results']==0
    assert not list((root/'V914').glob('*/'+ident+'/NATIVE_REQUEST.json'))
    assert all(read(old/p)['status']=='CLOSED'for p in ['control/LEASE.json','worker/control/LEASE.json'])
    assert not any(read(root/p)['status']=='ACTIVE'for p in ['V914/D1_04/control/LEASE.json','V914/D1_D3_01/control/LEASE.json','V914/D3_F2_REPLICATION_01/control/LEASE.json'])
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(out);roster=read(root/'V914/D0_ROSTER.json');card=next(c for c in roster['cards']if c['id']==ident)
    source_case=Path(card['source_teacher_spec']['path']).parent;prior=read(source_case/'RESULT.private.json')
    assert prior['detail']['task_success']and prior['completed']and not prior['unsafe']and not prior['technical_failure']and prior['shutdown_clean']
    current=read(old/'V914_D0_00_TEACHER/RESULT.private.json');assert current['detail']['task_success']and not current['unsafe']
    import go2arx5_vla.world_model.multitask_teacher_episode_v6 as episode
    import go2arx5_vla.world_model.multitask_teacher_v6 as planner
    assert ref(Path(episode.__file__))==roster['Teacher_sources']['episode']and ref(Path(planner.__file__))==roster['Teacher_sources']['planner']
    review=dict(scope='ONLY_ORIGINAL_UNSTARTED_TEACHER_ARM',scene=card['scene_name'],known_risk='Student near-field wrist-target contact while P10 stays open',
        student_shared_risk_tasks_stay_paused=True,independent_basis=['same full Teacher source as fresh safe F1 success',
        'same scene/reset has complete safe historical Teacher trace; history not counted as new run',
        'Teacher has its own measured CLOSE/LIFT/HOLD decisions; no Student handoff, fallback or VLA output'],
        historical_scene_Teacher=ref(source_case/'RESULT.private.json'),current_F1=ref(old/'V914_D0_00_TEACHER/RESULT.private.json'),
        actual_trial_still_required=True,no_claim_historical_STOP_version_matches=True,
        no_controller_or_safety_change=True,no_old_World_resumed=True,
        actual_task_first_starts_before=11 if ident=='V914_D0_02_TEACHER'else 12,
        actual_D0_starts_before=3 if ident=='V914_D0_02_TEACHER'else 4,
        actual_D0_starts_after_max=4 if ident=='V914_D0_02_TEACHER'else 5,D0_original_cap=8,
        new_starts=1,new_ticks_max=35703,neural_calls_max=0,original_total60_pool_unchanged=True,epoch=time.time())
    write(out/'INDEPENDENT_TEACHER_RISK_REVIEW.json',review)
    reg=read(old/'COMPARISON.json');write(out/'COMPARISON.json',reg);deadline=min(time.time()+2100,1796445712-300)
    authority=dict(read(old/'AUTHORITY_ABI_COMPAT.json'),deadline_epoch=deadline,
        native_request_cap=1,native_tick_cap=35703,generation_cap=0,case_ids=[ident],unstarted_D0_arm_only=True)
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    # Original physical STUDENT ABI descriptor only; Teacher never requests it.
    server=dict(read(old/'WORKER_PREPARED.json'),campaign_root=str(out),Teacher_no_service_started=True)
    write(out/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json',server)
    changes=dict(campaign_root=str(out),mobile_group=str(out),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'),
        resident_server_spec=ref(out/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json'))
    folder=out/ident;dirs(folder);original=read(old/ident/'SEALED_SPEC.json')
    write(folder/'PANEL.json',read(Path(original['registered_panel']['path'])))
    spec=dict(original,**changes,registered_root=str(folder),registered_panel=ref(folder/'PANEL.json'),
        native_environment=dict(original['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros')))
    for k in ['tmp','logs','cache','data']:spec[k]=str(folder/k)
    row=next(x for x in reg['schedule']if x['id']==ident);validate_case(spec,reg,row,base)
    p=folder/'PREPARED_SPEC.json';write(p,spec);assert m.case_main(p,None,preflight=True)==0
    parent=dict(read(old/'PARENT_PREPARED.json'),**changes,registered_root=str(out),cases=[str(p)],
        role='V914_ORIGINAL_D0_F2_TEACHER',registry_scope='V914_ORIGINAL_D0_F2_TEACHER',
        new_physical_requests_budget=1,new_native_tick_budget=35703,new_model_generations_budget=0)
    for k in ['tmp','logs','cache','data']:parent[k]=str(out/k)
    write(out/'PARENT_PREPARED.json',parent)
    write(out/'PREPARED_ENTRY.json',dict(parent=ref(out/'PARENT_PREPARED.json'),case=ref(p),id=ident,
        actual_native_interpreter=__import__('sys').executable,CPU_membership_passed=True,
        risk_review=ref(out/'INDEPENDENT_TEACHER_RISK_REVIEW.json'),no_physics_or_neural_calls=True,source=ref(Path(__file__))))
    print('V914_ORIGINAL_TEACHER_COLD_ENTRY_CPU_PASS',ident,flush=True)


def run(root,ident='V914_D0_02_TEACHER'):
    assert ident in ['V914_D0_02_TEACHER','V914_D0_03_TEACHER']
    out=root/('V914/D0_TEACHER_FOLLOWUP_'+ident[-10:-8]);prepared=read(out/'PREPARED_ENTRY.json');assert prepared['CPU_membership_passed']
    assert not(out/'EXECUTION_SPEC.json').exists();m=entry();_,base,template=historical_ref();m.bind_native(template)
    from scripts.pi0292.durable import OwnerLock
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import close
    from scripts.sla_transfer_v14.b2_owner import check_occupancy
    from scripts.sla_transfer_v14.native_terminal_gate import OPEN
    available=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
    assert available>=36*1024**3 and shutil.disk_usage(out).free>82*1024**3
    assert sha(Path(prepared['case']['path']))==prepared['case']['sha256']
    parent=read(Path(prepared['parent']['path']));assert parent['deadline_epoch']-time.time()>1900
    register(parent,[(out,parent)]);write(out/'SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__))))
    child=None;code=1;rp=None
    try:
        with TemporaryDirectory(prefix='sla-v914-teacher-f2-',dir='/dev/shm')as private:
            fence=Path(private)/'terminal';fence.write_bytes(OPEN);fence.chmod(0o600)
            with closing(OwnerLock(Path(template['mobile_world_lock'])))as lock:
                check_occupancy(template);deadline=min(parent['deadline_epoch']-120,time.time()+1800)
                spec=dict(read(Path(prepared['case']['path'])),terminal_fence_path=str(fence),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120)
                folder=out/prepared['id'];register(parent,[(folder,spec)])
                env=dict(os.environ,**spec['native_environment']);env['PYTHONPATH']=os.environ['V914_TEACHER_DEPLOY_PYTHONPATH']+':'+spec['native_environment']['PYTHONPATH']
                with(folder/'logs/owner.log').open('xb')as f:
                    child=subprocess.Popen([spec['python'],'-Bu',str(Path(__file__)),'--case',str(folder/'EXECUTION_SPEC.json'),'--fd',str(lock.handle.fileno())],
                        env=env,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.handle.fileno(),))
                write(folder/'NATIVE_REQUEST.json',dict(pid=child.pid,epoch=time.time(),spec=ref(folder/'EXECUTION_SPEC.json')))
                code=m.finish(child,max(1,deadline-time.time()+60));rp=folder/'RESULT.private.json';v=read(rp)
                assert v['actual_native_integrations']<=35703 and v['model_generations']==0 and read(folder/'control/LEASE.json')['status']=='CLOSED'
                write(out/'TEACHER_TERMINAL_ACTUAL.json',dict(code=code,result=ref(rp),actual_ticks=v['actual_native_integrations'],
                    completed=v['completed'],unsafe=v['unsafe'],technical_failure=v['technical_failure'],detail=v['detail'],
                    not_autonomous_student_success=True,no_teacher_assisted_student=True))
                print('V914_ORIGINAL_TEACHER_TERMINAL',ident,code,v['actual_native_integrations'],flush=True)
    finally:
        if child is not None and child.poll()is None:child.send_signal(signal.SIGINT);m.finish(child,90)
        close(parent,code,role='ORIGINAL_D0_F2_TEACHER_ONLY',result_path=str(rp)if rp else None)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run'],nargs='?');p.add_argument('root',type=Path,nargs='?');p.add_argument('--id',default='V914_D0_02_TEACHER');p.add_argument('--case',type=Path);p.add_argument('--fd',type=int);a=p.parse_args()
    if a.case:raise SystemExit(entry().case_main(a.case,a.fd))
    globals()[a.mode](a.root,a.id)
