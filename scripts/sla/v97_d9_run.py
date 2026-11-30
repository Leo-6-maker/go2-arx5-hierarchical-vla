"""Finite D9 dispatch with the existing owner, native registry, Journal and locks."""
import argparse
from contextlib import closing
import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref
from v97_d9_native_entry import PLAN,entry,role,validate_case


def run(root):
    assert os.getuid()==2009
    out=root/'V97/D9_ENTRY_02';prepared=read(out/'PREPARED_ENTRY.json');reg=read(out/'COMPARISON.json');roster=role(reg)
    assert not(out/'EXECUTION_SPEC.json').exists()and not(out/'control/LEASE.json').exists()
    proof=read(out/'WORKER_BUNDLE_CPU_03_ACTUAL.json')
    assert proof['actual_worker_imports_and_scope_CPU_pass']and proof['frozen_prediction_same_function_object']
    for n,d in proof['runtime_files'].items():assert sha(Path(__file__).parent/n)==d
    for r in [prepared['parent'],prepared['worker']]+[c['spec']for c in prepared['cases']]:assert sha(Path(r['path']))==r['sha256']
    worker=read(Path(prepared['worker']['path']));parent=read(Path(prepared['parent']['path']))
    old=root/'V96/ENTRY_02';closed=read(old/'STAGE_CLOSE_ACTUAL.json')
    assert closed['unknown_native_results']==0 and closed['known_native_ticks']==79665
    assert all(read(p)['status']=='CLOSED'for p in old.rglob('LEASE.json'))
    old_unit=subprocess.run(['systemctl','--user','show','wm02-V96-F7B-DATA16-02.service','-p','MainPID','-p','ActiveState'],capture_output=True,text=True,check=True).stdout
    assert 'MainPID=0'in old_unit and 'ActiveState=inactive'in old_unit
    assert time.time()+2500<parent['deadline_epoch']<=1796445712
    origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
    conservative_global=572400+66343+math.ceil(2*(time.time()-origin))
    assert conservative_global+16000+3600<=320*3600
    assert 8+7+6+3==24 and 190265+249921<=856872 and 580+600<=2880 and 1350+1800<=8700
    assert 1332.7027830155566+16000<=18000 and 3374.1227971492335+16000<=43200
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from scripts.pi0292.durable import OwnerLock,write as durable_write
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import close
    from scripts.sla_transfer_v14.b2_owner import check_occupancy
    from scripts.sla_transfer_v14.native_terminal_gate import OPEN
    from m38_gpu_preflight_v1 import check_gpu
    import shutil
    site=read(Path(worker['site_binding']['path']))
    resources=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
    disk=shutil.disk_usage(out);assert disk.free>82*1024**3
    with closing(OwnerLock(Path(template['mobile_world_lock']))):check_occupancy(template)
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):pass
    write(out/'LIVE_ADMISSION_ACTUAL.json',dict(plan=PLAN,actual_grant=roster['actual_grant'],roster=reg['v97_roster'],
        prepared=ref(out/'PREPARED_ENTRY.json'),worker_CPU=ref(out/'WORKER_BUNDLE_CPU_03_ACTUAL.json'),
        resource=resources,HDD_free_bytes=disk.free,conservative_global_GPU_seconds_before=conservative_global,
        cap_GPU_seconds=6000,cap_starts=3,cap_ticks=107109,cap_requests=120,cap_components=360,
        all_original_controls_frozen=True,no_old_World_reopen=True,source=ref(Path(__file__))))
    register(parent,[(out,parent),(out/'worker',worker)])
    write(out/'SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__))))
    model=None;child=None;values=[];started=[];gpu_clock=None;reason='NOT_STARTED';worker_code=None
    noise=read(root/'V97/D9_CUDA_NOISE.json')
    old_entry=read(root/'V97/D9_ENTRY_01/STAGE_CLOSE_ACTUAL.json')
    assert old_entry['started_cards']==[] and old_entry['component_counts']==dict(START=0,COMPLETE=0)
    prior_model_seconds=old_entry['model_process_seconds']
    try:
        from go2arx5_vla.sla_adapter.site_v2 import validate as validate_actual_site
        os.environ['CUDA_VISIBLE_DEVICES']=worker['GPU_uuid']
        actual_site=validate_actual_site(worker)
        write(out/'ACTUAL_REGISTERED_SITE_ENTRY_PASS.json',dict(epoch=time.time(),deadline_epoch=worker['deadline_epoch'],
            resource=actual_site,new_native_starts=0,new_neural_calls=0))
        env=dict(os.environ,**worker['gpu_environment']);env['PYTHONPATH']=os.environ['V97_DEPLOY_PYTHONPATH']
        env.update(JAX_PLATFORMS='cuda',PYTHONDONTWRITEBYTECODE='1');env.pop('JAX_ENABLE_X64',None);env.pop('XLA_PYTHON_CLIENT_PREALLOCATE',None)
        with(out/'worker/logs/worker.log').open('xb')as log:
            gpu_clock=time.time();model=subprocess.Popen([worker['python'],'-B',str(Path(__file__)),'--worker',str(out/'worker/EXECUTION_SPEC.json')],env=env,stdout=log,stderr=subprocess.STDOUT)
        write(out/'worker/SUPERVISOR.private.json',dict(pid=model.pid,epoch=time.time()))
        until=time.monotonic()+1100
        while not(out/'worker/READY.private.json').exists():
            if model.poll()is not None:raise RuntimeError('D9_WORKER_EXIT_BEFORE_READY_NO_UNKNOWN_RETRY')
            if time.monotonic()>=until:raise RuntimeError('D9_WORKER_READY_TIMEOUT')
            time.sleep(1)
        write(out/'MODEL_READY_EVENT.json',dict(pid=model.pid,epoch=time.time(),native_starts=0))
        schedule={c['id']:c for c in reg['schedule']};cards={c['id']:c for c in roster['cards']}
        for index,locked in enumerate(prepared['cases']):
            assert model.poll()is None
            if index>0:assert values[0]['bidirectional_handoff']and values[0]['actual_ACK_trace_integrity']and values[0]['safe_terminal']
            deadline=min(parent['deadline_epoch'],gpu_clock+6000-noise['measured_GPU_seconds']-prior_model_seconds)-180
            if time.time()+240>=deadline:reason='FINITE_WALL_INSUFFICIENT_FOR_NEXT_CARD';break
            with TemporaryDirectory(prefix='sla-v97-d9-',dir='/dev/shm')as tmp:
                fence=Path(tmp)/'terminal';fence.write_bytes(OPEN);fence.chmod(0o600)
                with closing(OwnerLock(Path(template['mobile_world_lock'])))as lock:
                    check_occupancy(template)
                    p=Path(locked['spec']['path']);assert sha(p)==locked['spec']['sha256']
                    spec=dict(read(p),terminal_fence_path=str(fence),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120)
                    validate_case(spec,reg,schedule[locked['id']],base)
                    folder=out/locked['id'];register(parent,[(folder,spec)])
                    env=dict(os.environ,**spec['native_environment']);env['PYTHONPATH']=os.environ['V97_DEPLOY_PYTHONPATH']+':'+env['PYTHONPATH']
                    with(folder/'logs/owner.log').open('xb')as log:
                        child=subprocess.Popen([spec['python'],'-B',str(Path(__file__)),'--case',str(folder/'EXECUTION_SPEC.json'),str(lock.handle.fileno())],
                            env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.handle.fileno(),))
                    started.append(locked['id']);write(folder/'NATIVE_REQUEST.json',dict(pid=child.pid,epoch=time.time(),spec=ref(folder/'EXECUTION_SPEC.json')))
                    code=m.finish(child,min(1920,max(1,deadline-time.time())));rp=folder/'RESULT.private.json'
                    if not rp.exists():
                        if not(folder/'native-01').exists():close(spec,code,reason='ENTRY_EXIT_WITHOUT_NATIVE_START')
                        raise RuntimeError('D9_NATIVE_RESULT_MISSING_UNKNOWN_NO_RETRY:'+locked['id'])
                    r=read(rp);d=r.get('detail')or{};a=r.get('trace_audit')or{};metrics=r.get('metrics')or{}
                    safe=bool(not r['unsafe']and not r['technical_failure']and r['shutdown_clean']and not r['physics_stops']and not r['mobile_safety_stop'])
                    integrity=bool(a.get('status')=='RECORDED_TRACE_CHECKS_PASS'and not a.get('errors')and not a.get('missing')
                        and(a.get('writer')or{}).get('dropped')==0 and a.get('applied_mixed_versions')==0 and a.get('unmatched_apply_versions')==0
                        and metrics.get('task_atoms',-1)==metrics.get('exact_solver_target_confirmed_atoms')==metrics.get('arm_request_atoms')==metrics.get('base_command_atoms')
                        and metrics.get('all_sampled_contacts_valid'))
                    dp=folder/'native-01/V97_D9_DATA_ACTUAL.private.json';data=read(dp)if dp.exists()else{}
                    record=dict(id=locked['id'],result=ref(rp),spec=ref(folder/'EXECUTION_SPEC.json'),code=code,
                        native_ticks=r['actual_native_integrations'],model_requests=r['model_generations'],safe_terminal=safe,
                        actual_ACK_trace_integrity=integrity,task_atoms=metrics.get('task_atoms'),auxiliary_task_success=d.get('task_success',False),
                        not_autonomous_success=True,bidirectional_handoff=data.get('actual_bidirectional_S_T_S_T',False),
                        selected_genuine=data.get('selected_genuine',0),selected_continuation=data.get('selected_continuation',0),
                        data_gate=data.get('genuine_min8_and_selected_min10_pass',False),source_head_split=cards[locked['id']]['head_split'])
                    assert record['native_ticks']<=35703 and record['model_requests']<=40
                    assert read(folder/'control/LEASE.json')['status']=='CLOSED'
                    values.append(record);durable_write(out/'PROGRESS_ACTUAL.json',values)
                    print('V97_D9_TERMINAL',json.dumps(record),flush=True)
                    if not safe or not integrity:reason='PHYSICAL_STOP_OR_TECHNICAL_OR_UNKNOWN_ALL_REMAINDER_PAUSED';break
                    if not record['bidirectional_handoff']or not record['task_atoms']:reason='BIDIRECTIONAL_CONSUMED_QUALIFICATION_NOT_ESTABLISHED';break
                    if not record['data_gate']:reason='GENUINE_STUDENT_CORRECTION_SUPPORT_INSUFFICIENT';break
        else:reason='D9_THREE_TERMINAL_REQUIRES_DATA_ADMISSION_BEFORE_F9'
    except BaseException:
        reason='TECHNICAL_EXCEPTION_NO_UNKNOWN_RETRY'
        write(out/'FAILURE.json',dict(traceback=traceback.format_exc(),started=started,completed_results=len(values)))
        raise
    finally:
        if child is not None and child.poll()is None:child.send_signal(signal.SIGINT);m.finish(child,90)
        if model is not None:
            write(out/'worker/ipc/FINISH.json',dict(epoch=time.time()));worker_code=m.finish(model,90)
            lease=out/'worker/control/LEASE.json'
            if lease.exists()and read(lease)['status']=='ACTIVE':
                assert model.poll()is not None
                write(out/'WORKER_EXIT_RECONCILIATION.json',dict(pid=model.pid,actual_exit=worker_code,no_replay=True))
                close(worker,worker_code,reason='OWN_RECORDED_WORKER_TERMINAL_RECONCILED')
        elif read(out/'worker/control/LEASE.json')['status']=='ACTIVE':
            close(worker,1,reason='PRE_WORKER_ACTUAL_SITE_REJECTION_ZERO_MODEL_PROCESS')
        calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]if(out/'COMPONENT_CALLS.jsonl').exists()else[]
        counts={k:sum(x['kind']==k for x in calls)for k in ['START','COMPLETE']}
        write(out/'STAGE_CLOSE_ACTUAL.json',dict(status='V97_D9_FINITE_STAGE_TERMINAL',reason=reason,started_cards=started,results=values,
            known_native_ticks=sum(x['native_ticks']for x in values),unknown_native_results=len(started)-len(values),component_counts=counts,
            model_process_seconds=0 if gpu_clock is None else time.time()-gpu_clock,noise_GPU_seconds=noise['measured_GPU_seconds'],
            prior_zero_native_entry_model_seconds=prior_model_seconds,noise_reused_charge_only_once=True,
            worker_exit=worker_code,no_automatic_F9_training_without_data_admission=True,source=ref(Path(__file__))))
        close(parent,0 if reason.startswith('D9_THREE')else 1,stage_reason=reason)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,nargs='?');p.add_argument('--worker',type=Path);p.add_argument('--case',type=Path);p.add_argument('fd',type=int,nargs='?');a=p.parse_args()
    if a.worker:raise SystemExit(entry().worker_main(a.worker))
    elif a.case:raise SystemExit(entry().case_main(a.case,a.fd if a.fd is not None else int(str(a.root))))
    else:run(a.root)
