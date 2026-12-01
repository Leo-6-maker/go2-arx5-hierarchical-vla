"""Finite D0 sequence on the existing native owner, Journal and WorldLock."""
import argparse
from contextlib import closing
import datetime
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref
from v914_native_entry import PLAN,entry,role,validate_case


def worker_main(path):return entry().worker_main(path)
def case_main(path,fd):return entry().case_main(path,fd)


def terminal(card,path,sp,code):
    r=read(path);d=r.get('detail')or{};s=d.get('score')or{};metrics=r.get('metrics')or{};a=r.get('trace_audit')or{}
    score_is_terminal=bool(s)
    last_safe=path.parent/'native-01/MULTITASK_SCORE_PROGRESS.private.json'
    if not s and last_safe.exists():s=read(last_safe)
    assert r['actual_native_integrations']<=35703 and r['model_generations']<=(120 if card['condition_role']=='B0'else 0)
    safe=not(r['unsafe']or r['technical_failure']or not r['shutdown_clean']or r['physics_stops']or r['mobile_safety_stop'])
    integrity=bool(a.get('status')=='RECORDED_TRACE_CHECKS_PASS'and not a.get('errors')and not a.get('missing')
        and(a.get('writer')or{}).get('dropped')==0 and a.get('applied_mixed_versions')==a.get('unmatched_apply_versions')==0
        and metrics.get('task_atoms',-1)==metrics.get('exact_solver_target_confirmed_atoms')==metrics.get('arm_request_atoms')==metrics.get('base_command_atoms')
        and metrics.get('all_sampled_contacts_valid'))
    phase=('UNKNOWN'if not s else'BASE80'if s.get('base_directional_motion_m',0)<.080 else'GRASP'if not s.get('ever_target_grasp',False)
        else'LIFT20'if s.get('maximum_lift_m',0)<.020 else'HOLD1'if s.get('longest_grasp_lift_hold_s',0)<1 else'COMPLETE')
    return dict(id=card['id'],condition_role=card['condition_role'],scene_name=card['scene_name'],family=card['family'],
        result=ref(path),spec=ref(sp),code=code,native_ticks=r['actual_native_integrations'],model_requests=r['model_generations'],
        safe_clean=bool(safe),ACK_trace_integrity=integrity,task_success=bool(d.get('task_success',False)),
        autonomous=card['condition_role']=='B0',Teacher_assisted_student=False,first_unmet_phase=phase,
        score=s,score_is_complete_terminal=score_is_terminal,last_safe_score_tick=s.get('native_step')if not score_is_terminal else None,
        terminal_reason=d.get('terminal_reason'),unsafe=r['unsafe'],technical_failure=r['technical_failure'],
        shutdown_clean=r['shutdown_clean'],physics_stops=r['physics_stops'],mobile_safety_stop=r['mobile_safety_stop'],
        task_atoms=metrics.get('task_atoms'),not_independent_confirmation=True)


def run(root):
    import json
    assert os.getuid()==2009
    out=root/'V914/D0_03';prepared=read(out/'PREPARED_ENTRY.json');reg=read(out/'COMPARISON.json');roster=role(reg)
    assert read(out/'NATIVE_CPU_QUALIFICATION_ACTUAL.json')['passed']
    assert not(out/'EXECUTION_SPEC.json').exists()and not(out/'control/LEASE.json').exists()
    for r in [prepared['parent'],prepared['worker']]+[c['spec']for c in prepared['cases']]:assert sha(Path(r['path']))==r['sha256']
    parent=read(Path(prepared['parent']['path']));worker=read(Path(prepared['worker']['path']))
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from scripts.pi0292.durable import OwnerLock,write as durable_write
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import close
    from scripts.sla_transfer_v14.b2_owner import check_occupancy
    from scripts.sla_transfer_v14.native_terminal_gate import OPEN
    from m38_gpu_preflight_v1 import check_gpu
    site=read(Path(worker['site_binding']['path']));resources=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
    disk=shutil.disk_usage(out);assert disk.free>82*1024**3
    with closing(OwnerLock(Path(template['mobile_world_lock']))):check_occupancy(template)
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):pass
    origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
    upper=572400+70843+900+math.ceil(2*(time.time()-origin))
    assert upper+15600<=320*3600 and parent['deadline_epoch']-time.time()>5000
    write(out/'LIVE_ADMISSION_ACTUAL.json',dict(plan=PLAN,actual_grant=roster['actual_grant'],resource=resources,
        original_single_owner_WorldLock=True,original_STOP_qualified=True,HDD_free=disk.free,
        conservative_global_seconds=upper,reserved_this_stage_GPU_seconds=15600,original_total_GPU_seconds_cap=320*3600,
        physics_start_cap=8,tick_cap=285624,no_old_scientific_roles_reopened=True,source=ref(Path(__file__))))
    register(parent,[(out,parent),(out/'worker',worker)])
    write(out/'SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__))))
    model=child=None;values=[];started=[];gpu_clock=None;worker_code=None;reason='NOT_STARTED'
    deploy=os.environ['V914_DEPLOY_PYTHONPATH']
    try:
        env=dict(os.environ,**worker['gpu_environment']);env['PYTHONPATH']=str(Path(__file__).parent)+':'+deploy
        env.update(JAX_PLATFORMS='cuda',PYTHONDONTWRITEBYTECODE='1');env.pop('JAX_ENABLE_X64',None);env.pop('XLA_PYTHON_CLIENT_PREALLOCATE',None)
        with(out/'worker/logs/worker.log').open('xb')as f:
            gpu_clock=time.time();model=subprocess.Popen([worker['python'],'-Bu',str(Path(__file__)),'--worker',str(out/'worker/EXECUTION_SPEC.json')],env=env,stdout=f,stderr=subprocess.STDOUT)
        write(out/'worker/SUPERVISOR.private.json',dict(pid=model.pid,epoch=time.time()))
        until=time.monotonic()+1100
        while not(out/'worker/READY.private.json').exists():
            if model.poll()is not None:raise RuntimeError('D0_MODEL_WORKER_TERMINAL_BEFORE_READY')
            if time.monotonic()>until:raise TimeoutError('D0_MODEL_READY_ENDPOINT')
            time.sleep(1)
        write(out/'MODEL_READY_EVENT.json',dict(pid=model.pid,epoch=time.time(),World_starts=0))
        cards={c['id']:c for c in roster['cards']};schedule={c['id']:c for c in reg['schedule']}
        reason='D0_COMPLETE_TASK_SEQUENCE_RUNNING'
        for locked in prepared['cases']:
            card=cards[locked['id']];assert model.poll()is None
            deadline=min(parent['deadline_epoch']-120,time.time()+1800)
            assert deadline-time.time()>300
            assert sum(x['native_ticks']for x in values)+35703<=285624
            with TemporaryDirectory(prefix='sla-v914-task-',dir='/dev/shm')as private:
                fence=Path(private)/'terminal';fence.write_bytes(OPEN);fence.chmod(0o600)
                with closing(OwnerLock(Path(template['mobile_world_lock'])))as lock:
                    check_occupancy(template);p=Path(locked['spec']['path']);assert sha(p)==locked['spec']['sha256']
                    spec=dict(read(p),terminal_fence_path=str(fence),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120)
                    validate_case(spec,reg,schedule[card['id']],base);folder=out/card['id'];register(parent,[(folder,spec)])
                    env=dict(os.environ,**spec['native_environment']);env['PYTHONPATH']=str(Path(__file__).parent)+':'+deploy+':'+spec['native_environment']['PYTHONPATH']
                    with(folder/'logs/owner.log').open('xb')as f:
                        child=subprocess.Popen([spec['python'],'-Bu',str(Path(__file__)),'--case',str(folder/'EXECUTION_SPEC.json'),'--fd',str(lock.handle.fileno())],
                            env=env,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.handle.fileno(),))
                    started.append(card['id']);write(folder/'NATIVE_REQUEST.json',dict(pid=child.pid,spec=ref(folder/'EXECUTION_SPEC.json'),epoch=time.time()))
                    code=m.finish(child,max(1,deadline-time.time()+60));rp=folder/'RESULT.private.json'
                    if not rp.exists():raise RuntimeError('D0_NATIVE_RESULT_MISSING_EFFECT_RECONCILIATION_REQUIRED:'+card['id'])
                    assert read(folder/'control/LEASE.json')['status']=='CLOSED'
                    record=terminal(card,rp,folder/'EXECUTION_SPEC.json',code);values.append(record);durable_write(out/'PROGRESS_ACTUAL.json',values)
                    print('V914_D0_TASK_TERMINAL',json.dumps(record),flush=True)
                    if not record['safe_clean']or not record['ACK_trace_integrity']:
                        reason='STOP_OR_SHARED_RISK_REQUIRES_RECONCILIATION_NO_OTHER_WORLD';break
        else:reason='ALL_EIGHT_D0_COMPLETE_TASK_ARMS_TERMINAL'
    except BaseException:
        reason='TECHNICAL_EXCEPTION_NO_UNKNOWN_REPLAY';write(out/'FAILURE.json',dict(traceback=traceback.format_exc(),started=started,completed=len(values)))
        raise
    finally:
        if child is not None and child.poll()is None:child.send_signal(signal.SIGINT);m.finish(child,90)
        if model is not None:
            write(out/'worker/ipc/FINISH.json',dict(epoch=time.time()));worker_code=m.finish(model,90)
            if read(out/'worker/control/LEASE.json')['status']=='ACTIVE':
                assert model.poll()is not None;close(worker,worker_code,reason='OWN_RECORDED_WORKER_EXIT')
        calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]if(out/'COMPONENT_CALLS.jsonl').exists()else[]
        write(out/'STAGE_CLOSE_ACTUAL.json',dict(status='V914_D0_FINITE_STAGE_TERMINAL',reason=reason,started_cards=started,results=values,
            known_ticks=sum(v['native_ticks']for v in values),unknown_results=len(started)-len(values),
            component_counts={k:sum(x['kind']==k for x in calls)for k in ['START','COMPLETE']},
            model_process_seconds=0 if gpu_clock is None else time.time()-gpu_clock,worker_exit=worker_code,
            remaining_unstarted=[c['id']for c in roster['cards']if c['id']not in started],source=ref(Path(__file__))))
        close(parent,0 if reason.startswith('ALL_EIGHT')else 1,stage_reason=reason)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,nargs='?');p.add_argument('--worker',type=Path);p.add_argument('--case',type=Path);p.add_argument('--fd',type=int);a=p.parse_args()
    if a.worker:raise SystemExit(worker_main(a.worker))
    elif a.case:raise SystemExit(case_main(a.case,a.fd))
    else:run(a.root)
