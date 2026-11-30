"""Two included SE qualification cards through existing owner/registry/native executor.

No optimizer, controller edits or new scheduler. A physical STOP terminates the
original chain and blocks the remainder. A safe task failure is still evidence.
"""
import argparse
from contextlib import closing
import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref
from v95_se_native_entry import entry,role,validate_case


def field_check(root):
    out=root/'V95/SE_QUALIFICATION_01';prepared=read(out/'PREPARED_ENTRY.json')
    reg=read(out/'COMPARISON.json');roster=role(reg)
    assert len(prepared['cases'])==2 and prepared['current_stage_max_ticks']==71406
    assert read(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json')['status']=='SE_FIRST_TWO_REAL_NOISE_ENTRY_CPU_PASS_NOT_PHYSICS'
    for row in prepared['cases']:assert sha(Path(row['spec']['path']))==row['spec']['sha256']
    for k in ['parent','worker']:assert sha(Path(prepared[k]['path']))==prepared[k]['sha256']
    worker=read(Path(prepared['worker']['path']))
    assert worker['unified_requests_budget']==240 and worker['new_complete_generations_budget']==240
    assert worker['max_walltime_s']==4800 and worker['sample_noise']['sha256']==sha(Path(worker['sample_noise']['path']))
    assert not(root/'V93/REC_R4_ROUND02').exists()
    return out,prepared,reg,roster,worker,read(Path(prepared['parent']['path']))


def worker_main(path):
    return entry().worker_main(path)


def case_main(path,fd):
    return entry().case_main(path,fd)


def run(root):
    assert os.getuid()==2009
    out,prepared,reg,roster,worker,parent=field_check(root)
    assert not(out/'EXECUTION_SPEC.json').exists()and not(out/'control/LEASE.json').exists()
    assert parent['deadline_epoch']-time.time()>2500
    assert parent['deadline_epoch']<=1796445712
    # Same existing total-GPU bound used by Hopper admission, not a second allocator.
    start=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
    upper=572400+66343+math.ceil(2*(time.time()-start))
    assert upper+4800<=320*3600
    old=read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')
    assert old['all_leases_closed']and old['base_requests']==195
    assert old['experience_GPU_seconds_conservative']+4800<=12*3600
    assert roster['caps']['GPU_seconds']==21600 and 4800<=21600
    assert 195+240<=2880 and 195+720<=8700
    m=entry();historical,base,template=historical_ref();m.bind_native(template)
    from scripts.pi0292.durable import OwnerLock,write as durable_write
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import close
    from scripts.sla_transfer_v14.b2_owner import check_occupancy
    from scripts.sla_transfer_v14.native_terminal_gate import OPEN
    from m38_gpu_preflight_v1 import check_gpu
    site=read(Path(worker['site_binding']['path']))
    resources=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
    import shutil
    usage=shutil.disk_usage(out);assert usage.free>82*1024**3
    with closing(OwnerLock(Path(template['mobile_world_lock']))):check_occupancy(template)
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):pass
    bundle=read(out/'WORKER_BUNDLE_CPU_ACTUAL.json')
    assert bundle['actual_native_worker_imports_pass']and bundle['scope_fields_CPU_pass']
    for name,digest in bundle['runtime_bundle_files'].items():assert sha(Path(__file__).parent/name)==digest
    write(out/'LIVE_ADMISSION_ACTUAL.json',dict(plan=reg['plan'],user_allocation=roster['actual_grant'],
        roster=reg['v95_roster'],prepared=ref(out/'PREPARED_ENTRY.json'),worker_bundle=ref(out/'WORKER_BUNDLE_CPU_ACTUAL.json'),
        original_native_CPU=ref(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json'),resources=resources,HDD_free_bytes=usage.free,
        current_stage_max_starts=2,current_stage_max_ticks=71406,current_stage_requests=240,current_stage_components=720,
        current_stage_seconds_max=4800,role_total12_first_two_included=True,remaining10_not_dispatched=True,
        conservative_original_total_GPU_seconds_before=upper,original_total_GPU_cap=320*3600,
        R4_completed_starts=3,R4_ticks=65803,R4_components=195,
        no_scientific_release_promotion=True,all_lower_control_and_physical_safety_frozen=True,
        actual_physical_safety_qualification_not_yet_claimed=True,source=ref(Path(__file__))))
    register(parent,[(out,parent),(out/'worker',worker)])
    assert sha(out/'worker/EXECUTION_SPEC.json')==prepared['worker']['sha256']
    write(out/'SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__))))
    model=None;child=None;values=[];started=[];gpu_clock=None;reason='NOT_STARTED';worker_code=None
    try:
        env=dict(os.environ,**worker['gpu_environment'])
        env['PYTHONPATH']=str(Path(__file__).parent)+os.pathsep+os.environ['V95_DEPLOY_PYTHONPATH']
        env.update(JAX_PLATFORMS='cuda',PYTHONDONTWRITEBYTECODE='1')
        env.pop('JAX_ENABLE_X64',None);env.pop('XLA_PYTHON_CLIENT_PREALLOCATE',None)
        with(out/'worker/logs/worker.log').open('xb')as stream:
            gpu_clock=time.time();model=subprocess.Popen([worker['python'],'-B',str(Path(__file__)),'--worker',str(out/'worker/EXECUTION_SPEC.json')],
                env=env,stdout=stream,stderr=subprocess.STDOUT)
        write(out/'worker/SUPERVISOR.private.json',dict(pid=model.pid,epoch=time.time()))
        until=time.monotonic()+1100
        while not(out/'worker/READY.private.json').exists():
            if model.poll()is not None:raise RuntimeError('SE_WORKER_EXIT_BEFORE_READY_NO_UNKNOWN_RETRY')
            if time.monotonic()>=until:raise RuntimeError('SE_WORKER_READY_ENDPOINT')
            time.sleep(1)
        write(out/'MODEL_READY_EVENT.json',dict(pid=model.pid,epoch=time.time(),native_starts=0))
        rows={r['id']:r for r in reg['schedule']};reason='QUALIFICATION_IN_PROGRESS'
        for index,locked in enumerate(prepared['cases']):
            assert index<2 and model.poll()is None
            if time.time()+1950>=parent['deadline_epoch']:
                reason='FINITE_WALL_INSUFFICIENT_FOR_NEXT_CARD';break
            with TemporaryDirectory(prefix='sla-v95-se-',dir='/dev/shm')as tmp:
                fence=Path(tmp)/'terminal';fence.write_bytes(OPEN);fence.chmod(0o600)
                with closing(OwnerLock(Path(template['mobile_world_lock'])))as lock:
                    check_occupancy(template)
                    p=Path(locked['spec']['path']);assert sha(p)==locked['spec']['sha256']
                    spec=dict(read(p),terminal_fence_path=str(fence))
                    validate_case(spec,reg,rows[locked['id']],base)
                    folder=out/locked['id'];register(parent,[(folder,spec)])
                    native_env=dict(os.environ,**spec['native_environment'])
                    native_env['PYTHONPATH']=str(Path(__file__).parent)+os.pathsep+native_env['PYTHONPATH']
                    with(folder/'logs/owner.log').open('xb')as stream:
                        child=subprocess.Popen([spec['python'],'-B',str(Path(__file__)),'--case',str(folder/'EXECUTION_SPEC.json'),
                            str(lock.handle.fileno())],env=native_env,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(lock.handle.fileno(),))
                    started.append(locked['id'])
                    write(folder/'NATIVE_REQUEST.json',dict(pid=child.pid,spec=ref(folder/'EXECUTION_SPEC.json'),epoch=time.time(),qualification_index=index+1))
                    code=m.finish(child,1920)
                    result_path=folder/'RESULT.private.json'
                    if not result_path.exists():
                        if not(folder/'native-01').exists():close(spec,code,reason='ENTRY_EXIT_WITHOUT_NATIVE_START')
                        raise RuntimeError('SE_NATIVE_RESULT_MISSING_EFFECTS_UNKNOWN:'+locked['id'])
                    result=read(result_path);detail=result.get('detail')or{}
                    assert result['actual_native_integrations']<=35703 and result['model_generations']<=120
                    assert read(folder/'control/LEASE.json')['status']=='CLOSED'
                    safe=bool(not result['unsafe']and not result['technical_failure']and result['shutdown_clean']
                              and not result['physics_stops']and not result['mobile_safety_stop'])
                    atoms=int((result.get('metrics')or{}).get('task_atoms',0))
                    record=dict(id=locked['id'],result=ref(result_path),spec=ref(folder/'EXECUTION_SPEC.json'),
                        code=code,native_ticks=result['actual_native_integrations'],model_requests=result['model_generations'],
                        unsafe=result['unsafe'],technical_failure=result['technical_failure'],shutdown_clean=result['shutdown_clean'],
                        task_success=detail.get('task_success',False),terminal_reason=detail.get('terminal_reason'),
                        actual_task_atoms=atoms,clean_safe_native_terminal=safe,behavior='F7_B250_TRAIN_ONLY_DIAGNOSTIC',
                        old_A_FAST_A_GATE_not_promoted=True)
                    values.append(record);durable_write(out/'QUALIFICATION_PROGRESS.json',values)
                    print('SE_NATIVE_TERMINAL',locked['id'],json.dumps(record),flush=True)
                    if not safe:
                        reason='PHYSICAL_STOP_OR_TECHNICAL_FAILURE_REMAINDER_BLOCKED';break
                    if atoms==0:
                        reason='IMMEDIATE_CLEAN_POLICY_REFUSAL_NO_CONSUMED_ACTION_QUALIFICATION_NOT_ESTABLISHED';break
                    # Native trace and command ACK integrity are checked by the unchanged runner.
                    # Require their actual readout before the second qualification is admitted.
                    audit=result['trace_audit'];metrics=result['metrics']
                    actual_guard=bool(audit['status']=='RECORDED_TRACE_CHECKS_PASS'and not audit['errors']and not audit['missing']
                        and audit['writer']['dropped']==0 and audit['applied_mixed_versions']==0 and audit['unmatched_apply_versions']==0
                        and metrics['task_atoms']==metrics['exact_solver_target_confirmed_atoms']==metrics['arm_request_atoms']==metrics['base_command_atoms']
                        and metrics['all_sampled_contacts_valid'])
                    write(folder/'QUALIFICATION_ACTUAL.json',dict(safe_consumed_qualification=actual_guard,actual_task_atoms=atoms,
                        task_success_required=False,original_A_FAST_A_GATE_not_claimed=True,result=ref(result_path),
                        contact_physics_thresholds_unchanged=True,source=ref(Path(__file__))))
                    if not actual_guard:
                        reason='ACTUAL_ACK_TRACE_OR_SAFETY_QUALIFICATION_FAILED';break
        else:
            reason='TWO_SAFE_CONSUMED_QUALIFICATIONS_COMPLETE_REMAINING10_REQUIRES_NEXT_DECISION'
    except BaseException:
        reason='TECHNICAL_EXCEPTION_NO_UNKNOWN_RETRY'
        write(out/'FAILURE.json',dict(traceback=traceback.format_exc(),started=started,completed_results=len(values),remaining_not_started=True))
        raise
    finally:
        if child is not None and child.poll()is None:
            child.send_signal(signal.SIGINT);m.finish(child,90)
        if model is not None:
            write(out/'worker/ipc/FINISH.json',dict(epoch=time.time()))
            worker_code=m.finish(model,90)
            wlease=out/'worker/control/LEASE.json'
            if read(wlease)['status']=='ACTIVE':
                assert model.poll()is not None
                write(out/'WORKER_EXIT_RECONCILIATION.json',dict(known_recorded_pid=model.pid,actual_exit=worker_code,
                    worker_code_exited_without_own_close=True,component_ledger_exists=(out/'COMPONENT_CALLS.jsonl').exists(),
                    no_fake_success_or_replay=True,epoch=time.time()))
                close(worker,worker_code,reason='OWN_RECORDED_WORKER_PROCESS_TERMINAL_RECONCILED')
        calls=[]
        if(out/'COMPONENT_CALLS.jsonl').exists():calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        counts={k:sum(x['kind']==k for x in calls)for k in ['START','COMPLETE']}
        write(out/'STAGE_CLOSE_ACTUAL.json',dict(status='SE_FIRST_TWO_STAGE_TERMINAL',reason=reason,started_cards=started,
            results=values,known_native_ticks=sum(x['native_ticks']for x in values),unknown_native_results=len(started)-len(values),
            component_counts=counts,model_process_seconds=0 if gpu_clock is None else time.time()-gpu_clock,
            prior_noise_GPU_seconds=read(root/'V95/SE_NATIVE_01/CUDA_NOISE.json')['measured_GPU_seconds'],
            worker_exit=worker_code,remaining10_not_started=True,no_automatic_native_release_or_training=True,
            source=ref(Path(__file__))))
        close(parent,0 if reason.startswith('TWO_SAFE')else 1,stage_reason=reason)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?');p.add_argument('--worker',type=Path)
    p.add_argument('--case',type=Path);p.add_argument('fd',type=int,nargs='?');a=p.parse_args()
    if a.worker:raise SystemExit(worker_main(a.worker))
    elif a.case:raise SystemExit(case_main(a.case,a.fd if a.fd is not None else int(str(a.root))))
    else:run(a.root)
