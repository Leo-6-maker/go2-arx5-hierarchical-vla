"""Finite V96 sequence using the existing native owner, registration and locks."""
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
from v96_native_entry import PLAN,entry,role,validate_case


def worker_main(path):return entry().worker_main(path)
def case_main(path,fd):return entry().case_main(path,fd)


def native_environment(spec,code_directory,root):
    env=dict(os.environ,**spec['native_environment'])
    # Match the real native-interpreter CPU preflight, including reused helpers.
    env['PYTHONPATH']=os.pathsep.join([str(code_directory),str(root/'V95/CODE_SE_RUNTIME_01'),
                                     str(root/'V95/CODE_CPU_02'),env['PYTHONPATH']])
    return env


def terminal_record(card,result_path,spec_path,code):
    result=read(result_path);detail=result.get('detail')or{};metrics=result.get('metrics')or{}
    assert result['actual_native_integrations']<=35703 and result['model_generations']<=120
    safe=bool(not result['unsafe']and not result['technical_failure']and result['shutdown_clean']
              and not result['physics_stops']and not result['mobile_safety_stop'])
    audit=result.get('trace_audit')or{}
    integrity=bool(audit.get('status')=='RECORDED_TRACE_CHECKS_PASS'and not audit.get('errors')and not audit.get('missing')
        and (audit.get('writer')or{}).get('dropped')==0 and audit.get('applied_mixed_versions')==0
        and audit.get('unmatched_apply_versions')==0 and metrics.get('task_atoms',-1)==metrics.get('exact_solver_target_confirmed_atoms')
        ==metrics.get('arm_request_atoms')==metrics.get('base_command_atoms')and metrics.get('all_sampled_contacts_valid'))
    success=bool(detail.get('task_success',False));reason=detail.get('terminal_reason')
    known=safe and (success or reason in ['FIXED_TASK_BUDGET_EXHAUSTED','ORIGINAL_FULL_H40_POLICY_REJECTED',
                                        'G7_ACTUAL_PREVIOUS_COMMAND_SPEED_REJECTED'])
    return dict(id=card['id'],phase=card['phase'],critic_role=card['critic_role'],scene_name=card['scene_name'],
        scene_SHA256=card['source_scene']['sha256'],result=ref(result_path),spec=ref(spec_path),code=code,
        native_ticks=result['actual_native_integrations'],model_requests=result['model_generations'],
        unsafe=result['unsafe'],technical_failure=result['technical_failure'],shutdown_clean=result['shutdown_clean'],
        physics_stops=result['physics_stops'],mobile_safety_stop=result['mobile_safety_stop'],
        clean_safe_terminal=safe,actual_ACK_trace_integrity=integrity,task_atoms=int(metrics.get('task_atoms',0)),
        task_success=success,terminal_reason=reason,known_safe_task_terminal=known,
        value_episode_class_eligible=bool(known and integrity and metrics.get('task_atoms',0)>0),
        actual_original_A_FAST_A_GATE_not_promoted=True,behavior='F7_B250_TRAIN_ONLY_DIAGNOSTIC')


def support(values):
    return {role:{outcome:sum(x['critic_role']==role and x['value_episode_class_eligible']and
                             x['task_success']==(outcome=='SUCCESS')for x in values)
                  for outcome in ['SUCCESS','FAILURE']}for role in ['TRAIN','HELDOUT']}


def run(root):
    assert os.getuid()==2009
    out=root/'V96/ENTRY_02';prepared=read(out/'PREPARED_ENTRY.json');reg=read(out/'COMPARISON.json');roster=role(reg)
    assert not(out/'EXECUTION_SPEC.json').exists()and not(out/'control/LEASE.json').exists()
    assert read(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json')['status']=='V96_16_ORIGINAL_NATIVE_CPU_ENTRY_PASS_NOT_PHYSICS'
    proof=read(out/'WORKER_BUNDLE_CPU_ACTUAL.json');risk=read(out/'RISK_REVIEW_ACTUAL.json')
    assert proof['actual_worker_imports_and_scope_CPU_pass']and proof['prediction_AST_identical_to_archive_only_V95']
    assert risk['original_Teacher_feasibility_and_frozen_entry_review_pass']and risk['G00_quarantine_not_cleared']
    for name,digest in proof['runtime_files'].items():assert sha(Path(__file__).parent/name)==digest
    for r in [prepared['parent'],prepared['worker']]+[c['spec']for c in prepared['cases']]:assert sha(Path(r['path']))==r['sha256']
    worker=read(Path(prepared['worker']['path']));parent=read(Path(prepared['parent']['path']))
    assert parent['deadline_epoch']-time.time()>2500 and parent['deadline_epoch']<=1796445712
    prior=read(root/'V95/SE_RECAP_READINESS_ACTUAL.json')
    technical=read(root/'V96/ENTRY01_ZERO_NATIVE_RECONCILED_ACTUAL.json')
    assert technical['actual_native_World_starts']==technical['neural_component_START']==0
    assert technical['all_three_actual_leases_closed']and technical['old_supervisor_and_worker_and_child_PID_absent']
    old_GPU_seconds=technical['charged_V96_GPU_seconds']
    assert prior['experience_starts']==5 and prior['experience_ticks']==110600 and prior['experience_components']==597
    assert prior['experience_starts']+16<=24 and prior['experience_ticks']+571248<=856872
    assert prior['experience_base_requests']+1920<=2880 and prior['experience_components']+5760<=8700
    noise=read(root/'V96/CUDA_NOISE.json');assert noise['old329_consumed_overlap']==0
    assert prior['experience_GPU_seconds']+old_GPU_seconds+worker['max_walltime_s']<=43200
    assert old_GPU_seconds+worker['max_walltime_s']<=18000
    origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
    conservative_global=572400+66343+math.ceil(2*(time.time()-origin))
    assert conservative_global+18000<=320*3600
    m=entry();historical,base,template=historical_ref();m.bind_native(template)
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
    write(out/'LIVE_ADMISSION_ACTUAL.json',dict(plan=PLAN,actual_grant=roster['actual_grant'],roster=reg['v96_roster'],
        prepared=ref(out/'PREPARED_ENTRY.json'),worker_proof=ref(out/'WORKER_BUNDLE_CPU_ACTUAL.json'),
        risk_review=ref(out/'RISK_REVIEW_ACTUAL.json'),resources=resources,HDD_free_bytes=disk.free,
        conservative_global_GPU_seconds_before=conservative_global,original_global_GPU_seconds_cap=320*3600,
        old_experience_actual=prior,source=ref(Path(__file__)),no_release_promotion=True))
    register(parent,[(out,parent),(out/'worker',worker)])
    assert sha(out/'worker/EXECUTION_SPEC.json')==prepared['worker']['sha256']
    write(out/'SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__))))
    model=None;child=None;values=[];started=[];gpu_clock=None;reason='NOT_STARTED';worker_code=None
    phase_times={};phase_current=None;phase_start=None
    try:
        env=dict(os.environ,**worker['gpu_environment'])
        env['PYTHONPATH']=str(Path(__file__).parent)+os.pathsep+os.environ['V96_DEPLOY_PYTHONPATH']
        env.update(JAX_PLATFORMS='cuda',PYTHONDONTWRITEBYTECODE='1')
        env.pop('JAX_ENABLE_X64',None);env.pop('XLA_PYTHON_CLIENT_PREALLOCATE',None)
        with(out/'worker/logs/worker.log').open('xb')as stream:
            gpu_clock=time.time();model=subprocess.Popen([worker['python'],'-B',str(Path(__file__)),'--worker',str(out/'worker/EXECUTION_SPEC.json')],
                env=env,stdout=stream,stderr=subprocess.STDOUT)
        write(out/'worker/SUPERVISOR.private.json',dict(pid=model.pid,epoch=time.time()))
        until=time.monotonic()+1100
        while not(out/'worker/READY.private.json').exists():
            if model.poll()is not None:raise RuntimeError('V96_WORKER_EXIT_BEFORE_READY_NO_UNKNOWN_RETRY')
            if time.monotonic()>=until:raise RuntimeError('V96_WORKER_READY_ENDPOINT')
            time.sleep(1)
        write(out/'MODEL_READY_EVENT.json',dict(pid=model.pid,epoch=time.time(),native_starts=0))
        cards={c['id']:c for c in roster['cards']};schedule={c['id']:c for c in reg['schedule']}
        phases={p['id']:p for p in roster['phases']};reason='GUARDED_SEQUENCE_IN_PROGRESS'
        for locked in prepared['cases']:
            card=cards[locked['id']];phase=card['phase'];assert model.poll()is None
            assert int(card['id'][-2:])not in[3,14,18]and card['scene_name']!='CHV1-TRAIN-F2-G00'
            if phase!=phase_current:
                now=time.time()
                if phase_current is not None:
                    phase_times[phase_current]=now-phase_start
                    assert phase_times[phase_current]<=phases[phase_current]['max_GPU_seconds']
                if phase=='PILOT_F2_NEW_SCENE':
                    assert len(values)==2 and all(v['clean_safe_terminal']and v['actual_ACK_trace_integrity']and v['task_atoms']>0 for v in values)
                if phase=='S1_REMAINDER':
                    assert len(values)==3 and values[-1]['phase']=='PILOT_F2_NEW_SCENE'and values[-1]['task_atoms']>0
                if phase=='S2_TRAIN':
                    s=support(values)
                    if s['HELDOUT']['SUCCESS']<2 or s['HELDOUT']['FAILURE']<2:
                        reason='HELDOUT_CLASS_GATE_NOT_MET_NO_ALL_TRAIN_S2';break
                    # Only F7-compatible episodes could satisfy the policy gate;
                    # this is an upper bound, never admission of unverified labels.
                    remaining=sum(c['phase']=='S2_TRAIN'for c in roster['cards'])
                    possible=sum(max(0,6-(1+s['TRAIN'][k]))for k in ['SUCCESS','FAILURE'])<=remaining
                    if not possible:
                        reason='OWN_POLICY_TRAIN_CLASS_CAPACITY_IMPOSSIBLE_NO_S2';break
                phase_current=phase;phase_start=gpu_clock-old_GPU_seconds if phase=='PILOT_F1'else now
            # The existing case lease and finish() enforce the shorter wall
            # allocation. Physics dt/TTL/H40/P10 remain the original values.
            case_deadline=min(parent['deadline_epoch'],gpu_clock+18000-old_GPU_seconds,
                              phase_start+phases[phase]['max_GPU_seconds'])-240
            if case_deadline-time.time()<240:
                reason='PHASE_OR_TOTAL_WALL_ALLOCATION_INSUFFICIENT_FOR_NEXT_CARD';break
            with TemporaryDirectory(prefix='sla-v96-data-',dir='/dev/shm')as tmp:
                fence=Path(tmp)/'terminal';fence.write_bytes(OPEN);fence.chmod(0o600)
                with closing(OwnerLock(Path(template['mobile_world_lock'])))as lock:
                    check_occupancy(template)
                    p=Path(locked['spec']['path']);assert sha(p)==locked['spec']['sha256']
                    spec=dict(read(p),terminal_fence_path=str(fence),deadline_epoch=case_deadline,
                              allocation_deadline_epoch=case_deadline+120)
                    validate_case(spec,reg,schedule[card['id']],base)
                    folder=out/card['id'];register(parent,[(folder,spec)])
                    native_env=native_environment(spec,Path(__file__).parent,root)
                    with(folder/'logs/owner.log').open('xb')as stream:
                        child=subprocess.Popen([spec['python'],'-B',str(Path(__file__)),'--case',str(folder/'EXECUTION_SPEC.json'),
                            str(lock.handle.fileno())],env=native_env,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(lock.handle.fileno(),))
                    started.append(card['id'])
                    write(folder/'NATIVE_REQUEST.json',dict(pid=child.pid,spec=ref(folder/'EXECUTION_SPEC.json'),epoch=time.time(),phase=phase))
                    code=m.finish(child,min(1920,max(1,case_deadline-time.time())))
                    result_path=folder/'RESULT.private.json'
                    if not result_path.exists():
                        if not(folder/'native-01').exists():close(spec,code,reason='ENTRY_EXIT_WITHOUT_NATIVE_START')
                        raise RuntimeError('V96_NATIVE_RESULT_MISSING_EFFECTS_UNKNOWN:'+card['id'])
                    assert read(folder/'control/LEASE.json')['status']=='CLOSED'
                    record=terminal_record(card,result_path,folder/'EXECUTION_SPEC.json',code)
                    values.append(record);durable_write(out/'PROGRESS_ACTUAL.json',values)
                    print('V96_NATIVE_TERMINAL',json.dumps(record),flush=True)
                    if not record['clean_safe_terminal']:
                        reason='ANY_PHYSICAL_STOP_OR_TECHNICAL_OR_UNKNOWN_ALL_REMAINDER_PAUSED';break
                    if not record['actual_ACK_trace_integrity']or not record['known_safe_task_terminal']:
                        reason='ACK_TRACE_OR_TERMINAL_EVIDENCE_UNQUALIFIED_ALL_REMAINDER_PAUSED';break
                    if phase in ['PILOT_F1','PILOT_F2_NEW_SCENE']and record['task_atoms']==0:
                        reason='PILOT_REQUIRES_SAFE_NONZERO_CONSUMPTION_NOT_ESTABLISHED';break
                    write(folder/'GUARDED_QUALIFICATION_ACTUAL.json',dict(safe_consumed_qualification=record['task_atoms']>0,
                        task_success_required=False,no_A_FAST_A_GATE_promotion=True,result=ref(result_path),source=ref(Path(__file__))))
                    if phase=='S1_REMAINDER':
                        s=support(values);remaining=sum(c['critic_role']=='HELDOUT'and c['id']not in started for c in roster['cards'])
                        if any(s['HELDOUT'][k]+remaining<2 for k in ['SUCCESS','FAILURE']):
                            reason='REMAINING_HELDOUT_CLASS_CAPACITY_IMPOSSIBLE';break
        else:reason='ALL_SIXTEEN_CONDITIONAL_CARDS_TERMINAL_NO_RELEASE_PROMOTION'
    except BaseException:
        reason='TECHNICAL_EXCEPTION_NO_UNKNOWN_RETRY'
        write(out/'FAILURE.json',dict(traceback=traceback.format_exc(),started=started,completed_results=len(values),remaining_not_started=True))
        raise
    finally:
        if child is not None and child.poll()is None:
            child.send_signal(signal.SIGINT);m.finish(child,90)
        if model is not None:
            write(out/'worker/ipc/FINISH.json',dict(epoch=time.time()));worker_code=m.finish(model,90)
            if read(out/'worker/control/LEASE.json')['status']=='ACTIVE':
                assert model.poll()is not None
                write(out/'WORKER_EXIT_RECONCILIATION.json',dict(known_recorded_pid=model.pid,actual_exit=worker_code,
                    no_fake_success_or_replay=True,epoch=time.time()))
                close(worker,worker_code,reason='OWN_RECORDED_WORKER_PROCESS_TERMINAL_RECONCILED')
        if phase_current is not None:phase_times[phase_current]=time.time()-phase_start
        calls=[]
        if(out/'COMPONENT_CALLS.jsonl').exists():calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        counts={k:sum(x['kind']==k for x in calls)for k in ['START','COMPLETE']}
        write(out/'STAGE_CLOSE_ACTUAL.json',dict(status='V96_DATA16_FINITE_ROLE_TERMINAL',reason=reason,started_cards=started,results=values,
            known_native_ticks=sum(x['native_ticks']for x in values),unknown_native_results=len(started)-len(values),
            component_counts=counts,model_process_seconds=0 if gpu_clock is None else time.time()-gpu_clock,
            noise_GPU_seconds=noise['measured_GPU_seconds'],previous_V96_technical_GPU_seconds=old_GPU_seconds,
            noise_GPU_already_in_previous_V96_charge_do_not_add_twice=True,
            phase_process_seconds=phase_times,worker_exit=worker_code,
            quarantine_not_dispatched=True,value_class_counts=support(values),no_auto_training_or_release=True,source=ref(Path(__file__))))
        close(parent,0 if reason.startswith('ALL_SIXTEEN')else 1,stage_reason=reason)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?');p.add_argument('--worker',type=Path)
    p.add_argument('--case',type=Path);p.add_argument('fd',type=int,nargs='?');a=p.parse_args()
    if a.worker:raise SystemExit(worker_main(a.worker))
    elif a.case:raise SystemExit(case_main(a.case,a.fd if a.fd is not None else int(str(a.root))))
    else:run(a.root)
