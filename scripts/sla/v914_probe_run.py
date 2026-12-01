"""Four finite D1 Worlds on existing owner/Journal; no GPU inference service."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback
from v94_r4_experience_prepare import read,ref,write,sha
from v94_r4_experience_entry_repair import historical_ref
from v914_probe_entry import entry,validate


def run(root,stage='V914/D1_D3_01'):
    assert stage in('V914/D1_D3_01','V914/D3_F2_REPLICATION_01')
    out=root/stage;prepared=read(out/'PREPARED_ENTRY.json');assert read(out/'PORT_CPU_ACTUAL.json')['passed']
    assert prepared['CPU_membership_passed']and not(out/'EXECUTION_SPEC.json').exists()
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from scripts.pi0292.durable import OwnerLock,write as update
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import close
    from scripts.sla_transfer_v14.b2_owner import check_occupancy
    from scripts.sla_transfer_v14.native_terminal_gate import OPEN
    assert os.getuid()==2009 and time.time()+7800<1796445712
    with closing(OwnerLock(Path(template['mobile_world_lock']))):check_occupancy(template)
    available=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
    assert available>=36*1024**3 and shutil.disk_usage(out).free>82*1024**3
    parent=read(Path(prepared['parent']['path']));assert parent['deadline_epoch']-time.time()>6000
    write(out/'LIVE_ADMISSION_ACTUAL.json',dict(MemAvailable=available,HDD_free=shutil.disk_usage(out).free,
        same_owner_WorldLock=True,zero_neural_service=True,new_starts_cap=len(prepared['cases']),new_tick_cap=6203*len(prepared['cases']),
        source=ref(Path(__file__)),fresh_initialization_only=True,epoch=time.time()))
    register(parent,[(out,parent)]);write(out/'SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__))))
    records=[];started=[];child=None;reason='D1_RUNNING';reg=read(out/'COMPARISON.json');schedule={x['id']:x for x in reg['schedule']}
    try:
        for row in prepared['cases']:
            folder=out/row['id'];sp=Path(row['spec']['path']);assert sha(sp)==row['spec']['sha256']
            with TemporaryDirectory(prefix='sla-v914-d1-',dir='/dev/shm')as private:
                fence=Path(private)/'terminal';fence.write_bytes(OPEN);fence.chmod(0o600)
                with closing(OwnerLock(Path(template['mobile_world_lock'])))as lock:
                    check_occupancy(template);deadline=min(parent['deadline_epoch']-120,time.time()+1800)
                    assert deadline-time.time()>300
                    spec=dict(read(sp),terminal_fence_path=str(fence),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120)
                    validate(spec,reg,schedule[row['id']],base);register(parent,[(folder,spec)])
                    env=dict(os.environ,**spec['native_environment']);env['PYTHONPATH']=os.environ['V914_D1_DEPLOY_PYTHONPATH']+':'+spec['native_environment']['PYTHONPATH']
                    with(folder/'logs/owner.log').open('xb')as log:
                        child=subprocess.Popen([spec['python'],'-Bu',str(Path(__file__)),'--case',str(folder/'EXECUTION_SPEC.json'),'--fd',str(lock.handle.fileno())],
                            env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.handle.fileno(),))
                    started.append(row['id']);write(folder/'NATIVE_REQUEST.json',dict(pid=child.pid,epoch=time.time(),spec=ref(folder/'EXECUTION_SPEC.json')))
                    code=m.finish(child,max(1,deadline-time.time()+60));result=read(folder/'RESULT.private.json')
                    assert read(folder/'control/LEASE.json')['status']=='CLOSED'and result['actual_native_integrations']<=6203
                    assert result['model_generations']==0
                    metrics=result.get('metrics')or{};trace=result.get('trace_audit')or{}
                    passed=bool(code==0 and result['completed']and not result['unsafe']and not result['technical_failure']and result['shutdown_clean']
                        and trace.get('status')=='RECORDED_TRACE_CHECKS_PASS'and not trace.get('missing')and not trace.get('errors')
                        and metrics.get('task_atoms')==metrics.get('exact_solver_target_confirmed_atoms')==metrics.get('arm_request_atoms')==metrics.get('base_command_atoms')==20
                        and metrics.get('all_sampled_contacts_valid'))
                    r=dict(id=row['id'],result=ref(folder/'RESULT.private.json'),code=code,passed=passed,
                        actual_ticks=result['actual_native_integrations'],unsafe=result['unsafe'],technical_failure=result['technical_failure'],
                        no_model_calls=True,not_task_success=True,detail=result['detail'])
                    records.append(r);update(out/'PROGRESS_ACTUAL.json',records);print('V914_D1_PROBE_TERMINAL',row['id'],passed,flush=True)
                    if not passed:reason='PROBE_NOT_PASSED_NO_OTHER_WORLD';break
        else:reason='ALL_REGISTERED_FIXED_PROBES_TERMINAL'
    except BaseException:
        reason='TECHNICAL_EXCEPTION_RECONCILE_NO_REPLAY';write(out/'FAILURE.json',dict(traceback=traceback.format_exc(),started=started));raise
    finally:
        if child is not None and child.poll()is None:child.send_signal(signal.SIGINT);m.finish(child,90)
        write(out/'STAGE_CLOSE_ACTUAL.json',dict(reason=reason,started=started,results=records,
            known_ticks=sum(r['actual_ticks']for r in records),unknown_results=len(started)-len(records),
            unstarted=[r['id']for r in prepared['cases']if r['id']not in started],source=ref(Path(__file__))))
        close(parent,0 if reason=='ALL_REGISTERED_FIXED_PROBES_TERMINAL'else 1,stage_reason=reason)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,nargs='?');p.add_argument('--stage',default='V914/D1_D3_01');p.add_argument('--case',type=Path);p.add_argument('--fd',type=int);a=p.parse_args()
    if a.case:raise SystemExit(entry().case_main(a.case,a.fd))
    run(a.root,a.stage)
