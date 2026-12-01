"""Bind the existing D0 finite dispatcher to two explicitly allocated F1 cards."""
import argparse
from contextlib import closing
import hashlib
import inspect
import math
import os
from pathlib import Path
import shutil
import time
import v914_run as original
from v914_f1_native import entry,role,validate
from v94_r4_experience_prepare import read,ref,write


def bound_run(stage='F1_ONLY_TECH02'):
    assert stage=='F1_ONLY_TECH02'or(stage.startswith('F1_ONLY_TECH02_RESOURCE_')and'/'not in stage and'..'not in stage)
    source=inspect.getsource(original.run)
    changes=[("root/'V914/D0_03'","root/'V914/"+stage+"'"),
        ('upper+15600','upper+5000'),("time()>5000","time()>4000"),
        ('reserved_this_stage_GPU_seconds=15600','reserved_this_stage_GPU_seconds=5000'),
        ('physics_start_cap=8,tick_cap=285624','physics_start_cap=2,tick_cap=71406'),
        ("+35703<=285624","+35703<=71406"),
        ('upper=572400+70843+900+', 'upper=572400+70843+21600+')]
    for before,after in changes:
        assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after)
    def terminal(card,*args):
        result=original.terminal(card,*args);result['scientific_condition']=card['scientific_condition'];return result
    ns=dict(original.__dict__);ns.update(__file__=__file__,entry=entry,role=role,validate_case=validate,terminal=terminal)
    exec(compile(source,'<existing-V914-dispatcher-approved-two-card-binding>','exec'),ns)
    return ns['run'],source


def run(root,stage='F1_ONLY_TECH02'):
    fn,source=bound_run(stage);out=root/'V914'/stage
    write(out/'EXISTING_DISPATCHER_BINDING_ACTUAL.json',dict(original_dispatcher=ref(Path(inspect.getsourcefile(original.run))),
        adapter=ref(Path(__file__)),bound_source_SHA256=hashlib.sha256(source.encode()).hexdigest(),
        no_second_dispatcher=True,same_owner_Journal_WorldLock=True,actual_cards=2,physical_and_neural_contracts_unchanged=True))
    fn(root)


def wait_then_run(root):
    """One finite stage's readiness wait, within the same existing dispatcher."""
    from scripts.pi0292.durable import OwnerLock,write as update
    from m38_gpu_preflight_v1 import check_gpu
    from v914_resource_rebind import fresh
    prepared_out=root/'V914/F1_ONLY_TECH02';out=root/'V914/F1_ONLY_TECH02_WAIT02'
    worker=read(prepared_out/'WORKER_PREPARED.json');site=read(Path(worker['site_binding']['path']))
    assert os.getuid()==2009
    assert read(prepared_out/'ZERO_EFFECT_DEPENDENCY_REPAIR_CLOSE_ACTUAL.json')['process_terminal_verified']
    assert read(out/'NATIVE_RUNTIME_IMPORT_ACTUAL.json')['passed']
    assert ref(prepared_out/'WORKER_PREPARED.json')==read(prepared_out/'PREPARED_ENTRY.json')['worker']
    # Retain the original conservative two-GPU elapsed-time upper ledger.
    # Waiting does not reserve GPU time, but cannot outlive that ledger either.
    import datetime
    origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
    # The complete authorized night pool upper bound covers later legal Hopper
    # work. It is not reported as a new PBS reservation or actual GPU usage.
    until=min(1796445712-5600,origin+(320*3600-572400-70843-21600-5000)/2-60)
    with closing(OwnerLock(prepared_out/'PENDING_ACTIVATION.lock')):
        assert not(out/'RESOURCE_WAIT_TERMINAL.json').exists()and not(prepared_out/'EXECUTION_SPEC.json').exists()
        write(out/'RESOURCE_WAIT_SUPERVISOR.private.json',dict(pid=os.getpid(),epoch=time.time(),source=ref(Path(__file__)),
            original_owner='EXISTING_LOCAL_PC',single_approved_stage_only=True,no_queue_or_new_scheduler=True,
            global_wait_deadline_epoch=until,poll_seconds=600,no_GPU_or_World_lease_while_waiting=True,
            conservative_night_pool_upper_s=21600,actual_prior_night_reserved_s=900,
            prepared_original_capsule=ref(prepared_out/'PREPARED_ENTRY.json'),
            known_zero_effect_predecessor=ref(prepared_out/'ZERO_EFFECT_DEPENDENCY_REPAIR_CLOSE_ACTUAL.json')))
        status='WAITING';attempt=0;actual=None
        try:
            while time.time()<until:
                attempt+=1;ready=False;error=None;resource=None
                try:
                    resource=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)
                    resource['HDD_free_bytes']=shutil.disk_usage(out).free
                    ready=resource['HDD_free_bytes']>82*1024**3
                    if not ready:error='ORIGINAL_HDD_HEADROOM_REQUIRED'
                except ValueError as e:
                    if str(e)!='Original resource headroom is unavailable':raise
                    error=str(e)
                update(out/'RESOURCE_WAIT_LAST_ACTUAL.json',dict(epoch=time.time(),check=attempt,ready=ready,
                    resource=resource,error=error,physics_ticks=0,model_calls=0,status='WAITING_ORIGINAL_RESOURCE_GATE'if not ready else'RESOURCE_READY',
                    conservative_GPU_seconds_upper=572400+70843+21600+math.ceil(2*(time.time()-origin)),
                    source=ref(Path(__file__))))
                if ready:
                    # Build a fresh immutable window after waiting. No prior
                    # prepared capsule can be adopted if execution has begun.
                    name='F1_ONLY_TECH02_RESOURCE_QUALIFIED_'+f'{attempt:03d}'
                    actual=fresh(root,prepared_out,name,Path(__file__),complete_site=True)
                    write(out/'ACTUAL_EXECUTION_ROOT.json',dict(path=str(actual),prepared=ref(actual/'PREPARED_ENTRY.json'),epoch=time.time()))
                    run(root,name);status='FINITE_STAGE_RETURNED';return
                wake=min(time.time()+600,until)
                while time.time()<wake:time.sleep(min(30,wake-time.time()))
            status='ORIGINAL_DEADLINE_RESOURCE_NOT_ADMITTED'
        except BaseException:
            status='EXCEPTION_RECONCILE_NO_AUTOMATIC_REPLAY';raise
        finally:
            write(out/'RESOURCE_WAIT_TERMINAL.json',dict(status=status,checks=attempt,actual_execution_root=str(actual)if actual else None,
                epoch=time.time(),no_next_stage_launched=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,nargs='?');p.add_argument('--worker',type=Path);p.add_argument('--case',type=Path);p.add_argument('--fd',type=int);p.add_argument('--preflight',action='store_true');p.add_argument('--wait-resources',action='store_true');a=p.parse_args()
    if a.worker:raise SystemExit(entry().worker_main(a.worker))
    if a.case:raise SystemExit(entry().case_main(a.case,a.fd,preflight=a.preflight))
    (wait_then_run if a.wait_resources else run)(a.root)
