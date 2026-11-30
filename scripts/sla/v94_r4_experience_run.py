"""Run one fixed V94 diagnostic round through the existing owner/registry/native executor."""
import argparse
from contextlib import closing
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from v94_r4_experience_prepare import read, ref, sha, write
from v94_r4_experience_native import validate_registration, ROUND_WALL, TEMPLATE_CASE
from v94_r4_experience_entry_repair import entry_repaired, role_guard, historical_ref


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(dict(epoch=time.time(), **row))+'\n')
        f.flush()
        os.fsync(f.fileno())


def case_main(path, fd):
    return entry_repaired().case_main(path, fd)


def worker_main(path):
    """Observe existing Provider calls, without changing its inputs, inference or decoder."""
    m = entry_repaired()
    spec = read(path)
    m.bind_imports(spec)
    from scripts.sla import hopper_reference
    original = hopper_reference.provider_from_manifest
    ledger = Path(spec['campaign_root'])/'COMPONENT_CALLS.jsonl'
    calls = 0
    def observed_factory(*args, **kwargs):
        model = original(*args, **kwargs)
        predict = model.predict
        def observed(*a, **kw):
            nonlocal calls
            assert calls < 1440 and time.time() < spec['deadline_epoch']
            calls += 1
            append(ledger, dict(kind='START', component='BASE_R4', request=calls, noise_id=int(kw['noise_id'])))
            result = predict(*a, **kw)
            import numpy as np
            value = np.asarray(result['physical_H40'])
            append(ledger, dict(kind='COMPLETE', component='BASE_R4', request=calls,
                               physical_H40_SHA256=hashlib.sha256(value.tobytes()).hexdigest()))
            return result
        model.predict = observed
        return model
    hopper_reference.provider_from_manifest = observed_factory
    try:
        return m.worker_main(path)
    finally:
        hopper_reference.provider_from_manifest = original


def run(root, round_index, technical_successor=0):
    assert os.getuid() == 2009 and round_index == 1  # Round2 requires its own sealed entry and accounting.
    out = root/(f'V93/REC_R4_ROUND{round_index:02d}'+(f'_TECH{technical_successor:02d}' if technical_successor else ''))
    if technical_successor:
        previous = root/(f'V93/REC_R4_ROUND{round_index:02d}'+('_TECH01' if technical_successor == 2 else ''))
        closed = read(previous/'ROUND_CLOSE.private.json')
        assert closed['started_cards'] == closed['ticks'] == 0
        assert read(previous/'control/LEASE.json')['status'] == read(previous/'worker/control/LEASE.json')['status'] == 'CLOSED'
        assert not (previous/'COMPONENT_CALLS.jsonl').exists()
        if technical_successor == 1:
            assert 'FINITE_ALLOCATED_WINDOW_AND_SAVE_EXIT_REQUIRED' in read(previous/'worker/RESULT.private.json')['failure']
        else:
            assert technical_successor == 2
            assert "ModuleNotFoundError: No module named 'v94_r4_experience_prepare'" in (previous/'worker/logs/worker.log').read_text()
    prepared = read(out/'PREPARED_ENTRY_REPAIR.json')
    proof = read(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json')
    assert proof['status'] == 'ORIGINAL_NATIVE_ENTRY_AND_R4_STOP_IDENTITY12_CPU_PASS'
    assert len(proof['cases']) == 12 and proof['model_calls'] == proof['physics_ticks'] == 0
    assert proof['correction'] == prepared['repair_source']
    reg = read(out/'COMPARISON.json')
    validate_registration(reg)
    assert not (out/'EXECUTION_SPEC.json').exists() and not (out/'control/LEASE.json').exists()
    parent = read(Path(prepared['parent']['path']))
    worker = read(Path(prepared['worker']['path']))
    assert sha(Path(prepared['parent']['path'])) == prepared['parent']['sha256']
    assert sha(Path(prepared['worker']['path'])) == prepared['worker']['sha256']
    assert parent['deadline_epoch'] <= worker['deadline_epoch'] and parent['deadline_epoch']-time.time() > 2400
    # Same conservative accounting formula as current PBS admission. All18 actual accepted jobs terminal.
    old_start = datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
    upper = 572400+64543+math.ceil(2*(time.time()-old_start))
    assert upper+12*3600 <= 320*3600
    m = entry_repaired()
    historical, base, template = historical_ref()
    m.bind_native(template)
    from scripts.pi0292.durable import OwnerLock, write as durable_write
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from scripts.sla_transfer_v14.b2_owner import check_occupancy
    from scripts.sla_transfer_v14.native_terminal_gate import OPEN
    from m38_gpu_preflight_v1 import check_gpu
    parent_path = out/'EXECUTION_SPEC.json'
    site = read(Path(worker['site_binding']['path']))
    resources = check_gpu(worker['GPU_uuid'], worker['allocator_limit_bytes']+site['GPU_headroom_bytes'], 36*1024**3)
    import shutil
    disk = shutil.disk_usage(out)
    # The M38 native path has no data-factory 15%-of-volume condition.
    # Keep a finite additional output bound; no production gate is changed.
    reserve = 32*1024**3
    assert disk.free >= 50*1024**3+reserve
    with closing(OwnerLock(Path(template['mobile_world_lock']))):
        check_occupancy(template)
    with closing(OwnerLock(Path(worker['neural_owner_lock']))):
        pass
    write(out/'LIVE_ADMISSION_ACTUAL.json', dict(approved_plan=reg['plan'], round=1, grant=read(Path(reg['v94_roster']['path']))['grant'],
          prepared=ref(out/'PREPARED_ENTRY_REPAIR.json'), entry_cpu=ref(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json'),
          original_qualified_native_stop_and_frozen_control=True, resource_actual=resources,
          HDD_free_bytes=disk.free, HDD_total_bytes=disk.total, native_output_reserve_bytes=reserve,
          added_absolute_headroom_bytes=50*1024**3, no_existing_native_storage_condition_relaxed=True,
          old_factory15pct_profile_not_on_this_native_call_path=True,
          conservative_GPU_seconds_before=upper, experience_full12h_reserved_within_original320h=True,
          original_deadline_unchanged=True, native_owner_check_pass=True, neural_owner_check_pass=True,
          run_source=ref(Path(__file__)), maximum_starts=12, maximum_ticks=428436,
          maximum_calls=1440, wall_endpoint_epoch=parent['deadline_epoch'], wall_seconds_at_most=ROUND_WALL,
          R4_diagnostic_not_new_SLA_autonomous=True, no_optimizer=True))
    register(parent, [(out, parent), (out/'worker', worker)])
    assert sha(out/'worker/EXECUTION_SPEC.json') == prepared['worker']['sha256']
    write(out/'SUPERVISOR.private.json', dict(pid=os.getpid(), epoch=time.time(), source=ref(Path(__file__))))
    worker_env = dict(os.environ, **worker['gpu_environment'])
    worker_env['PYTHONPATH'] = str(Path(__file__).parent)+os.pathsep+worker_env['PYTHONPATH']
    worker_env['JAX_PLATFORMS'] = 'cuda'
    values = []
    model = None
    child = None
    gpu_clock = None
    try:
        with (out/'worker/logs/worker.log').open('xb') as stream:
            gpu_clock = time.time()
            model = subprocess.Popen([worker['python'], '-B', str(Path(__file__)), '--worker', str(out/'worker/EXECUTION_SPEC.json')],
                                     env=worker_env, stdout=stream, stderr=subprocess.STDOUT)
        write(out/'worker/SUPERVISOR.private.json', dict(pid=model.pid, epoch=time.time()))
        ready_until = min(time.monotonic()+1100, time.monotonic()+parent['deadline_epoch']-time.time())
        while not (out/'worker/READY.private.json').exists():
            if model.poll() is not None:
                raise RuntimeError('R4_WORKER_EXIT_BEFORE_READY_NO_RETRY')
            if time.monotonic() >= ready_until:
                raise RuntimeError('R4_WORKER_READY_ENDPOINT_NO_RETRY')
            time.sleep(1)
        write(out/'MODEL_READY_EVENT.json', dict(pid=model.pid, epoch=time.time(), new_native_starts=0))
        by = {x['id']: x for x in prepared['cases']}
        used_ticks = 0
        for row in reg['schedule']:
            assert model.poll() is None
            if time.time()+row['wall_limit_s']+150 >= parent['deadline_epoch']:
                write(out/'WALL_ENDPOINT_REMAINING_UNSTARTED.json', dict(unstarted=[r['id'] for r in reg['schedule'][len(values):]],
                                                                       completed=len(values), used_ticks=used_ticks))
                break
            assert used_ticks+35703 <= 428436
            current = shutil.disk_usage(out)
            used_output = sum((Path(p)/n).stat().st_size for p, _, names in os.walk(out) for n in names
                              if not (Path(p)/n).is_symlink())
            if current.free < 50*1024**3+reserve or used_output >= reserve:
                write(out/'STORAGE_STOP_UNSTARTED.json', dict(free=current.free, output_bytes=used_output, unstarted=12-len(values)))
                break
            with TemporaryDirectory(prefix='sla-v94-r4-', dir='/dev/shm') as private:
                fence = Path(private)/'terminal'
                fence.write_bytes(OPEN)
                fence.chmod(0o600)
                with closing(OwnerLock(Path(template['mobile_world_lock']))) as lock:
                    check_occupancy(template)
                    p = Path(by[row['id']]['spec']['path'])
                    assert sha(p) == by[row['id']]['spec']['sha256']
                    spec = dict(read(p), terminal_fence_path=str(fence))
                    role_guard(spec, reg, row, base)
                    folder = out/row['id']
                    register(parent, [(folder, spec)])
                    env = dict(os.environ, **spec['native_environment'])
                    env['PYTHONPATH'] = str(Path(__file__).parent)+os.pathsep+env['PYTHONPATH']
                    with (folder/'logs/owner.log').open('xb') as stream:
                        child = subprocess.Popen([spec['python'], '-B', str(Path(__file__)), '--case', str(folder/'EXECUTION_SPEC.json'),
                                                 str(lock.handle.fileno())], pass_fds=(lock.handle.fileno(),), env=env,
                                                 stdout=stream, stderr=subprocess.STDOUT)
                    write(folder/'NATIVE_REQUEST.json', dict(pid=child.pid, epoch=time.time(), spec=ref(folder/'EXECUTION_SPEC.json')))
                    code = m.finish(child, spec['wall_limit_s']+120)
                    result_path = folder/'RESULT.private.json'
                    if not result_path.exists():
                        if not (folder/'native-01').exists():
                            lease = folder/'control/LEASE.json'
                            durable_write(lease, dict(read(lease), status='CLOSED', closed_epoch=time.time(), worker_exit_code=code))
                        raise RuntimeError('NATIVE_ENTRY_EXIT_WITHOUT_READOUT_NO_RETRY:'+row['id'])
                    result = read(result_path)
                    used_ticks += result['actual_native_integrations']
                    assert result['actual_native_integrations'] <= 35703 and result['model_generations'] <= 120
                    value = dict(id=row['id'], result=ref(result_path), code=code,
                                 actual_native_integrations=result['actual_native_integrations'], model_generations=result['model_generations'],
                                 technical_failure=result['technical_failure'], unsafe=result['unsafe'], detail=result['detail'],
                                 R4_diagnostic_only=True, critic_role=spec['v94_critic_role'])
                    values.append(value)
                    durable_write(out/'ROUND_PROGRESS.private.json', values)
                    print('V94_R4_CARD_TERMINAL', row['id'], result['actual_native_integrations'],
                          (result.get('detail') or {}).get('task_success'), flush=True)
                    if result['technical_failure'] or result['unsafe']:
                        write(out/'EARLY_STOP_EVENT.json', dict(id=row['id'], reason='TECHNICAL_OR_SAFETY', unstarted=12-len(values)))
                        break
    except BaseException:
        write(out/'FAILURE.json', dict(traceback=traceback.format_exc(), partial_cards=len(values), no_unknown_retry=True))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.send_signal(__import__('signal').SIGINT)
            m.finish(child, 90)
        if model is not None:
            write(out/'worker/ipc/FINISH.json', dict(epoch=time.time()))
            m.finish(model, 90)
        write(out/'ROUND_CLOSE.private.json', dict(cases=values, started_cards=len(values), unstarted_cards=12-len(values),
              ticks=sum(x['actual_native_integrations'] for x in values), optimizer_updates=0,
              R4_diagnostic_not_new_SLA=True, no_automatic_second_round=True,
              GPU_model_process_elapsed_seconds=0 if gpu_clock is None else time.time()-gpu_clock,
              noise_gpu_seconds=read(out/'CUDA_NOISE.json')['measured_GPU_seconds']))
        lease = out/'control/LEASE.json'
        durable_write(lease, dict(read(lease), status='CLOSED', closed_epoch=time.time()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?')
    p.add_argument('--round', type=int, choices=[1], default=1)
    p.add_argument('--technical-successor', nargs='?', type=int, choices=[1, 2], const=1, default=0)
    p.add_argument('--worker', type=Path)
    p.add_argument('--case', type=Path)
    p.add_argument('fd', type=int, nargs='?')
    a = p.parse_args()
    if a.worker:
        raise SystemExit(worker_main(a.worker))
    elif a.case:
        # For --case invocation the trailing inherited descriptor occupies root.
        descriptor = a.fd if a.fd is not None else int(str(a.root))
        raise SystemExit(case_main(a.case, descriptor))
    else:
        run(a.root, a.round, a.technical_successor)
