"""Admit one finite engineering test via the existing PBS owner and Journal."""
import argparse, datetime, json, math, os, shlex, subprocess, time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS, native, project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN, RUNTIME, TEMPLATE


def submit(root, commit):
    assert os.getuid() == 22182 and len(commit) == 40
    out = root / 'F5-BALANCE-ENGINEERING-01'
    code = root / 'CODE_F5_BALANCE_01'; budget = 3600
    registry = root / 'F5_BALANCE_ENGINEERING_REGISTRY.json'
    spec = json.loads(registry.read_bytes())
    assert spec['engineering_updates_max'] == 6 and spec['formal_updates'] == 0
    assert spec['target_ratio'] == .25 and not spec['formal_or_native_dispatch_permitted']
    cpu_path = root / 'F5_BALANCE_CPU_ACTUAL.json'
    cpu = json.loads(cpu_path.read_bytes())
    assert cpu['status'] == 'F5_BALANCE_GLOBAL_RATIO_COMBINATION_CPU_PASS_ENGINEERING_ONLY'
    assert cpu['observed_geometries'] == 10 and cpu['model_calls'] == cpu['optimizer_updates'] == 0
    assert cpu['balance_source_SHA256'] == sha(code / 'v92_progress_balance.py')
    for name, expected in spec['new_source_SHA256'].items():
        assert sha(code / name) == expected, name
    # Only the balance combination is new. Do not rerun or silently edit the
    # original sampler, codecs, masks, bank, optimizer or restore implementation.
    prior = root / 'CODE_F5_Q1'
    for name in ['v92_progress.py', 'v92_perf_kernels.py', 'v92_fast_worker.py',
                 'v92_progress_qualification.py', 'v92_physical_delta_aux.py',
                 'v91_sla_single_task.py', 'v9_math.py', 'v92_provider.py']:
        assert sha(code / name) == sha(prior / name), name
    with closing(OwnerLock(root / 'SUBMIT.lock')):
        assert not out.exists(), 'Reconcile existing or unknown engineering job; never duplicate'
        active = subprocess.check_output([str(PBS / 'qselect'), '-q', '@hopper-m-02', '-u', 'e1192548'], text=True).split()
        assert not active
        terminal = json.loads((root / 'F5_POSTTRAIN_GRADIENT_TERMINAL_ACTUAL.json').read_bytes())
        assert terminal['offline_attempts_after'] == 458 and terminal['engineering_new_cumulative_unchanged'] == 30
        assert terminal['formal_new_cumulative_unchanged'] == 1000
        previous = native(terminal['job'])
        assert previous['job_state'] == 'F' and previous['Exit_status'] == 0
        authority = json.loads((root / 'AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL.json').read_bytes())
        assert authority['engineering_aggregate_update_cap'] is None
        assert authority['F5_second250'] == 'ONLY_MATCHED_CONTROL_FALLBACK_IF_REUSE_FAILS;NO_AUTO_CONTINUATION'
        reservations = []; upper = 0
        for path in root.glob('*/ACCEPTED_ACTUAL.json'):
            job = json.loads(path.read_bytes())['job']; actual = native(job)
            assert actual['job_state'] == 'F' and actual['Job_Owner'].split('@')[0] == 'e1192548'
            h, m, s = map(int, actual['Resource_List']['walltime'].split(':'))
            seconds = h * 3600 + m * 60 + s; upper += seconds
            reservations.append(dict(job=job, state='F', exit=actual.get('Exit_status'), reserved_seconds=seconds))
        original = json.loads((root / 'AUTHORITY.json').read_bytes())
        core = math.ceil(2 * (time.time() - datetime.datetime.fromisoformat(original['time_sgt']).timestamp()))
        combined = 572400 + upper + core
        assert upper + budget <= 20 * 3600 and upper + budget <= 80 * 3600
        assert combined + budget <= 320 * 3600
        assert time.time() + budget + 600 < datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        cp = json.loads((root / 'F5-PROGRESS-QUALIFICATION-01/TREATMENT/STEP0002/COMPLETE.json').read_bytes())
        checkpoint_bound = sum(x['bytes'] for x in cp['members'])
        required = checkpoint_bound + (8 + 10) * 1024 ** 3
        available = int(subprocess.check_output(['df', '-B1', '--output=avail', str(root)], text=True).splitlines()[-1])
        assert available > required, 'Full cold checkpoint + workspace + original storage floor required'
        grant = project_grant(budget)
        out.mkdir(mode=0o700); write_once(out / 'GRANT.json', grant)
        binding = dict(plan=PLAN, F5_plan='89e03b01fc761acbb27999cf3aa83a591a1c7909',
                       scope='F5_BALANCE_ENGINEERING_ONLY6_APPLIES_NO_FORMAL_AUTHORITY',
                       code_commit=commit, registry_SHA256=sha(registry), CPU_SHA256=sha(cpu_path),
                       engineering_updates_max=6, engineering_aggregate_cap=None, formal_updates=0,
                       formal_new_before=1000, engineering_new_before=30, historical_engineering_before=26,
                       offline_before=458, offline_confirmed_before=457, offline_added=0,
                       training_computation_forward_backward_calls_max=30,
                       target_ratio=.25, max_coefficient=1.,
                       fixed_steps=[0, 1, 2, 3], reference_and_cold_next_step=4,
                       budget_seconds=budget, available_storage_bytes=available,
                       full_checkpoint_bound_bytes=checkpoint_bound, storage_required_bytes=required,
                       previous_jobs_reconciled=reservations, Hopper_A_upper_seconds_before=upper,
                       combined_upper_seconds_before=combined, Core_continuous_upper_seconds=core,
                       formal_or_native_dispatch_permitted=False, engineering_checkpoint_not_parent=True,
                       physics_ticks=0)
        write_once(out / 'BINDING.json', binding)
        oldpath = shlex.split(next(x for x in TEMPLATE.read_text().splitlines() if x.startswith('export PYTHONPATH=')).split('=', 1)[1])[0]
        paths = ':'.join([str(code), str(root / 'UPSTREAM/SLA/src'), str(root / 'UPSTREAM/SLA/packages/openpi-client/src'), oldpath])
        files = [*sorted(code.glob('*.py')), registry, cpu_path, out / 'BINDING.json',
                 root / 'F5_PROGRESS_DATA/ACTUAL.json', *sorted((root / 'F5_PROGRESS_DATA').glob('*.npy')),
                 root / 'F0/ACTUAL.json', root / 'ASSET_SITE_READY.json',
                 root / 'F5_POSTTRAIN_GRADIENT_TERMINAL_ACTUAL.json',
                 root / 'F5-PROGRESS-QUALIFICATION-01/GPU_STARTED.json']
        with (out / 'INPUTS.sha256').open('x') as f:
            for path in files: f.write(f'{sha(path)}  {path}\n')
        script = out / 'job.pbs'
        script.open('x').write('\n'.join([
            '#!/bin/bash -l', '#PBS -N slav92f5baleng', '#PBS -P CFP04-CF-007', '#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB', '#PBS -l walltime=01:00:00',
            '#PBS -m n', '#PBS -r n', '#PBS -o ' + str(out / 'stdout.log'), '#PBS -e ' + str(out / 'stderr.log'),
            'set -euo pipefail', 'umask 077', 'cd ' + shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH=' + shlex.quote(paths), 'sha256sum --status -c INPUTS.sha256',
            'exec ' + shlex.join([str(RUNTIME / 'interpreter/bin/python3.12'), '-Bu', str(code / 'v92_progress_balance_qualification.py'), 'run', str(root), str(out)]), '']))
        subprocess.run(['bash', '-n', str(script)], check=True)
        intent = dict(plan=PLAN, phase='FINITE_F5_GRADIENT_BALANCE_ENGINEERING_NO_FORMAL',
                      run_id=out.name, code_commit=commit, engineering_updates_max=6, formal_updates=0,
                      offline_calls=0, engineering_model_computations_max=30,
                      budget_seconds=budget, prior_upper_gpu_s=combined,
                      binding_sha256=sha(out / 'BINDING.json'), inputs_sha256=sha(out / 'INPUTS.sha256'), program_sha256=sha(script))
        job = admit(out, intent, script, 'slav92f5baleng', budget, grant)
        observed = native(job); assert observed['job_state'] in ['Q', 'R', 'H']
        write_once(out / 'ACCEPTED_ACTUAL.json', dict(
            status='F5_FINITE_BALANCE6_ENGINEERING_PBS_ACCEPTED_NO_FORMAL_OR_NATIVE_DISPATCH',
            job=job, state=observed['job_state'], PBS=observed,
            code_commit=commit, engineering_updates_max=6, formal_updates=0,
            binding_SHA256=sha(out / 'BINDING.json'), no_automatic_formal=True))
        print(json.dumps(dict(job=job, state=observed['job_state'], engineering_updates_max=6, formal_updates=0)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('commit')
    submit(**vars(p.parse_args()))
