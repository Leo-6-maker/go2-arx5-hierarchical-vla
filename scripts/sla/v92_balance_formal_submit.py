"""Prepare/admit one balanced250 course; no allocation file means no qsub effect."""
import argparse, datetime, json, math, os, shlex, subprocess, time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS, native, project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN, RUNTIME, TEMPLATE


def readiness(root):
    assert os.getuid() == 22182
    code = root / 'CODE_BALANCE_FORMAL_01'
    registry = root / 'F5_BALANCE_FORMAL_CANDIDATE_REGISTRY.json'
    spec = json.loads(registry.read_bytes())
    assert spec['formal_updates_max'] == 250 and spec['offline_calls_max'] == 96
    assert spec['physics_ticks'] == 0 and spec['target_ratio'] == .25
    for name, expected in spec['new_source_SHA256'].items(): assert sha(code / name) == expected
    assert sha(code / 'v92_progress_balance.py') == 'f8093fd8e123601e2d0fab48a462971d67aefc6ded6f1d1a761af4ecb794c1ca'
    unchanged = ['v92_progress.py', 'v92_fast_worker.py', 'v92_perf_kernels.py', 'v92_physical_delta_aux.py',
                 'v91_sla_single_task.py', 'v9_math.py', 'v92_provider.py']
    for name in unchanged: assert sha(code / name) == sha(root / 'CODE_F5_Q1' / name)
    qualified = root / 'F5-BALANCE-ENGINEERING-01'
    q = json.loads((qualified / 'QUALIFICATION.json').read_bytes())
    accepted = json.loads((qualified / 'ACCEPTED_ACTUAL.json').read_bytes()); job = native(accepted['job'])
    assert job['job_state'] == 'F' and job['Exit_status'] == 0
    assert q['actual_engineering_updates'] == 6 and all(q['cold_checks'].values()) and q['actual_ratio_cap'] == .25
    terminal = json.loads((root / 'F5_BALANCE_ENGINEERING_TERMINAL_ACTUAL.json').read_bytes())
    assert terminal['actual_engineering_new_cumulative'] == 36 and terminal['formal_new_cumulative_unchanged'] == 1000
    assert terminal['offline_attempts_unchanged'] == 458 and 458 + 96 <= 1800
    # Existing strictly verified ordinary FM control is the reused baseline;
    # compare source identity rather than rerunning its completed250 course.
    control = json.loads((root / 'F5-PROGRESS-QUALIFICATION-01/CONTROL_MATCH_ACTUAL.json').read_bytes())
    assert control['formal_control_reuse'] and all(control['checks'].values())
    old = root / 'F4-CONTROL-FORMAL-0000-0250-01'
    assert json.loads((old / 'TERMINAL.json').read_bytes())['actual_formal_updates'] == 250
    control_seal = sha(old / 'STEP0250/COMPLETE.json')
    assert control_seal == spec['matched_Control250_seal_SHA256']
    a = json.loads((root / 'AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL.json').read_bytes())
    assert a['engineering_aggregate_update_cap'] is None and a['F5_formal_reserved_cap'] == 500
    active = subprocess.check_output([str(PBS / 'qselect'), '-q', '@hopper-m-02', '-u', 'e1192548'], text=True).split()
    assert not active
    reserved = 0; jobs = []
    for p in root.glob('*/ACCEPTED_ACTUAL.json'):
        j = native(json.loads(p.read_bytes())['job'])
        assert j['job_state'] == 'F' and j['Job_Owner'].split('@')[0] == 'e1192548'
        h, m, s = map(int, j['Resource_List']['walltime'].split(':'))
        seconds = h * 3600 + m * 60 + s; reserved += seconds
        jobs.append(dict(job=json.loads(p.read_bytes())['job'], state='F', reserved_seconds=seconds))
    first = json.loads((root / 'AUTHORITY.json').read_bytes())
    core = math.ceil(2 * (time.time() - datetime.datetime.fromisoformat(first['time_sgt']).timestamp()))
    combined = 572400 + reserved + core; budget = 3600
    assert reserved + budget <= 20 * 3600 and reserved + budget <= 80 * 3600
    assert combined + budget <= 320 * 3600
    assert time.time() + budget + 600 < datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
    ck = json.loads((qualified / 'STEP0004/COMPLETE.json').read_bytes())
    output_need = sum(x['bytes'] for x in ck['members']) + 2 * sum(x['bytes'] for x in ck['members'] if x['root_role'] != 'frozen')
    output_parent = Path(spec['physical_output_parent'])
    assert output_parent.resolve().is_relative_to(Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02'))
    assert output_parent.stat().st_uid == os.getuid() and not output_parent.is_symlink()
    # Query the account root. Deep paths/--output/-P on this site can show
    # the petabyte global pool instead of the1TiB account view.
    account_root = Path(spec['site_df_account_root']); assert account_root == Path('/scratch/e1192548')
    assert output_parent.stat().st_dev == account_root.stat().st_dev
    raw_df = subprocess.check_output(['/usr/bin/df', '-B1', str(account_root)], text=True)
    fields = raw_df.splitlines()[-1].split()
    total, used, free = map(int, fields[-5:-2])
    assert total == spec['site_df_personal_capacity_bytes'] == 1024 ** 4 and 0 <= free <= total
    required = max(60 * 1024 ** 3, output_need + 20 * 1024 ** 3)
    allocation = root / 'F5_BALANCE_FORMAL_ALLOCATION_ACTUAL.json'
    authorized = False
    if allocation.exists():
        actual = json.loads(allocation.read_bytes())
        authorized = actual['status'] == 'USER_APPROVED_F5_BALANCE_FORMAL250_OFFLINE96_REALLOCATION'
        assert actual['formal_updates_max'] == 250 and actual['offline_calls_max'] == 96 and actual['physics_ticks'] == 0
        assert actual['original_fallback_Control250_reallocated_to_balance']
        assert actual['candidate_registry_SHA256'] == sha(registry)
    return dict(status='READY_EXCEPT_EXPLICIT_FORMAL_ROLE_REALLOCATION' if free > required and not authorized else 'PREPARED_CHECK_ACTUAL_GATES',
        actual_formal_allocation=authorized, allocation_path=str(allocation), registry_SHA256=sha(registry),
        qualification_SHA256=sha(qualified / 'QUALIFICATION.json'), matched_Control250_seal_SHA256=control_seal,
        engineering_actual=36, formal_actual=1000, offline_attempts=458, offline_confirmed=457,
        jobs_reconciled=jobs, live_owned_jobs=active, Hopper_A_reserved_seconds=reserved,
        combined_GPU_upper_seconds=combined, budget_seconds=budget,
        available_storage_bytes=free, required_storage_bytes=required, original60GiB_gate_passes=free > required,
        physical_output_parent=str(output_parent), site_df_raw=raw_df, site_df_capacity_bytes=total,
        storage_is_existing_user_NFS_scratch_not_node_local=True,
        expected_checkpoint_bytes=output_need, formal_updates_max=250, offline_calls_max=96, physics_ticks=0,
        no_job_submitted_by_readiness=True, source_SHA256=sha(Path(__file__)))


def submit(root, commit):
    with closing(OwnerLock(root / 'SUBMIT.lock')):
        logical = root / 'F5-BALANCE-FORMAL-0000-0250-01'
        assert not logical.exists() and not logical.is_symlink(), 'Reconcile old/unknown job, never duplicate a healthy course'
        ready = readiness(root)
        assert ready['actual_formal_allocation'], 'No formal scope reallocation; engineering is not formal authorization'
        assert ready['original60GiB_gate_passes']
        budget = ready['budget_seconds']; grant = project_grant(budget)
        out = Path(ready['physical_output_parent']) / logical.name
        assert not out.exists(), 'Unknown physical output is not replayed'
        out.mkdir(mode=0o700); logical.symlink_to(out, target_is_directory=True)
        assert logical.resolve() == out.resolve()
        write_once(out / 'GRANT.json', grant); write_once(out / 'ADMISSION_ACTUAL.json', ready)
        write_once(out / 'STORAGE_ROUTE_ACTUAL.json', dict(logical_capsule=str(logical), physical_capsule=str(out),
            site_df_raw=ready['site_df_raw'], personal_capacity_bytes=ready['site_df_capacity_bytes'],
            node_local_claim=False, one_original_owner_and_glob_job_discovery=True))
        allocation = Path(ready['allocation_path']); code = root / 'CODE_BALANCE_FORMAL_01'
        binding = dict(plan=PLAN, F5_plan='89e03b01fc761acbb27999cf3aa83a591a1c7909',
            scope='F5_BALANCE_FRESH_OFFICIAL_FORMAL250_NO_NATIVE', start_step=0, end_step=250, formal_updates_max=250,
            engineering_updates=0, budget_seconds=budget, code_commit=commit,
            allocation=dict(path=str(allocation), SHA256=sha(allocation)), qualification_SHA256=ready['qualification_SHA256'],
            matched_Control250_seal_SHA256=ready['matched_Control250_seal_SHA256'],
            candidate_registry_SHA256=ready['registry_SHA256'], target_ratio=.25,
            fresh_official_base_new_Adam_EMA=True, engineering_checkpoint_not_parent=True,
            old_F5_negative_retained=True, no_new_state_conditioning_or_decoder_or_Governor=True,
            checkpoints=[0, 100, 250], no_automatic_continuation=True, physics_ticks=0)
        write_once(out / 'BINDING.json', binding)
        oldpath = shlex.split(next(x for x in TEMPLATE.read_text().splitlines() if x.startswith('export PYTHONPATH=')).split('=', 1)[1])[0]
        paths = ':'.join([str(code), str(root / 'UPSTREAM/SLA/src'), str(root / 'UPSTREAM/SLA/packages/openpi-client/src'), oldpath])
        files = [*sorted(code.glob('*.py')), root / 'F5_BALANCE_FORMAL_CANDIDATE_REGISTRY.json', allocation,
            out / 'BINDING.json', out / 'ADMISSION_ACTUAL.json', root / 'F5-BALANCE-ENGINEERING-01/QUALIFICATION.json',
            root / 'F5_PROGRESS_DATA/ACTUAL.json', *sorted((root / 'F5_PROGRESS_DATA').glob('*.npy')), root / 'F0/ACTUAL.json']
        with (out / 'INPUTS.sha256').open('x') as f:
            for p in files: f.write(f'{sha(p)}  {p}\n')
        script = out / 'job.pbs'
        script.open('x').write('\n'.join(['#!/bin/bash -l', '#PBS -N slav92f5bal250', '#PBS -P CFP04-CF-007', '#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB', '#PBS -l walltime=01:00:00', '#PBS -m n', '#PBS -r n',
            '#PBS -o ' + str(out / 'stdout.log'), '#PBS -e ' + str(out / 'stderr.log'), 'set -euo pipefail', 'umask 077',
            'cd ' + shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH=' + shlex.quote(paths), 'sha256sum --status -c INPUTS.sha256',
            'exec ' + shlex.join([str(RUNTIME / 'interpreter/bin/python3.12'), '-Bu', str(code / 'v92_balance_formal_worker.py'), str(root), str(out)]), '']))
        subprocess.run(['bash', '-n', str(script)], check=True)
        intent = dict(plan=PLAN, phase='FORMAL_BALANCE', run_id=out.name, code_commit=commit,
            start=0, end=250, formal_updates_max=250, engineering_updates=0, budget_seconds=budget,
            prior_upper_gpu_s=ready['combined_GPU_upper_seconds'], binding_sha256=sha(out / 'BINDING.json'),
            inputs_sha256=sha(out / 'INPUTS.sha256'), program_sha256=sha(script))
        job = admit(out, intent, script, 'slav92f5bal250', budget, grant); current = native(job)
        assert current['job_state'] in ['Q', 'R', 'H']
        write_once(out / 'ACCEPTED_ACTUAL.json', dict(status='USER_ALLOCATED_BALANCE_FORMAL250_PBS_ACCEPTED_NOT_ENDPOINT',
            job=job, state=current['job_state'], PBS=current, formal_updates_max=250, engineering_updates=0,
            code_commit=commit, binding_SHA256=sha(out / 'BINDING.json'), no_automatic_continuation=True))
        print(json.dumps(dict(job=job, state=current['job_state'], formal_max=250, engineering=0)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'submit'])
    p.add_argument('root', type=Path); p.add_argument('--commit')
    args = p.parse_args()
    if args.mode == 'prepare': print(json.dumps(readiness(args.root)), flush=True)
    else:
        assert args.commit and len(args.commit) == 40
        submit(args.root, args.commit)
