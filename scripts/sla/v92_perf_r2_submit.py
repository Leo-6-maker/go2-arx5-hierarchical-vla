"""Readmit one repaired performance job within the original actual1h/8 applies.

Reconciles closed R1,0 applies, conservatively charges start→end257s, and gives
R2 only the remaining3343s. Uses the same owner lock and existing admit/Journal.
"""
import argparse,datetime,json,os,shlex,subprocess,time
from pathlib import Path
from contextlib import closing
from hopper_pbs import PBS,native,project_grant,charged
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE

def submit(root,code_commit):
    assert os.getuid()==22182 and len(code_commit)==40
    out=root/'F_PERF-QUALIFICATION-02';code=root/'CODE_PERF_R2'
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile old/unknown R2 rather than duplicate'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        first=root/'F_PERF-QUALIFICATION-01';p=native('740191.hopper-m-02');assert p['job_state']=='F'and p['Exit_status']==1
        assert(first/'FAILURE.json').exists()and not(first/'OPTIMIZER_INVOCATIONS.jsonl').exists()
        used=charged(p,'e1192548',dict(reserved_seconds=3600));budget=3600-used;assert 1200<=budget<=3354
        parent=root/'F2-FORMAL-0000-0250-01';p0=native('740019.hopper-m-02');assert p0['job_state']=='F'and p0['Exit_status']==0
        assert json.loads((parent/'TERMINAL.json').read_bytes())['formal_updates']==250
        authority=root/'F_PERF_R2_AUTHORITY.json';a=json.loads(authority.read_bytes());assert a['plan']==PLAN
        assert a['actual_engineering_before']==4 and a['actual_formal_before']==250 and a['engineering_A_max']==32
        assert a['old_performance_actual_optimizer_invocations']==0 and a['remaining_performance_update_cap']==8
        assert a['prior_project_reservation_upper_seconds']==594000 and a['prior_A_reserved_seconds']==21600
        assert a['prior_A_reserved_seconds']+budget<=72000 and a['prior_project_reservation_upper_seconds']+budget<320*3600
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        registry=root/'F_PERF_R2_REGISTRY.json';r=json.loads(registry.read_bytes());assert r['micro_order']==[64,32,16,8]and r['pool_fraction']==.90
        cpu=root/'F_PERF_R2_BOUNDARY_CPU_ACTUAL.json';proof=json.loads(cpu.read_bytes())
        assert proof['status']=='R1_OBSERVATION_ARGINFO_REPRODUCED_AND_PURE_ARRAY_COMPILED_DONATION_PASS_CPU'and proof['shape_and_array_type_checks_not_disabled']
        assert int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1])>60*1024**3
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,scope='V92_F_PERF_R2_ENGINEERING_MAX8_ACTUAL_WITHIN1H',engineering_updates_max=8,formal_updates=0,
            prior_performance_job='740191.hopper-m-02',prior_performance_actual_seconds=used,remaining_seconds=budget,
            total_performance_actual_seconds_cap=3600,old_performance_updates=0,parent_job='740019.hopper-m-02',
            parent_complete_sha256=sha(parent/'STEP0250/COMPLETE.json'),authority_sha256=sha(authority),registry_sha256=sha(registry),
            CPU_boundary_sha256=sha(cpu),micro_order=[64,32,16,8],pool_fraction=.90,actual_batch=64,
            buffer_donation='ONLY_CLONED_ACTIVE_ADAM_EMA_NEVER_FROZEN',selection='ACTUAL_END_TO_END3_STEPS_PER_CONFIG',
            original_formal_parent_unchanged=True,formal_successor_allowed=False,code_commit=code_commit)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(s for s in TEMPLATE.read_text().splitlines()if s.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        inputs=[*sorted(code.glob('*.py')),out/'BINDING.json',authority,registry,cpu,parent/'STEP0250/COMPLETE.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in inputs:f.write(f'{sha(p)}  {p}\n')
        wall=f'{budget//3600:02d}:{budget%3600//60:02d}:{budget%60:02d}'
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92perf64','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime='+wall,'#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_perf_r2_worker.py'),'run',str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='ENGINEERING',run_id=out.name,engineering_updates_max=8,formal_updates=0,prior_upper_gpu_s=594000,
            budget_seconds=budget,binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),program_sha256=sha(script),code_commit=code_commit)
        job=admit(out,intent,script,'slav92perf64',budget,grant);row=native(job);assert row['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(job=job,state=row['job_state'],owner='e1192548',project='CFP04-CF-007',PBS=row,
            code_commit=code_commit,engineering_updates_max=8,formal_updates=0,remaining_actual_seconds=budget,binding_sha256=sha(out/'BINDING.json')))
        print(json.dumps(dict(job=job,state=row['job_state'],engineering_max=8,formal=0,remaining_seconds=budget)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('code_commit');submit(**vars(p.parse_args()))
