"""Existing held PBS admit for finite6-update performance qualification only."""
import argparse,datetime,json,os,shlex,subprocess,time
from pathlib import Path
from contextlib import closing
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE

def submit(root,code_commit):
    assert os.getuid()==22182 and len(code_commit)==40
    out=root/'F_PERF-QUALIFICATION-01';code=root/'CODE_PERF';budget=3600
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Existing/unknown performance intent must be reconciled, not repeated'
        current=subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split();assert not current
        parent=root/'F2-FORMAL-0000-0250-01';p=native('740019.hopper-m-02')
        assert p['job_state']=='F'and p['Exit_status']==0 and p['Job_Owner'].split('@')[0]=='e1192548'and p['project']=='CFP04-CF-007'
        seal=json.loads((parent/'STEP0250_SEALED.json').read_bytes());end=json.loads((parent/'TERMINAL.json').read_bytes())
        assert seal['actual_formal_updates']==250 and end['formal_updates']==250 and seal['checkpoint_sha256']==sha(parent/'STEP0250/COMPLETE.json')
        calls=[json.loads(s)for s in(parent/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
        assert[x['logical_step']for x in calls if x['kind']=='COMPLETE']==list(range(250))and sum(x['kind']=='START'for x in calls)==250
        authority=root/'F_PERF_AUTHORITY.json';a=json.loads(authority.read_bytes())
        assert a['plan']==PLAN and a['actual_A_engineering_before']==4 and a['actual_A_formal_before']==250
        assert a['reserved_engineering_calls']==6 and a['A_engineering_total']==32 and a['A_H200_reserved_before_seconds']==18000
        assert a['project_reservation_upper_before_seconds']==590400 and a['project_reservation_upper_before_seconds']+budget<320*3600
        assert a['fixed_offline_additional']==0 and a['formal_updates_requested']==0
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        registry=root/'F_PERF_REGISTRY.json';r=json.loads(registry.read_bytes());assert r['performance_engineering_updates_max']==8 and r['proposed_actual_update_calls']==6
        free=int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1]);assert free>60*1024**3
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,scope='V92_F_PERF_REAL_ENGINEERING6_MAX1H',engineering_updates_max=6,formal_updates=0,
            parent_job='740019.hopper-m-02',parent_complete_sha256=sha(parent/'STEP0250/COMPLETE.json'),
            parent_binding_sha256=sha(parent/'BINDING.json'),performance_registry_sha256=sha(registry),authority_sha256=sha(authority),
            new_model_sampler_calls=0,actual_batch=64,micro_candidates=[8,16,32,64],code_commit=code_commit,
            original_formal_parent_unchanged=True,no_automatic_formal_continuation=True,existing_safety_unchanged=True)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(s for s in TEMPLATE.read_text().splitlines()if s.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        inputs=[*sorted(code.glob('*.py')),out/'BINDING.json',authority,registry,parent/'STEP0250/COMPLETE.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in inputs:f.write(f'{sha(p)}  {p}\n')
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92perf','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.85 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_perf_worker.py'),'run',str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='ENGINEERING',run_id=out.name,engineering_updates_max=6,formal_updates=0,
            prior_upper_gpu_s=590400,budget_seconds=budget,binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),program_sha256=sha(script),code_commit=code_commit)
        job=admit(out,intent,script,'slav92perf',budget,grant);row=native(job)
        assert row['job_state']in('Q','R','H')and row['Job_Owner'].split('@')[0]=='e1192548'
        write_once(out/'ACCEPTED_ACTUAL.json',dict(job=job,state=row['job_state'],owner='e1192548',project='CFP04-CF-007',PBS=row,
            code_commit=code_commit,engineering_updates_max=6,formal_updates=0,binding_sha256=sha(out/'BINDING.json')))
        print(json.dumps(dict(job=job,state=row['job_state'],engineering_max=6,formal=0)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('code_commit');submit(**vars(p.parse_args()))
