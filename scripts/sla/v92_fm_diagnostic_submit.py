"""Admit read-only training-gradient computation through the existing PBS path.

Core's closed oom-kill and its incomplete invocation remain charged. This is
necessary training calculation, not independent dataset preparation on Hopper.
No optimizer update, failed-lineage training or automatic successor is allowed.
"""
import argparse, datetime, json, os, shlex, subprocess, time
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
    out=root/'F4-FM-COMPONENTS-R2-01';code=root/'CODE_F4_DIAG_R2';seconds=3600
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile existing/unknown capsule; never duplicate'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        p=native('740235.hopper-m-02');assert p['job_state']=='F'and p['Exit_status']==0
        previous=root/'F4_FM_COMPONENTS_CORE_OOM_ACTUAL.json';old=json.loads(previous.read_bytes())
        assert old['systemd']['Result']=='oom-kill'and old['systemd']['MainPID']=='0'
        assert old['model_calls_started']==2 and old['model_calls_completed']==1 and old['optimizer_updates']==0
        roster=root/'F4_FM_COMPONENTS_R2_ROSTER.json';r=json.loads(roster.read_bytes())
        assert r['plan']==PLAN and r['model_calls_max']==20 and r['prior_fixed_offline']==84
        assert r['prior_started_without_completion']==1 and r['runtime_site']=='hopper'
        assert sha(code/'v92_fm_components.py')==r['source_code_SHA256']
        authority=root/'F4_FM_DIAG_R2_AUTHORITY.json';a=json.loads(authority.read_bytes())
        assert a['plan']==PLAN and a['actual_formal_updates']==250 and a['actual_engineering_updates']==12
        assert a['A_engineering_max']==32 and a['fixed_offline_attempts_charged']==84
        assert a['prior_project_upper_seconds']==597343 and a['prior_A_upper_seconds']==24943
        assert a['prior_project_upper_seconds']+seconds<=320*3600 and a['prior_A_upper_seconds']+seconds<=20*3600
        assert a['fixed_offline_attempts_charged']+20<=1800
        assert time.time()+seconds+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        assert int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1])>10*1024**3
        parent=root/'F2-FORMAL-0000-0250-01/STEP0250'
        assert sha(parent/'INFERENCE.json')==r['source_inference_SHA256']
        grant=project_grant(seconds);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,scope='READ_ONLY_REQUIRED_TRAINING_GRADIENT_DIAG_R2_AFTER_CORE_OOM',
            engineering_updates_max=0,formal_updates=0,model_calls_max=20,physics_ticks=0,
            code_commit=code_commit,roster_SHA256=sha(roster),authority_SHA256=sha(authority),
            parent_inference_SHA256=sha(parent/'INFERENCE.json'),closed_Core_OOM_SHA256=sha(previous),
            standalone_CPU_preprocessing_on_Hopper=False,automatic_successor=False)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(s for s in TEMPLATE.read_text().splitlines()if s.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        files=[*sorted(code.glob('*.py')),out/'BINDING.json',roster,authority,previous,parent/'INFERENCE.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for path in files:f.write(f'{sha(path)}  {path}\n')
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92grad',
            '#PBS -P CFP04-CF-007','#PBS -q auto','#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB',
            '#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n','#PBS -o '+str(out/'stdout.log'),
            '#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.85 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_fm_components.py'),'run',
                str(root),str(out/'COMPUTATION'),'--roster',str(roster),'--site','hopper']),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='ENGINEERING_DIAGNOSTIC_ZERO_UPDATES',run_id=out.name,
            engineering_updates_max=0,formal_updates=0,model_calls_max=20,budget_seconds=seconds,
            prior_upper_gpu_s=597343,binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),
            program_sha256=sha(script),code_commit=code_commit)
        job=admit(out,intent,script,'slav92grad',seconds,grant);row=native(job)
        assert row['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='PBS_READ_ONLY_TRAINING_GRADIENT_DIAG_ACCEPTED_NOT_RESULT',
            job=job,state=row['job_state'],owner='e1192548',project='CFP04-CF-007',PBS=row,code_commit=code_commit,
            engineering_updates_max=0,formal_updates=0,model_calls_max=20,binding_SHA256=sha(out/'BINDING.json')))
        print(json.dumps(dict(job=job,state=row['job_state'],engineering_updates=0,formal_updates=0,model_calls_max=20)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('code_commit')
    submit(**vars(p.parse_args()))
