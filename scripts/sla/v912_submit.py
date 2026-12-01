"""V9.12 purpose adapter for the existing held-PBS/Journal single owner."""
from contextlib import closing
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
import v6_dual_source_submit as existing
from v912_r1_contract import load,sha,read,DEADLINE
from v912_r1_train import write

RUNTIME=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-core-hopper-v1-custody-20261121-01/sla-core-hopper-v1-runtime-20261121-01/runtime.verified')
SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=32GB'


def run(root,commit,segment):
    assert os.getuid()==22182 and os.environ['USER']=='e1192548'and len(commit)==40
    binding=root/'V912/READY_01/HOPPER_BINDING.json';b,a,rows,visits,roster=load(binding)
    budget=900;logical=root/('V912-R1-QUAL2-100-01'if segment=='first'else'V912-R1-CONTINUE-101-250-01')
    with closing(OwnerLock(root/'SUBMIT.lock')):
        if logical.exists()or logical.is_symlink():raise PermissionError('EXISTING_OR_UNKNOWN_JOB_MUST_RECONCILE_NOT_RESUBMIT')
        if subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split():
            raise PermissionError('EXISTING_HEALTHY_OR_UNKNOWN_OWNER_JOB_NOT_DUPLICATED')
        if segment=='continue':
            gate=read(Path(b['gate100_path']));runstate=root/'V912-R1-QUAL2-100-01/run'
            if not(gate.get('actual_gate_passed')and gate['binding_SHA256']==sha(binding)
                   and gate['checkpoint100_SHA256']==sha(runstate/'STEP0100/COMPLETE.json')):
                raise PermissionError('REAL_CORE100_GATE_NOT_PASSED')
        old=[];reserved=0
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            j=native(read(p)['job']);assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'and j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));cost=h*3600+m*60+s;reserved+=cost
            old.append(dict(job=read(p)['job'],state=j['job_state'],reserved_seconds=cost,exit=j.get('Exit_status')))
        expected=69943 if segment=='first'else 70843
        if reserved!=expected or reserved+budget>72000:raise PermissionError('ORIGINAL_A_RESERVATION_BALANCE_OR_JOB_LEDGER_CHANGED')
        origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
        upper=572400+reserved+math.ceil(2*(time.time()-origin))
        if upper+budget>320*3600 or reserved+budget>80*3600:raise PermissionError('ORIGINAL_GLOBAL_GPU_BUDGET')
        if time.time()+budget+600>=DEADLINE:raise TimeoutError('ORIGINAL_DEADLINE_WITH_EXIT_RESERVE')
        free=shutil.disk_usage('/scratch/e1192548').free
        if free<=60*1024**3:raise PermissionError('ORIGINAL_SCRATCH_STORAGE_GATE')
        award=project_grant(budget)
        parent=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-v912-r1-20261201-01');parent.mkdir(mode=0o700,exist_ok=True)
        assert parent.stat().st_uid==os.getuid()
        out=parent/logical.name;out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        write(out/'ADMISSION_ACTUAL.json',dict(old_jobs=old,old_reserved_seconds=reserved,reserve_seconds=budget,
            global_upper_seconds=upper,project_award=award,scratch_free=free,prior_formal=3000,
            R1_formal_authorized=250,first100_then_actual_Core_gate=True,fixed_R1_cap=432,
            actual_grant=b['user_allocation'],code_commit=commit,binding_SHA256=sha(binding),same_owner_Journal=True))
        code=binding.parent/'CODE';state=out/'run'if segment=='first'else root/'V912-R1-QUAL2-100-01/run'
        mode='qual'if segment=='first'else'continue250'
        script=out/'job.pbs'
        lines=['#!/bin/bash -l','#PBS -N '+('slav912r1q100'if segment=='first'else'slav912r1c250'),
            '#PBS -P CFP04-CF-007','#PBS -q auto','#PBS -l select='+SELECT,'#PBS -l walltime=00:15:00',
            '#PBS -m n','#PBS -r n','#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),
            'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),'source '+shlex.quote(str(root/'RUNTIME_ENV.sh')),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code))+':"$PYTHONPATH"',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v912_r1_train.py'),str(binding),str(state),mode]),'']
        with script.open('x')as f:f.write('\n'.join(lines))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=b['plan_SHA'],phase='R1_QUAL2_FRESH100'if segment=='first'else'R1_EXACT101_TO250_AFTER_CORE_GATE',
            code_commit=commit,binding_SHA256=sha(binding),script_SHA256=sha(script),budget_seconds=budget,
            formal_max=100 if segment=='first'else 150,engineering_max=2 if segment=='first'else 0)
        existing.H200=SELECT
        job=existing.admit(out,intent,script,'slav912r1q100'if segment=='first'else'slav912r1c250',budget,award)
        j=native(job)
        write(out/'ACCEPTED_ACTUAL.json',dict(job=job,state=j['job_state'],segment=segment,code_commit=commit,
            binding_SHA256=sha(binding),status='ACTUAL_PBS_ACCEPTED_NOT_QUALIFICATION_OR_TRAINING_RESULT',
            formal_updates_max=intent['formal_max'],engineering_updates_max=intent['engineering_max'],no_auto_beyond100=True))
        print(json.dumps(dict(job=job,state=j['job_state'],segment=segment,reserved_seconds=budget)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('commit');p.add_argument('segment',choices=['first','continue']);a=p.parse_args();run(a.root,a.commit,a.segment)
