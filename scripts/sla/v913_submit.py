"""New registered roles through existing OwnerLock/held-PBS/Journal, no scheduler."""
import argparse
from contextlib import closing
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
from v913_contract import load,sha,read,DEADLINE
from v97_f9_pair_train import write

RUNTIME=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-core-hopper-v1-custody-20261121-01/sla-core-hopper-v1-runtime-20261121-01/runtime.verified')
SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=32GB'


def run(root,binding,commit,name,roles,segment):
    assert os.getuid()==22182 and os.environ['USER']=='e1192548'and len(commit)==40
    assert name.startswith('V913-')and'/'not in name and len(set(roles))==len(roles)
    for role in roles:load(binding,role)
    b=read(binding);logical=root/name;budget=900
    with closing(OwnerLock(root/'SUBMIT.lock')):
        if logical.exists()or logical.is_symlink():raise PermissionError('EXISTING_OR_UNKNOWN_JOB_RECONCILE_NO_DUPLICATE')
        if subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split():
            raise PermissionError('EXISTING_OWNER_JOB_NO_DUPLICATE')
        if segment=='continue':
            for role in roles:
                gate=read(Path(b['gate100_paths'][role]));state=Path(b['role_runs'][role])
                if not(gate.get('actual_gate_passed')and gate['binding_SHA256']==sha(binding)and gate['checkpoint100_SHA256']==sha(state/'STEP0100/COMPLETE.json')):
                    raise PermissionError('ACTUAL_CORE100_GATE_NOT_PASSED:'+role)
        old_reserved=0;night_reserved=0;previous=[]
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            receipt=read(p);j=native(receipt['job'])
            assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'and j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));cost=h*3600+m*60+s
            if p.parent.name.startswith('V913-'):night_reserved+=cost
            else:old_reserved+=cost
            previous.append(dict(job=receipt['job'],state='F',exit=j.get('Exit_status'),reserved_seconds=cost))
        if old_reserved!=70843 or night_reserved+budget>21600:raise PermissionError('BOUND_ORIGINAL_AND_NEW_NIGHT_POOL')
        origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
        upper=572400+old_reserved+night_reserved+budget+math.ceil(2*(time.time()-origin))
        if upper>320*3600:raise PermissionError('ORIGINAL_GLOBAL_GPU_HOUR_UPPER_BOUND')
        if time.time()+budget+600>=DEADLINE:raise TimeoutError('ORIGINAL_DEADLINE_EXIT_RESERVE')
        free=shutil.disk_usage('/scratch/e1192548').free
        if free<=60*1024**3:raise PermissionError('ORIGINAL_SCRATCH_STORAGE_GATE')
        award=project_grant(budget)
        parent=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-v913-overnight-20261202-01')
        parent.mkdir(mode=0o700,exist_ok=True);assert parent.stat().st_uid==os.getuid()
        out=parent/name;out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        (out/'run').mkdir(mode=0o700)
        write(out/'ADMISSION_ACTUAL.json',dict(plan=b['plan_SHA'],code_commit=commit,binding_SHA256=sha(binding),
              same_owner_Journal=True,previous_jobs=previous,prior_A_reserved=old_reserved,night_reserved_before=night_reserved,
              new_reservation_seconds=budget,night_pool=21600,global_upper_seconds=upper,project_award=award,scratch_free=free,
              roles=roles,segment=segment,formal_per_role_max=100 if segment=='first' else 150,engineering_per_role_max=2 if segment=='first' else 0))
        code=binding.parent/'CODE';script=out/'job.pbs'
        lines=['#!/bin/bash -l','#PBS -N slav913'+('first'if segment=='first'else'cont'),
            '#PBS -P CFP04-CF-007','#PBS -q auto','#PBS -l select='+SELECT,'#PBS -l walltime=00:15:00',
            '#PBS -m n','#PBS -r n','#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),
            'set -euo pipefail','umask 077','source '+shlex.quote(str(root/'RUNTIME_ENV.sh')),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code))+':"$PYTHONPATH"']
        for role in roles:
            state=Path(b['role_runs'][role]);assert segment!='first'or state==out/'run'/role
            lines.append(shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v913_train.py'),
                         str(binding),str(state),role,'qual'if segment=='first'else'continue250']))
        with script.open('x')as f:f.write('\n'.join(lines)+'\n')
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=b['plan_SHA'],phase='V913_INDEPENDENT_ROLES_'+segment,roles=roles,code_commit=commit,
              binding_SHA256=sha(binding),script_SHA256=sha(script),budget_seconds=budget,
              formal_max=len(roles)*(100 if segment=='first' else 150),engineering_max=len(roles)*(2 if segment=='first' else 0))
        existing.H200=SELECT
        job=existing.admit(out,intent,script,'slav913'+segment,budget,award);j=native(job)
        write(out/'ACCEPTED_ACTUAL.json',dict(job=job,state=j['job_state'],segment=segment,roles=roles,code_commit=commit,
               binding_SHA256=sha(binding),no_automatic_cross100_gate=True,formal_max=intent['formal_max'],engineering_max=intent['engineering_max']))
        print(json.dumps(dict(job=job,state=j['job_state'],roles=roles,segment=segment)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('binding',type=Path);p.add_argument('commit');p.add_argument('name')
    p.add_argument('segment',choices=['first','continue']);p.add_argument('roles',nargs='+');a=p.parse_args()
    run(a.root,a.binding,a.commit,a.name,a.roles,a.segment)
