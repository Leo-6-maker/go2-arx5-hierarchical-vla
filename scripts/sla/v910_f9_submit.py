"""Original owner/held-PBS Journal admission for the already allocated F9 pair."""
import argparse
from contextlib import closing
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time
from hopper_pbs import PBS,project_grant,native
from scripts.pi0292.durable import OwnerLock
import v6_dual_source_submit as admission
from v92_fast_submit import RUNTIME
from v97_f9_dataset_contract import load_binding,sha

SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=32GB'
DEADLINE=1796445712


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def ref(p):return dict(path=str(p),sha256=sha(p))


def submit(root,commit):
    assert os.getuid()==22182 and os.environ['USER']=='e1192548'and len(commit)==40
    budget=3600;inputs=root/'V910/F9_INPUTS_01';binding=inputs/'HOPPER_BINDING.json'
    b,arrays,rows,visits=load_binding(binding)
    assert b['formal_each']==250 and b['qualification_updates_total']==4
    assert b['worker_SHA256']==sha(root/'V910/CODE_F9_01/v97_f9_pair_train.py')
    with closing(OwnerLock(root/'SUBMIT.lock')):
        logical=root/'V910-F9-QUAL4-JM250-01'
        assert not logical.exists()and not logical.is_symlink(),'RECONCILE_EXISTING_JOB_NOT_DUPLICATE'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        assert time.time()+budget+600<DEADLINE
        reserved=0;old_jobs=[]
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            old=json.loads(p.read_bytes());j=native(old['job'])
            assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'
            assert j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));seconds=3600*h+60*m+s
            reserved+=seconds;old_jobs.append(dict(job=old['job'],reserved_seconds=seconds,exit=j.get('Exit_status')))
        assert reserved==66343 and reserved+budget<=20*3600
        origin=datetime.datetime.fromisoformat('2026-11-29T16:04:32.670911+08:00').timestamp()
        upper=572400+reserved+math.ceil(2*(time.time()-origin))
        assert upper+budget<=320*3600 and reserved+budget<=80*3600
        scratch=Path('/scratch/e1192548');import shutil
        disk=shutil.disk_usage(scratch);assert disk.free>60*1024**3
        award=project_grant(budget)
        parent=scratch/'Projects/GR00T-WBC/runs/WM02/sla-v910-f9-pair-20261201-01'
        parent.mkdir(mode=0o700,exist_ok=True)
        assert parent.stat().st_uid==os.getuid()and parent.stat().st_dev==scratch.stat().st_dev
        out=parent/logical.name;out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        write(out/'ADMISSION_ACTUAL.json',dict(old_jobs=old_jobs,old_reserved_seconds=reserved,
            prior_global_upper_seconds=upper,reserve_seconds=budget,project_award=award,scratch_free_bytes=disk.free,
            original_formal_spent=2500,original_formal_cap=7500,new_formal_reserved=500,
            formal_scientific_source='ORIGINAL_F9_J250_M250_FROM_EXPLICIT_V97_B_M1_REALLOCATION',
            engineering_updates=4,old_costs_not_reset=True,existing_single_owner_and_Journal=True,
            code_commit=commit,binding=ref(binding),reader_rows=len(rows),visits_shape=list(visits.shape)))
        code=root/'V910/CODE_F9_01';env=root/'RUNTIME_ENV.sh'
        files=[binding,inputs/'DATA.npz',inputs/'ROWS.json',inputs/'VISITS.npy',
            inputs/'NATIVE_ADMISSION_ACTUAL.json',inputs/'USER_ALLOCATION_ACTUAL.json',inputs/'VERSION_TABLE.json',
            code/'v97_f9_pair_train.py',code/'v97_f9_dataset_contract.py',code/'v97_pose_math.py']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(sha(p)+'  '+str(p)+'\n')
        script=out/'job.pbs'
        commands=['#!/bin/bash -l','#PBS -N slav910f9jm250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select='+SELECT,'#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),
            'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'source '+shlex.quote(str(env)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code))+':"$PYTHONPATH"',
            'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v97_f9_pair_train.py'),str(binding),str(out/'run'),'qJ']),'']
        with script.open('x')as f:f.write('\n'.join(commands))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan='f4d3d07643cc294998020aa0e42701ccb366f671',execution_plan='c74b489d9057ae519a71d0b4231a2fd3b0894cbc',
            phase='F9_REAL_QUAL4_THEN_FRESH_MATCHED_J250_M250',run_id=out.name,code_commit=commit,
            formal_updates_max=500,engineering_updates=4,budget_seconds=budget,
            binding_SHA256=sha(binding),program_SHA256=sha(script),inputs_SHA256=sha(out/'INPUTS.sha256'))
        admission.H200=SELECT
        job=admission.admit(out,intent,script,'slav910f9jm250',budget,award)
        state=native(job)
        write(out/'ACCEPTED_ACTUAL.json',dict(job=job,state=state['job_state'],code_commit=commit,
            binding_SHA256=sha(binding),engineering_updates=4,formal_updates_max=500,
            status='PBS_ACCEPTED_QUALIFICATION_AND_FORMAL_STILL_PENDING',no_automatic_continuation=True))
        print(json.dumps(dict(job=job,state=state['job_state'],formal_max=500,engineering=4)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('commit');a=p.parse_args();submit(a.root,a.commit)
