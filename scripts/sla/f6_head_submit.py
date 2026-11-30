"""Admit one H200 qualification4->fresh head250 via the existing owner/PBS Journal."""
import argparse,json,os,shlex,subprocess,time,math,datetime
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS, project_grant, native
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
import v6_dual_source_submit as admission
from v92_fast_submit import RUNTIME,TEMPLATE
from v91_runtime_audit import sha

PLAN='39b1b03d612d3d1411c63e0c833afd97f5785a74'
SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=16GB'


def submit(root,commit):
    assert os.getuid()==22182
    with closing(OwnerLock(root/'SUBMIT.lock')):
        a=root/'F6_A_USER_ALLOCATION_ACTUAL.json';grant=json.loads(a.read_bytes())
        assert grant['formal_head_updates_max']==250 and grant['new_offline_component_calls_max']==900
        assert grant['frozen_Control250_component_approved']and grant['F6_B_not_approved']
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        logical=root/'F6-A-QUAL4-FORMAL250-01';assert not logical.exists()and not logical.is_symlink()
        cache=root/'F6_CACHE_01';data=json.loads((cache/'ACTUAL.json').read_bytes())
        assert data['rows']==360 and data['component_COMPLETE']==672
        assert sha(cache/'CACHE.npz')==data['cache_SHA256']and sha(cache/'ROWS.json')==data['row_manifest_SHA256']
        reserved=0
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            j=native(json.loads(p.read_bytes())['job']);assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'and j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));reserved+=h*3600+m*60+s
        assert reserved+1800<=20*3600
        previous=json.loads((root/'AUTHORITY.json').read_bytes())
        elapsed=math.ceil(2*(time.time()-datetime.datetime.fromisoformat(previous['time_sgt']).timestamp()))
        combined=572400+reserved+elapsed
        assert combined+1800<=320*3600 and reserved+1800<=80*3600
        account=subprocess.check_output(['/usr/bin/df','-B1','/scratch/e1192548'],text=True)
        fields=account.splitlines()[-1].split();assert int(fields[-5])==1024**4 and int(fields[-3])>60*1024**3
        parent=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-f6-head-20261130-01')
        parent.mkdir(mode=0o700,exist_ok=True);assert parent.stat().st_uid==os.getuid()and parent.stat().st_dev==Path('/scratch/e1192548').stat().st_dev
        deadline=__import__('datetime').datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp();assert time.time()+2400<deadline
        site=project_grant(1800)
        out=parent/logical.name;assert not out.exists();out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        code=root/'CODE_F6_HEAD_01'
        binding=dict(scope='F6_A_QUAL4_THEN_FRESH_ZERO_HEAD250',code_commit=commit,formal_updates_max=250,engineering_updates_max=4,
            only_phi_trainable=True,F6_B_authorized=False,allocation_SHA256=sha(a),cache_SHA256=data['cache_SHA256'],rows_SHA256=data['row_manifest_SHA256'],
            frozen_Control_component_identity=data['frozen_Control_provider_identity'],no_Control_optimizer_or_SLA_arrays_loaded=True,
            head_source_SHA256=sha(code/'f6_gripper_head.py'),worker_SHA256=sha(code/'f6_head_train.py'),full_checkpoints=[0,25,50,100,250],no_automatic_continuation=True)
        write_once(out/'BINDING.json',binding);write_once(out/'GRANT.json',site)
        write_once(out/'ADMISSION_ACTUAL.json',dict(prior_upper_gpu_seconds=combined,new_reservation_seconds=1800,
            Hopper_A_reserved_seconds_before=reserved,original_A_cap_seconds=72000,original_total_GPU_cap_seconds=1152000,
            personal_scratch_df_raw=account,original60GiB_gate_pass=True,formal_role_reallocation=dict(from_role='A_SLA_FAST_UNUSED',steps=250,remaining=500)))
        with(out/'INPUTS.sha256').open('x')as f:
            for path in [code/'f6_gripper_head.py',code/'f6_head_train.py',cache/'CACHE.npz',cache/'ROWS.json',cache/'ACTUAL.json',a,out/'BINDING.json']:
                f.write(sha(path)+'  '+str(path)+'\n')
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        script=out/'job.pbs'
        script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slaf6ahead250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=4:mem=16GB','#PBS -l walltime=00:30:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code)+':'+oldpath),
            'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'f6_head_train.py'),str(cache),str(out),'qualify']),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='F6_A_HEAD_QUALIFY_THEN_FORMAL',run_id=out.name,code_commit=commit,formal_updates_max=250,engineering_updates=4,
            budget_seconds=1800,start=0,end=250,prior_upper_gpu_s=combined,binding_sha256=sha(out/'BINDING.json'),program_sha256=sha(script),inputs_sha256=sha(out/'INPUTS.sha256'))
        admission.H200=SELECT
        job=admission.admit(out,intent,script,'slaf6ahead250',1800,site);state=native(job)
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F6_A_CONDITIONAL_QUAL4_AND_FRESH_FORMAL250_PBS_ACCEPTED_NOT_QUALIFIED_YET',job=job,state=state['job_state'],formal_updates_max=250,engineering_updates_max=4,code_commit=commit,binding_SHA256=sha(out/'BINDING.json')))
        print(json.dumps(dict(job=job,state=state['job_state'],formal_max=250,engineering_max=4)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');a=p.parse_args();submit(a.root,a.commit)
