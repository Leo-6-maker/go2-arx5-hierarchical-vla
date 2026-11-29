"""One finite existing-PBS training-gradient diagnosis, no apply or continuation."""
import argparse,datetime,json,os,subprocess,shlex,time,math
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE


def submit(root,commit):
    assert os.getuid()==22182 and len(commit)==40
    out=root/'F5-POSTTRAIN-GRADIENT-01';code=root/'CODE_F5_POSTGRAD_01';budget=3600
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile existing/unknown read-only gradient job'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        previous=native('740933.hopper-m-02');assert previous['job_state']=='F'and previous['Exit_status']==0
        final=json.loads((root/'F5_FORMAL_TERMINAL_RECONCILED_ACTUAL.json').read_bytes());assert final['formal_update_count']==250 and final['formal_new_cumulative']==1000
        registry=root/'F5_POSTTRAIN_GRADIENT_REGISTRY.json';spec=json.loads(registry.read_bytes())
        assert spec['model_calls_max']==30 and spec['engineering_updates']==0 and spec['formal_updates']==0
        assert spec['all_current_Core_reserved_calls_upper']==428 and 428+30<=1800
        assert sha(code/'v92_progress_postgrad.py')==spec['worker_SHA256']
        authority=json.loads((root/'AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL.json').read_bytes());assert authority['engineering_aggregate_update_cap']is None
        jobs=[];upper=0
        for path in root.glob('*/ACCEPTED_ACTUAL.json'):
            s=json.loads(path.read_bytes());v=native(s['job']);assert v['job_state']=='F'and v['Job_Owner'].split('@')[0]=='e1192548'
            h,m,t=map(int,v['Resource_List']['walltime'].split(':'));seconds=h*3600+m*60+t;upper+=seconds;jobs.append(dict(job=s['job'],state='F',exit=v.get('Exit_status'),reserved_seconds=seconds))
        original=json.loads((root/'AUTHORITY.json').read_bytes());core=math.ceil(2*(time.time()-datetime.datetime.fromisoformat(original['time_sgt']).timestamp()))
        combined=572400+upper+core
        assert upper+budget<=20*3600 and upper+budget<=80*3600 and combined+budget<=320*3600
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        assert int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1])>10*1024**3
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,F5_plan='89e03b01fc761acbb27999cf3aa83a591a1c7909',scope='F5_POSTTRAIN_READONLY_SEPARATE_GRADIENTS_30_CALLS_ZERO_APPLIES',
            code_commit=commit,registry_SHA256=sha(registry),engineering_updates=0,formal_updates=0,model_calls_max=30,
            actual_new_formal_before=1000,actual_new_engineering_before=30,engineering_aggregate_cap=None,
            preregistered_banks=[382,527],models=[['CONTROL',250],['F5',100],['F5',250]],
            previous_jobs_reconciled=jobs,Hopper_A_reserved_before_s=upper,combined_upper_before_s=combined,Core_continuous_upper_s=core,
            no_new_training_or_qualification_parent=True,physics_ticks=0)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        files=[*sorted(code.glob('*.py')),out/'BINDING.json',registry,root/'F5_PROGRESS_DATA/ACTUAL.json',*sorted((root/'F5_PROGRESS_DATA').glob('*.npy')),root/'F0/ACTUAL.json']
        for folder,steps in [('F4-CONTROL-FORMAL-0000-0250-01',[250]),('F5-TREATMENT-FORMAL-0000-0250-01',[100,250])]:
            files.extend(root/folder/f'STEP{s:04d}/COMPLETE.json'for s in steps);files.append(root/folder/'BINDING.json')
        with(out/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(f'{sha(p)}  {p}\n')
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92f5postgrad','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_progress_postgrad.py'),str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='READ_ONLY_TRAINING_GRADIENT_DIAGNOSTIC',run_id=out.name,engineering_updates=0,formal_updates=0,
            model_calls_max=30,budget_seconds=budget,prior_upper_gpu_s=combined,code_commit=commit,
            binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),program_sha256=sha(script))
        job=admit(out,intent,script,'slav92f5postgrad',budget,grant);p=native(job);assert p['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F5_POSTTRAIN_READONLY_GRADIENT_PBS_ACCEPTED_NO_OPTIMIZER_UPDATES',job=job,state=p['job_state'],PBS=p,
            model_calls_max=30,engineering_updates=0,formal_updates=0,code_commit=commit,binding_SHA256=sha(out/'BINDING.json')))
        print(json.dumps(dict(job=job,state=p['job_state'],model_calls_max=30,optimizer_updates=0)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');submit(**vars(p.parse_args()))
