"""F5 bounded qualification using existing PBS admit, lock and Journal."""
import argparse,datetime,json,os,shlex,subprocess,time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE
from v92_progress import PLAN as F5


def submit(root,commit):
    assert os.getuid()==22182 and len(commit)==40
    out=root/'F5-PROGRESS-QUALIFICATION-01';code=root/'CODE_F5_Q1';budget=3600
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile existing/unknown F5, never duplicate'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        for jid in ('740410.hopper-m-02','740520.hopper-m-02'):
            p=native(jid);assert p['job_state']=='F'and p['Exit_status']==0 and p['Job_Owner'].split('@')[0]=='e1192548'
        authority=root/'AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL.json';a=json.loads(authority.read_bytes())
        assert a['F5_plan']==F5 and a['engineering_aggregate_update_cap']is None and a['engineering_A_cap']is None and a['engineering_B_cap']is None
        assert a['actual_new_formal_updates']==750 and a['actual_new_engineering_updates']==20 and a['F4_closed_negative']
        assert a['offline_attempts']+22<=a['offline_cap']==1800
        assert a['Hopper_A_upper_seconds_before']+budget<=20*3600 and a['Hopper_new_upper_seconds_before']+budget<=80*3600
        assert a['combined_GPU_upper_seconds_before']+budget<=320*3600
        assert not a['B_GPU_allowed']and a['F5_formal_reserved_cap']==500 and a['new_native_roles']==0
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        cpu=root/'F5_PROGRESS_CPU_ACTUAL.json';c=json.loads(cpu.read_bytes());assert c['status']=='F5_REAL3_FM_BANKS_EXACT_UNCHANGED_MASKED_GROUP_HUBER_VALUE_GRAD_PASS'
        assert c['candidate_source_SHA256']==sha(code/'v92_progress.py')
        proof=root/'F5_PROGRESS_DATA/ACTUAL.json';d=json.loads(proof.read_bytes());assert len(d['calibration_banks'])==4 and len(d['extra24'])==24
        assert min(d['eligible_slots_per_bank'])==16 and d['calibration_disjoint_fixed24']
        for m in d['members']:assert sha(proof.parent/m['file'])==m['SHA256']
        free=int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1]);assert free>60*1024**3
        # One full engineering checkpoint uses the existing measured format;
        # before formal, reserve its separate0/100/250 full-state requirement.
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,F5_plan=F5,scope='V92_F5_REAL_CALIBRATION_AND_COLD_QUALIFICATION',engineering_updates_max=10,formal_updates=0,
            engineering_aggregate_cap=None,qualification_model_calls_max=22,calibration_banks=d['calibration_banks'],
            parent_repo='haofuly/SLA_base',parent_revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',
            authority_SHA256=sha(authority),CPU_SHA256=sha(cpu),data_proof_SHA256=sha(proof),code_commit=commit,budget_seconds=budget,
            same_slot_noise_stream4=True,aux_slots=16,aux_group_size=4,FM_samples=64,lambda_rule_preregistered=True,
            all_qualification_states_not_formal_parent=True,physics_ticks=0,no_formal_auto_submit_from_this_script=True)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        files=[*sorted(code.glob('*.py')),out/'BINDING.json',authority,cpu,proof,*sorted(proof.parent.glob('*.npy')),root/'F0/ACTUAL.json',root/'ASSET_SITE_READY.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(f'{sha(p)}  {p}\n')
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92f5qual','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_progress_qualification.py'),'run',str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,F5_plan=F5,phase='ENGINEERING',run_id=out.name,engineering_updates_max=10,engineering_aggregate_cap=None,formal_updates=0,
            prior_upper_gpu_s=a['combined_GPU_upper_seconds_before'],budget_seconds=budget,binding_sha256=sha(out/'BINDING.json'),
            inputs_sha256=sha(out/'INPUTS.sha256'),program_sha256=sha(script),code_commit=commit)
        job=admit(out,intent,script,'slav92f5qual',budget,grant);p=native(job);assert p['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F5_REAL_H200_QUALIFICATION_PBS_ACCEPTED_NOT_YET_QUALIFIED',job=job,state=p['job_state'],
            owner='e1192548',project='CFP04-CF-007',PBS=p,engineering_updates_max=10,engineering_aggregate_cap=None,formal_updates=0,
            code_commit=commit,binding_SHA256=sha(out/'BINDING.json')))
        print(json.dumps(dict(job=job,state=p['job_state'],engineering_per_job_max=10,aggregate_cap=None,formal_updates=0)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');submit(**vars(p.parse_args()))
