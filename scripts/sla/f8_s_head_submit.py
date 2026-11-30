"""One approved F8-S head role through the existing PBS admission/Journal and owner."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time
from contextlib import closing
from hopper_pbs import PBS, project_grant, native
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
import v6_dual_source_submit as admission
from v92_fast_submit import RUNTIME, TEMPLATE
from v91_runtime_audit import sha

PLAN='648da95d57e44935e4237184b5e0ba9884037b6d'
SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=16GB'


def read(p):
    return json.loads(p.read_bytes())


def submit(root,commit):
    assert os.getuid()==22182
    with closing(OwnerLock(root/'SUBMIT.lock')):
        authority_path=root/'V95_USER_ALLOCATION_ACTUAL.json';authority=read(authority_path)
        assert authority['actual_grant']and authority['plan_SHA']==PLAN
        assert authority['base_formal_cap']==7000 and authority['fixed_offline_cap']==5700
        allocation_path=root/'F8_S_USER_ALLOCATION_ACTUAL.json';allocation=read(allocation_path)
        assert allocation['actual_grant']and allocation['scope']=='SLA_V95_F8_S_SMOOTH_REPRESENTATION_HEAD250'
        assert allocation['V95_allocation_SHA256']==sha(authority_path)
        assert allocation['formal_updates_max']==250 and allocation['offline_components_max']==180
        assert allocation['only_decoder_factor_changed']and allocation['P10_weighting_unchanged']
        proof_path=root/'F8_S_CPU_MATH_QUALIFICATION_ACTUAL.json';proof=read(proof_path)
        assert sha(proof_path)==allocation['CPU_math_qualification_SHA256']
        assert proof['selected_factor']=='SMOOTH_BOUNDED_DECODER_ONLY'and proof['supported_teacher_knots']==13230
        assert proof['maximum_teacher_inverse_error_m']<1e-12 and proof['original_architecture_initializer_and_full_H40_Huber_AST_exact']
        gate_path=root/'F8_S_FULL48_ZERO_GATE_ACTUAL.json';gate=read(gate_path)
        assert sha(gate_path)==allocation['original48_zero_gate_SHA256']and gate['all_pass']
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        logical=root/'F8-S-QUAL4-FORMAL250-01';assert not logical.exists()and not logical.is_symlink()
        formal=0;reserved=0;jobs=[]
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            job=read(p)['job'];assert job not in jobs;jobs.append(job);j=native(job)
            assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'and j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));reserved+=h*3600+m*60+s
            if(p.parent/'TERMINAL.json').exists():
                t=read(p.parent/'TERMINAL.json');formal+=t.get('actual_formal_updates',t.get('formal_updates',0))
        assert formal==2250 and formal+250+500+4000==7000
        assert reserved+1800<=20*3600
        original=read(root/'AUTHORITY.json')
        upper=572400+reserved+math.ceil(2*(time.time()-datetime.datetime.fromisoformat(original['time_sgt']).timestamp()))
        assert upper+1800<=320*3600
        account=subprocess.check_output(['/usr/bin/df','-B1','/scratch/e1192548'],text=True);fields=account.splitlines()[-1].split()
        assert int(fields[-5])==1024**4 and int(fields[-3])>60*1024**3
        deadline=datetime.datetime.fromisoformat(authority['unchanged']['deadline_sgt']).timestamp();assert time.time()+2400<deadline
        cache=root/'F6_CACHE_01';data=read(cache/'ACTUAL.json');assert data['rows']==360
        assert sha(cache/'CACHE.npz')==data['cache_SHA256']and sha(cache/'ROWS.json')==data['row_manifest_SHA256']
        custody=read(root/'F8_S_INPUT_CUSTODY_ACTUAL.json')
        assert custody['original360_cache_SHA256']==data['cache_SHA256']and custody['original360_rows_SHA256']==data['row_manifest_SHA256']
        sidecar=root/'F7_INPUTS_01';previous=sidecar/'PREVIOUS_ACTUAL64.npy';assert sha(previous)==custody['previous_actual64_SHA256']
        old=root/'F6-A-QUAL4-FORMAL250-01';visits=old/'VISITS.jsonl';b=root/'F7-B-QUAL4-FORMAL250-01'
        old_batches={x['step']:x['indices']for x in map(json.loads,visits.read_text().splitlines())if x['role']=='FORMAL'}
        b_batches={x['step']:x['indices']for x in map(json.loads,(b/'VISITS.jsonl').read_text().splitlines())if x['role']=='FORMAL'}
        assert old_batches==b_batches and len(old_batches)==250
        site=project_grant(1800)
        parent=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-f8-s-head-20261130-01')
        parent.mkdir(mode=0o700,exist_ok=True);assert parent.stat().st_uid==os.getuid()and parent.stat().st_dev==Path('/scratch/e1192548').stat().st_dev
        out=parent/logical.name;assert not out.exists();out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        code=root/'CODE_F8_S_HEAD_01';initial=read(old/'INITIAL.json')
        assert sha(code/'f7_bounded_decoder.py')==proof['smooth_decoder_SHA256']
        binding=dict(scope=allocation['scope'],plan_SHA=PLAN,code_commit=commit,formal_updates_max=250,engineering_updates_max=4,
            V95_allocation_SHA256=sha(authority_path),allocation_SHA256=sha(allocation_path),
            only_phi_trainable=True,F8_S_authorized=True,only_decoder_factor_changed=True,Actor_previous_command_visible=True,
            P10_loss_weighting_unchanged=True,original_full_H40_Huber5mm=True,epsilon=proof['epsilon'],
            zero_head_is_raw_identity=False,cache_SHA256=data['cache_SHA256'],rows_SHA256=data['row_manifest_SHA256'],
            previous_actual64_path=str(previous),previous_actual64_SHA256=sha(previous),
            F6_actual_VISITS_path=str(visits),F6_actual_VISITS_SHA256=sha(visits),matched_B_actual_VISITS_SHA256=sha(b/'VISITS.jsonl'),
            F6_same_GPU_initial_parameter_fingerprint=initial['parameters'],
            decoder_source_SHA256=sha(code/'f7_bounded_decoder.py'),worker_SHA256=sha(code/'f7_head_train.py'),
            original_f6_head_SHA256=sha(code/'f6_gripper_head.py'),frozen_Control_component_identity=data['frozen_Control_provider_identity'],
            no_Control_optimizer_or_SLA_arrays_loaded=True,full_checkpoints=[0,25,50,100,250],
            formal_parent='NEW_ZERO_HEAD_NEW_ADAM',no_B_or_failed_head_parameters_or_Adam_inherited=True,no_automatic_continuation=True)
        write_once(out/'BINDING.json',binding);write_once(out/'GRANT.json',site)
        write_once(out/'ADMISSION_ACTUAL.json',dict(actual_formal_before=formal,formal_cap=7000,fixed_offline_cap=5700,
            fixed_offline_START_before=2184,fixed_offline_COMPLETE_before=2182,experience_components_separate=195,
            prior_jobs=jobs,all_prior_jobs_terminal=True,Hopper_A_reserved_seconds_before=reserved,new_reservation_seconds=1800,
            prior_conservative_total_GPU_seconds=upper,original_total_cap_seconds=320*3600,personal_scratch_df_raw=account,
            F8_role_additional250_not_REC_HEAD_or_B=True,REC_HEAD500_and_B4000_preserved=True,all_physical_controls_frozen=True))
        inputs=[code/'f7_bounded_decoder.py',code/'f7_head_train.py',code/'f6_gripper_head.py',cache/'CACHE.npz',cache/'ROWS.json',
                cache/'ACTUAL.json',previous,visits,b/'VISITS.jsonl',authority_path,allocation_path,proof_path,gate_path,
                root/'F8_S_INPUT_CUSTODY_ACTUAL.json',out/'BINDING.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in inputs:f.write(sha(p)+'  '+str(p)+'\n')
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slaf8shead250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select='+SELECT,'#PBS -l walltime=00:30:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code)+':'+oldpath),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'f7_head_train.py'),str(cache),str(out),'qualify']),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='F8_S_HEAD_QUALIFY_THEN_FRESH_FORMAL',run_id=out.name,code_commit=commit,
            formal_updates_max=250,engineering_updates=4,budget_seconds=1800,start=0,end=250,prior_upper_gpu_s=upper,
            binding_sha256=sha(out/'BINDING.json'),program_sha256=sha(script),inputs_sha256=sha(out/'INPUTS.sha256'))
        admission.H200=SELECT
        job=admission.admit(out,intent,script,'slaf8shead250',1800,site);state=native(job)
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F8_S_QUAL4_THEN_FRESH_FORMAL250_PBS_ACCEPTED_NOT_YET_QUALIFIED',
            job=job,state=state['job_state'],formal_updates_max=250,engineering_updates_max=4,code_commit=commit,
            binding_SHA256=sha(out/'BINDING.json'),no_auto_continuation=True))
        print(json.dumps(dict(job=job,state=state['job_state'],formal_max=250,engineering_max=4)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit')
    a=p.parse_args();submit(a.root,a.commit)
