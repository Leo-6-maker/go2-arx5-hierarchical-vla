"""Conditional F7-B engineering4->fresh head250 job through the current PBS Journal."""
import argparse,datetime,json,math,os,shlex,subprocess,time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,project_grant,native
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
import v6_dual_source_submit as admission
from v92_fast_submit import RUNTIME,TEMPLATE
from v91_runtime_audit import sha

PLAN='00e59ac565d75b79f5e74899619540e61a30ee5f'
SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=16GB'


def submit(root,commit):
    assert os.getuid()==22182
    with closing(OwnerLock(root/'SUBMIT.lock')):
        a=root/'F7_B_USER_ALLOCATION_ACTUAL.json';grant=json.loads(a.read_bytes())
        assert grant['actual_grant'] and grant['scope']=='SLA_V93_F7_B_ACTUAL_PREVIOUS_COMMAND_HEAD250'
        assert grant['formal_head_updates_max']==250 and grant['new_offline_component_calls_max']==180
        assert grant['no_automatic_continuation'] and grant['plan_SHA']==PLAN
        v94_path=root/'V94_USER_BUNDLED_ALLOCATION_ACTUAL.json'
        v94=json.loads(v94_path.read_bytes())
        assert sha(v94_path)==grant['V94_allocation_SHA256'] and v94['actual_grant']
        assert v94['approved_plan_SHA']=='a816f0a36885347155cc8283438271321ba737e9'
        assert v94['active_caps']['base_formal']==6750 and v94['active_caps']['fixed_offline']==5520
        decision=root/'F7_A_DECISION_BEFORE_B_ACTUAL.json'
        assert sha(decision)==grant['actual_state_gap_proof_SHA256']
        evidence=json.loads(decision.read_bytes())
        assert evidence['technical_qualification']['all_finite']and not evidence['results']['250']['all_necessary_pass']
        assert evidence['actual_command_measured_gap']['HOLD']['actual_command_measured_width_gap_mean_mm']>1.
        prior=json.loads((root/'F7-A-QUAL4-FORMAL250-01/TERMINAL.json').read_bytes())
        assert prior['actual_formal_updates']==250 and prior['actual_engineering_updates']==4
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        logical=root/'F7-B-QUAL4-FORMAL250-01';assert not logical.exists()and not logical.is_symlink()
        cache=root/'F6_CACHE_01';data=json.loads((cache/'ACTUAL.json').read_bytes())
        assert data['rows']==360 and data['component_COMPLETE']==672
        assert sha(cache/'CACHE.npz')==data['cache_SHA256'] and sha(cache/'ROWS.json')==data['row_manifest_SHA256']
        sidecar=root/'F7_INPUTS_01';cpu=json.loads((sidecar/'CPU_READBACK.json').read_bytes());previous=sidecar/'PREVIOUS_ACTUAL64.npy'
        assert sha(previous)==cpu['previous_actual64_SHA256'] and cpu['inverse_all_supported_points_pass']
        assert cpu['sampler_all250_F6_actual_batches_exact']and cpu['Actor_last_feature_neutral_zero']
        reserved=0
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            j=native(json.loads(p.read_bytes())['job']);assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'and j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));reserved+=h*3600+m*60+s
        assert reserved+1800<=20*3600
        original=json.loads((root/'AUTHORITY.json').read_bytes())
        core_upper=math.ceil(2*(time.time()-datetime.datetime.fromisoformat(original['time_sgt']).timestamp()))
        combined=572400+reserved+core_upper
        assert combined+1800<=320*3600 and reserved+1800<=80*3600
        account=subprocess.check_output(['/usr/bin/df','-B1','/scratch/e1192548'],text=True);fields=account.splitlines()[-1].split()
        assert int(fields[-5])==1024**4 and int(fields[-3])>60*1024**3
        deadline=datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp();assert time.time()+2400<deadline
        site=project_grant(1800)
        parent=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-f7-b-head-20261130-01')
        parent.mkdir(mode=0o700,exist_ok=True);assert parent.stat().st_uid==os.getuid()and parent.stat().st_dev==Path('/scratch/e1192548').stat().st_dev
        out=parent/logical.name;assert not out.exists();out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        code=root/'CODE_F7_B_HEAD_01';old=root/'F6-A-QUAL4-FORMAL250-01'
        visits=old/'VISITS.jsonl';initial=json.loads((old/'INITIAL.json').read_bytes())
        assert sha(code/'f7_bounded_decoder.py')==cpu['decoder_source_SHA256']
        binding=dict(scope=grant['scope'],plan_SHA=PLAN,code_commit=commit,formal_updates_max=250,engineering_updates_max=4,
            governing_plan_SHA=v94['approved_plan_SHA'],V94_allocation_SHA256=sha(v94_path),
            only_phi_trainable=True,F7_B_authorized=True,Actor_previous_command_visible=True,allocation_SHA256=sha(a),cache_SHA256=data['cache_SHA256'],rows_SHA256=data['row_manifest_SHA256'],
            previous_actual64_path=str(previous),previous_actual64_SHA256=sha(previous),
            F6_actual_VISITS_path=str(visits),F6_actual_VISITS_SHA256=sha(visits),
            F6_same_GPU_initial_parameter_fingerprint=initial['parameters'],
            decoder_source_SHA256=sha(code/'f7_bounded_decoder.py'),worker_SHA256=sha(code/'f7_head_train.py'),
            original_f6_head_SHA256=sha(code/'f6_gripper_head.py'),
            frozen_Control_component_identity=data['frozen_Control_provider_identity'],no_Control_optimizer_or_SLA_arrays_loaded=True,
            full_checkpoints=[0,25,50,100,250],formal_parent='NEW_ZERO_HEAD_NEW_ADAM',no_automatic_continuation=True)
        write_once(out/'BINDING.json',binding);write_once(out/'GRANT.json',site)
        write_once(out/'ADMISSION_ACTUAL.json',dict(prior_upper_gpu_seconds=combined,new_reservation_seconds=1800,
            Hopper_A_reserved_seconds_before=reserved,original_A_cap_seconds=72000,personal_scratch_df_raw=account,
            formal_role_reallocation=dict(from_role='A_FAST_REMAINING250_AFTER_F7_A',F7_steps=250,remaining=0),
            fixed_offline_existing_attempts_and_A_reserved_before=1587,F7_max_new_components=180))
        inputs=[code/'f7_bounded_decoder.py',code/'f7_head_train.py',code/'f6_gripper_head.py',cache/'CACHE.npz',cache/'ROWS.json',
            cache/'ACTUAL.json',previous,sidecar/'CPU_READBACK.json',visits,a,v94_path,decision,out/'BINDING.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in inputs:f.write(sha(p)+'  '+str(p)+'\n')
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slaf7bhead250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select='+SELECT,'#PBS -l walltime=00:30:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code)+':'+oldpath),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'f7_head_train.py'),str(cache),str(out),'qualify']),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='F7_B_HEAD_QUALIFY_THEN_FORMAL',run_id=out.name,code_commit=commit,formal_updates_max=250,
            governing_plan_SHA=v94['approved_plan_SHA'],V94_allocation_SHA256=sha(v94_path),
            engineering_updates=4,budget_seconds=1800,start=0,end=250,prior_upper_gpu_s=combined,
            binding_sha256=sha(out/'BINDING.json'),program_sha256=sha(script),inputs_sha256=sha(out/'INPUTS.sha256'))
        admission.H200=SELECT
        job=admission.admit(out,intent,script,'slaf7bhead250',1800,site);state=native(job)
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F7_B_CONDITIONAL_QUAL4_THEN_FRESH_FORMAL250_PBS_ACCEPTED_NOT_QUALIFIED',
            job=job,state=state['job_state'],formal_updates_max=250,engineering_updates_max=4,code_commit=commit,
            binding_SHA256=sha(out/'BINDING.json'),no_auto_continuation=True))
        print(json.dumps(dict(job=job,state=state['job_state'],formal_max=250,engineering_max=4)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');a=p.parse_args();submit(a.root,a.commit)
