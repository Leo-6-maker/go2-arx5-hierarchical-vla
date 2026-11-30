"""Admit one approved D8 qualification4->fresh250 via the existing owner/PBS Journal."""
import argparse,datetime,json,math,os,shlex,subprocess,time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,project_grant,native
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v91_runtime_audit import sha
from v92_fast_submit import RUNTIME,TEMPLATE
import v6_dual_source_submit as admission

PLAN='a816f0a36885347155cc8283438271321ba737e9'
SELECT='1:ngpus=1:gpu_model=H200:ncpus=4:mem=16GB'


def submit(root,commit):
    assert os.getuid()==22182
    with closing(OwnerLock(root/'SUBMIT.lock')):
        allocation=root/'V94_USER_BUNDLED_ALLOCATION_ACTUAL.json';authority=json.loads(allocation.read_bytes())
        assert authority['actual_grant']and authority['approved_plan_SHA']==PLAN
        assert authority['active_caps']['base_formal']==6750 and authority['active_caps']['fixed_offline']==5520
        grant_path=root/'D8_USER_ALLOCATION_ACTUAL.json';grant=json.loads(grant_path.read_bytes())
        assert grant['actual_grant']and grant['scope']=='SLA_V94_D8_DATA_ONLY_HEAD250'
        assert grant['formal_updates_max']==250 and grant['offline_components_max']==420 and grant['planned_components']==418
        assert grant['V94_allocation_SHA256']==sha(allocation)and grant['only_data_mixture_changed']
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        logical=root/'D8-QUAL4-FORMAL250-01';assert not logical.exists()and not logical.is_symlink()
        formal=0;reserved=0;observed=[]
        for p in root.glob('*/ACCEPTED_ACTUAL.json'):
            job=json.loads(p.read_bytes())['job'];assert job not in observed;observed.append(job)
            j=native(job);assert j['job_state']=='F'and j['Job_Owner'].split('@')[0]=='e1192548'and j['project']=='CFP04-CF-007'
            h,m,s=map(int,j['Resource_List']['walltime'].split(':'));reserved+=h*3600+m*60+s
            terminal=p.parent/'TERMINAL.json'
            if terminal.exists():
                v=json.loads(terminal.read_bytes());formal+=v.get('actual_formal_updates',v.get('formal_updates',0))
        assert formal==2000 and formal+250+500+4000==6750
        assert reserved+1800<=20*3600
        original=json.loads((root/'AUTHORITY.json').read_bytes())
        upper=572400+reserved+math.ceil(2*(time.time()-datetime.datetime.fromisoformat(original['time_sgt']).timestamp()))
        assert upper+1800<=320*3600
        account=subprocess.check_output(['/usr/bin/df','-B1','/scratch/e1192548'],text=True);parts=account.splitlines()[-1].split()
        assert int(parts[-5])==1024**4 and int(parts[-3])>60*1024**3
        deadline=datetime.datetime.fromisoformat(authority['active_caps']['deadline_sgt']).timestamp();assert time.time()+2400<deadline
        data=root/'D8_INPUTS_01';proof=json.loads((data/'ACTUAL.json').read_bytes())
        assert sha(data/'ACTUAL.json')==grant['input_admission_SHA256']
        assert proof['rows']==456 and proof['train_rows']==354 and proof['inverse_all_supported_points_pass']
        assert proof['total_role_components_reserved']==418 and proof['new_cache_components_COMPLETE']==192
        assert sha(data/'CACHE.npz')==proof['cache_SHA256']and sha(data/'ROWS.json')==proof['row_manifest_SHA256']
        assert sha(data/'BATCHES.json')==proof['BATCHES_SHA256']
        baseline=root/'F7-B-QUAL4-FORMAL250-01';q=json.loads((baseline/'QUALIFICATION.json').read_bytes())
        assert q['all_finite']and q['actual_restored_state_exact']and q['next_loss_abs_difference']<1e-5
        site=project_grant(1800)
        parent=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-d8-head-20261130-01')
        parent.mkdir(mode=0o700,exist_ok=True);assert parent.stat().st_uid==os.getuid()and parent.stat().st_dev==Path('/scratch/e1192548').stat().st_dev
        out=parent/logical.name;assert not out.exists();out.mkdir(mode=0o700);logical.symlink_to(out,target_is_directory=True)
        code=root/'CODE_D8_HEAD_01';f6=json.loads((root/'F6-A-QUAL4-FORMAL250-01/INITIAL.json').read_bytes())
        assert sha(code/'f7_bounded_decoder.py')=='c4e342e4406902c4956a34e48f91043bb88c1729dff495c81e55ac37de6c8002'
        binding=dict(scope=grant['scope'],plan_SHA=PLAN,code_commit=commit,formal_updates_max=250,engineering_updates_max=4,
            allocation_SHA256=sha(grant_path),V94_allocation_SHA256=sha(allocation),only_phi_trainable=True,
            Actor_previous_command_visible=True,only_data_mixture_changed=True,
            cache_SHA256=proof['cache_SHA256'],rows_SHA256=proof['row_manifest_SHA256'],D8_BATCHES_SHA256=proof['BATCHES_SHA256'],
            decoder_source_SHA256=sha(code/'f7_bounded_decoder.py'),worker_SHA256=sha(code/'f7_head_train.py'),original_f6_head_SHA256=sha(code/'f6_gripper_head.py'),
            F6_same_GPU_initial_parameter_fingerprint=f6['parameters'],
            frozen_Control_component_identity=proof['frozen_Control_provider_identity'],formal_parent='NEW_ZERO_HEAD_NEW_ADAM',
            matched_B_parameter_or_Adam_inherited=False,no_Control_optimizer_or_SLA_arrays_loaded=True,
            full_checkpoints=[0,25,50,100,250],no_automatic_continuation=True)
        write_once(out/'BINDING.json',binding);write_once(out/'GRANT.json',site)
        write_once(out/'ADMISSION_ACTUAL.json',dict(actual_formal_before=formal,prior_jobs=observed,prior_upper_gpu_seconds=upper,
            Hopper_A_reserved_seconds_before=reserved,new_reservation_seconds=1800,original_A_cap_seconds=72000,
            formal_role='APPROVED_BUNDLE_II_D8_250_OF_ADDITIONAL750',RECAP_head500_preserved=True,B4000_preserved_locked_until_A_GATE=True,
            fixed_offline_attempts_before=1959,fixed_offline_COMPLETE_before=1957,known_prevalidation_rejection1=True,legacy_unknown1=True,
            total_D8_role_max420=True,planned_actual_D8_components418=True,personal_scratch_df_raw=account))
        inputs=[code/'f7_bounded_decoder.py',code/'f7_head_train.py',code/'f6_gripper_head.py',
            data/'CACHE.npz',data/'ROWS.json',data/'BATCHES.json',data/'ACTUAL.json',grant_path,allocation,out/'BINDING.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in inputs:f.write(sha(p)+'  '+str(p)+'\n')
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slad8head250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select='+SELECT,'#PBS -l walltime=00:30:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.10 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(str(code)+':'+oldpath),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'f7_head_train.py'),str(data),str(out),'qualify']),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='D8_DATA_ONLY_QUALIFY_THEN_FRESH_HEAD250',run_id=out.name,code_commit=commit,formal_updates_max=250,
            engineering_updates=4,budget_seconds=1800,start=0,end=250,prior_upper_gpu_s=upper,binding_sha256=sha(out/'BINDING.json'),
            program_sha256=sha(script),inputs_sha256=sha(out/'INPUTS.sha256'))
        admission.H200=SELECT;job=admission.admit(out,intent,script,'slad8head250',1800,site);current=native(job)
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='D8_CONDITIONAL_QUAL4_THEN_FRESH_FORMAL250_PBS_ACCEPTED_NOT_QUALIFIED',
            job=job,state=current['job_state'],formal_updates_max=250,engineering_updates_max=4,code_commit=commit,binding_SHA256=sha(out/'BINDING.json'),no_auto_continuation=True))
        print(json.dumps(dict(job=job,state=current['job_state'],formal_max=250,engineering_max=4)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');a=p.parse_args();submit(a.root,a.commit)
