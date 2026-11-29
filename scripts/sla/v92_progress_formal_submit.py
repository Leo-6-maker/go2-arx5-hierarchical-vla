"""Admit fresh-base F5 Treatment250 only after real qualified/cold terminal."""
import argparse,datetime,hashlib,json,math,os,shlex,statistics,subprocess,time
from pathlib import Path
from contextlib import closing
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE
from v92_progress import PLAN as F5


def submit(root,commit):
    import numpy as np
    assert os.getuid()==22182 and len(commit)==40
    out=root/'F5-TREATMENT-FORMAL-0000-0250-01';code=root/'CODE_F5_FORMAL_R1';qualified=root/'F5-PROGRESS-QUALIFICATION-01'
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile prior F5 formal identity; never duplicate'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        accepted=json.loads((qualified/'ACCEPTED_ACTUAL.json').read_bytes());job=native(accepted['job'])
        assert job['job_state']=='F'and job['Exit_status']==0 and job['Job_Owner'].split('@')[0]=='e1192548'
        qp=qualified/'QUALIFICATION.json';q=json.loads(qp.read_bytes())
        assert q['status']=='F5_REAL_H200_CALIBRATION_CONTROL2_AND_TREATMENT4_COLD_NEXT_PASS'and q['actual_engineering_updates']==10
        assert all(q['cold_checks'].values())and q['sampler_parity']['physical_parity_pass']
        control=json.loads((qualified/'CONTROL_MATCH_ACTUAL.json').read_bytes());assert control['formal_control_reuse']and all(control['checks'].values())
        coefficient=q['selected_lambda'];assert coefficient in(.03,.1,.3,1.)
        old=root/'F4-CONTROL-FORMAL-0000-0250-01';term=json.loads((old/'TERMINAL.json').read_bytes());assert term['actual_formal_updates']==250
        # Match every old actual training bank/key identity, not only a seed label.
        bank=np.load(root/'F0/PACKAGE/BANK2000.npy',allow_pickle=False,mmap_mode='r')
        keys=np.load(root/'F0/PACKAGE/RNG_KEYS2000.npy',allow_pickle=False,mmap_mode='r')
        visits=[json.loads(line)for line in(old/'ACTUAL_VISITS.jsonl').read_text().splitlines()]
        assert len(visits)==250
        for s,v in enumerate(visits):
            assert v['step']==s and v['FM_rows']==bank[s].tolist()
            assert v['slot_keys_SHA256']==hashlib.sha256(np.asarray(keys[s]).tobytes()).hexdigest()
        for name in ('v92_progress.py','v92_fast_worker.py','v92_perf_kernels.py','v92_physical_delta_aux.py','v91_sla_single_task.py','v9_math.py','v92_provider.py'):
            assert sha(code/name)==sha(root/'CODE_F5_Q1'/name),name
        for name in ('v92_fast_worker.py','v92_perf_kernels.py','v92_physical_delta_aux.py','v91_sla_single_task.py','v9_math.py','v92_provider.py'):
            assert sha(code/name)==sha(root/'CODE_F4_FORMAL_R1'/name),name
        a=json.loads((root/'AUTHORITY_ENGINEERING_UNCAPPED_ACTUAL.json').read_bytes());assert a['F5_plan']==F5 and a['engineering_aggregate_update_cap']is None
        assert a['actual_new_formal_updates']==750 and a['F4_actual']==500 and a['F5_formal_reserved_cap']==500 and not a['B_GPU_allowed']
        updates=[json.loads(line)for p in qualified.rglob('OPTIMIZER_INVOCATIONS.jsonl')for line in p.read_text().splitlines()]
        assert sum(x['kind']=='START'for x in updates)==sum(x['kind']=='COMPLETE'for x in updates)==10
        timing=[x['wall_seconds']for x in updates if x['kind']=='COMPLETE'and x['label']in('ENGINEERING','REFERENCE_NEXT')]
        assert len(timing)==3 and all(x>0 for x in timing)
        budget=max(3600,math.ceil((1.5*statistics.median(timing)*250+1800)/300)*300);assert budget<=21600
        before=a['Hopper_A_upper_seconds_before']+3600
        core_upper=math.ceil((time.time()-datetime.datetime.fromisoformat(json.loads((root/'AUTHORITY.json').read_bytes())['time_sgt']).timestamp())*2)
        combined=a['inherited_GPU_reservation_upper_seconds']+before+core_upper
        assert before+budget<=20*3600 and before+budget<=80*3600 and combined+budget<=320*3600
        assert time.time()+budget+600<datetime.datetime.fromisoformat(a['original_deadline_sgt']).timestamp()
        free=int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1])
        ck=json.loads((qualified/'TREATMENT/STEP0002/COMPLETE.json').read_bytes())
        output_need=sum(x['bytes']for x in ck['members'])+2*sum(x['bytes']for x in ck['members']if x['root_role']!='frozen')
        assert free>max(60*1024**3,output_need+20*1024**3)
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        authority=dict(status='F5_QUALIFIED_FORMAL250_WITH_EXACT_OLD_CONTROL_REUSE',F5_plan=F5,actual_new_engineering_updates=30,
            engineering_aggregate_cap=None,actual_new_formal_updates_before=750,F4_formal_actual=500,F5_formal_before=0,F5_reserved_total=500,
            old_Control250_reused=True,all250bank_and_slot_keys_match=True,new_formal_max=250,no_automatic500=True,
            qualified_job=accepted['job'],Hopper_A_before_s=before,combined_GPU_before_s=combined,core_continuous_upper_s=core_upper,
            budget_seconds=budget,storage_free_bytes=free,expected_checkpoint_bytes=output_need,original_storage_gate_bytes=60*1024**3)
        write_once(out/'AUTHORITY_ACTUAL.json',authority)
        binding=dict(plan=PLAN,F5_plan=F5,scope='V92_F5_FRESH_BASE_PROGRESS_FORMAL0_TO250',arm='TREATMENT',coefficient=coefficient,start_step=0,end_step=250,
            formal_updates_max=250,engineering_updates=0,parent_repo='haofuly/SLA_base',parent_revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',
            qualification=dict(path=str(qp),SHA256=sha(qp)),qualified_job=accepted['job'],fresh_official_base_Adam_EMA=True,
            engineering_state_never_parent=True,matched_Control_sha256=sha(old/'STEP0250/COMPLETE.json'),
            prelocked_registry_sha256=sha(root/'F5_REGISTRATION.json'),data_proof_SHA256=sha(root/'F5_PROGRESS_DATA/ACTUAL.json'),
            B64_micro64_prefetch2_originalFM_and_schedule=True,aux_CLOSE16_group4=True,checkpoints=[0,100,250],
            budget_seconds=budget,no_automatic_continuation=True,physics_ticks=0,code_commit=commit)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        files=[*sorted(code.glob('*.py')),out/'BINDING.json',out/'AUTHORITY_ACTUAL.json',qp,qualified/'CONTROL_MATCH_ACTUAL.json',
            root/'F5_REGISTRATION.json',root/'F5_PROGRESS_DATA/ACTUAL.json',*sorted((root/'F5_PROGRESS_DATA').glob('*.npy')),root/'F0/ACTUAL.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(f'{sha(p)}  {p}\n')
        wall=f'{budget//3600:02d}:{budget%3600//60:02d}:{budget%60:02d}'
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92f5sft250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime='+wall,'#PBS -m n','#PBS -r n',
            '#PBS -o '+str(out/'stdout.log'),'#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_progress_formal.py'),str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,F5_plan=F5,phase='FORMAL',run_id=out.name,start=0,end=250,formal_updates_max=250,engineering_updates=0,
            prior_upper_gpu_s=combined,budget_seconds=budget,binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),program_sha256=sha(script),code_commit=commit)
        jid=admit(out,intent,script,'slav92f5sft250',budget,grant);state=native(jid);assert state['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F5_REAL_FORMAL250_PBS_ACCEPTED_NOT_AN_ENDPOINT',job=jid,state=state['job_state'],PBS=state,
            coefficient=coefficient,formal_updates_max=250,engineering_updates=0,owner='e1192548',code_commit=commit,binding_SHA256=sha(out/'BINDING.json'),
            fresh_official_base_new_Adam=True,no_qualification_or_failed_weight_parent=True))
        print(json.dumps(dict(job=jid,state=state['job_state'],formal_max=250,coefficient=coefficient,budget_s=budget)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');submit(**vars(p.parse_args()))
