"""Admit one registered F4 arm after actual8 qualification; reuse PBS Journal."""
import argparse,datetime,json,math,os,shlex,statistics,subprocess,time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE
from v92_delta_formal import function_hashes


def submit(root,arm,commit):
    assert os.getuid()==22182 and len(commit)==40 and arm in('CONTROL','TREATMENT')
    coefficient=0. if arm=='CONTROL'else .1
    out=root/f'F4-{arm}-FORMAL-0000-0250-01';code=root/'CODE_F4_FORMAL_R1'
    qualification=root/'F4-DELTA-QUALIFICATION-01';qualified_code=root/'CODE_F4_DELTA_Q1'
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile accepted/unknown arm, never duplicate'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        accepted=json.loads((qualification/'ACCEPTED_ACTUAL.json').read_bytes());previous=native(accepted['job'])
        assert previous['job_state']=='F'and previous['Exit_status']==0
        qp=qualification/'QUALIFICATION.json';q=json.loads(qp.read_bytes())
        assert q['status']=='F4_REAL8_BOTH_ARMS_SAMPLER_PARITY_FULL_COLD_NEXT_PASS'and q['actual_engineering_updates']==8
        assert q['sampler_parity']['physical_parity_pass']and all(all(c.values())for c in q['cold_checks'].values())
        for name in('CONTROL','TREATMENT'):
            ledger=[json.loads(x)for x in(qualification/name/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
            assert sum(x['kind']=='START'for x in ledger)==sum(x['kind']=='COMPLETE'for x in ledger)==4
        if arm=='TREATMENT':
            first=root/'F4-CONTROL-FORMAL-0000-0250-01'
            old=native(json.loads((first/'ACCEPTED_ACTUAL.json').read_bytes())['job'])
            assert old['job_state']=='F'and old['Exit_status']==0
            assert json.loads((first/'TERMINAL.json').read_bytes())['actual_formal_updates']==250
        authority=root/f'F4_{arm}_FORMAL_AUTHORITY.json';a=json.loads(authority.read_bytes())
        assert a['plan']==PLAN and a['actual_engineering_updates']==20 and a['A_engineering_cap']==32
        assert a['actual_formal_updates']==(250 if arm=='CONTROL'else 500)
        assert a['repair_formal_updates_before']==(0 if arm=='CONTROL'else 250)and a['repair_formal_total_cap']==1000
        assert not a['B_GPU_allowed']and not a['A_FAST_USABLE_ALREADY_DELIVERED']
        registry=root/'F4_PHYSICAL_DELTA_MATCHED_REGISTRY.json';s=json.loads(registry.read_bytes())
        assert s['arms'][arm]==coefficient and s['formal_first_steps_each']==250 and s['formal_total_cap']==1000
        proof=root/'F4_FORMAL_PREFETCH_CPU_ACTUAL.json';cpu=json.loads(proof.read_bytes())
        assert cpu['status']=='REAL3_BANK_BATCHES_PREFETCHED_FM64_AUX4_EQUAL_QUALIFIED_DIRECT_INPUT_CPU'
        assert cpu['old_source_SHA256']==sha(qualified_code/'v92_delta_training.py')
        assert cpu['new_source_SHA256']==sha(code/'v92_delta_training.py')and len(cpu['checks'])==3
        actual=function_hashes(code/'v92_delta_training.py');reference=function_hashes(qualified_code/'v92_delta_training.py')
        for name,value in cpu['unchanged_neural_kernel_function_SHA256'].items():assert actual[name]==reference[name]==value
        for name in('v91_sla_single_task.py','v9_math.py','v92_perf_kernels.py','v92_fast_worker.py','v92_physical_delta_aux.py'):
            assert sha(code/name)==sha(qualified_code/name),name
        # Use measured compiled engineering timings, excluding the cold replay
        # whose first invocation may include compilation. Save/init margin is
        # deliberately separate and conservative.
        rows=[json.loads(x)for x in(qualification/arm/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
        timing=[x['wall_seconds']for x in rows if x['kind']=='COMPLETE'and x['label']!='COLD_NEXT']
        assert len(timing)==3 and all(x>0 for x in timing)
        budget=max(3600,math.ceil((1.5*statistics.median(timing)*250+1800)/300)*300)
        assert budget<=21600 and a['Hopper_A_reserved_upper_before_seconds']+budget<=20*3600
        assert a['combined_GPU_upper_before_seconds']+budget<=320*3600
        assert a['new_Hopper_reserved_upper_before_seconds']+budget<=80*3600
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        free=int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1])
        assert free>(100 if arm=='CONTROL'else 60)*1024**3
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,scope='V92_F4_FRESH_BASE_MATCHED_FORMAL0_TO250',arm=arm,coefficient=coefficient,
            start_step=0,end_step=250,formal_updates_max=250,engineering_updates=0,
            parent_repo='haofuly/SLA_base',parent_revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',
            qualification=dict(path=str(qp),SHA256=sha(qp)),qualified_job=accepted['job'],
            fresh_official_base_Adam_EMA=True,engineering_state_never_parent=True,
            registry_SHA256=sha(registry),CPU_prefetch_SHA256=sha(proof),authority_SHA256=sha(authority),
            data_F0_SHA256=sha(root/'F0/ACTUAL.json'),auxiliary_proof_SHA256=sha(root/'F4_PHYSICAL_DELTA_DATA/ACTUAL.json'),
            unchanged_neural_kernel_functions=cpu['unchanged_neural_kernel_function_SHA256'],
            original_B64_bank_noise_dropout_optimizer_LR_unchanged=True,microbatch=64,prefetch_depth=2,
            checkpoints=[0,100,250],budget_seconds=budget,budget_derived_from_real_qualification_seconds=timing,
            no_automatic_continuation=True,physics_ticks=0,code_commit=commit)
        write_once(out/'BINDING.json',binding)
        oldpath=shlex.split(next(l for l in TEMPLATE.read_text().splitlines()if l.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        files=[*sorted(code.glob('*.py')),out/'BINDING.json',qp,authority,registry,proof,root/'F0/ACTUAL.json',
            root/'F4_PHYSICAL_DELTA_DATA/ACTUAL.json',*sorted((root/'F4_PHYSICAL_DELTA_DATA').glob('*.npy'))]
        with(out/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(f'{sha(p)}  {p}\n')
        wall=f'{budget//3600:02d}:{budget%3600//60:02d}:{budget%60:02d}'
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92delta250',
            '#PBS -P CFP04-CF-007','#PBS -q auto','#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB',
            '#PBS -l walltime='+wall,'#PBS -m n','#PBS -r n','#PBS -o '+str(out/'stdout.log'),
            '#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_delta_formal.py'),str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='FORMAL',run_id=out.name,arm=arm,start=0,end=250,
            formal_updates_max=250,engineering_updates=0,prior_upper_gpu_s=a['combined_GPU_upper_before_seconds'],
            budget_seconds=budget,binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),
            program_sha256=sha(script),code_commit=commit)
        job=admit(out,intent,script,'slav92delta250',budget,grant);row=native(job);assert row['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F4_MATCHED_FRESH_BASE_FORMAL250_PBS_ACCEPTED_NOT_ENDPOINT',
            job=job,state=row['job_state'],arm=arm,coefficient=coefficient,owner='e1192548',project='CFP04-CF-007',
            PBS=row,formal_updates_max=250,binding_SHA256=sha(out/'BINDING.json'),code_commit=commit,
            qualification_weights_or_optimizer_not_parent=True,automatic_continuation=False))
        print(json.dumps(dict(job=job,state=row['job_state'],arm=arm,formal_max=250,budget_seconds=budget)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('arm',choices=('CONTROL','TREATMENT'))
    p.add_argument('commit');submit(**vars(p.parse_args()))
