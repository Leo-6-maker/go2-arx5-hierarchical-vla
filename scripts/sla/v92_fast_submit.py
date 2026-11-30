"""Use the existing held PBS admit/Journal; one target-only qualification.

No new resource scheduler. Reconcile existing jobs before reserving4 updates;
unknown qsub is retained for explicit PBS readback, never automatically replayed.
"""
import argparse,datetime,json,os,shlex,subprocess,time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha

PLAN='3af4c69f74f1e907bc520fc32655918d72cfdd48'
RUNTIME=Path('/scratch/e1192548/Projects/GR00T-WBC/runs/WM02/sla-core-hopper-v1-custody-20261121-01/sla-core-hopper-v1-runtime-20261121-01/runtime.verified')
TEMPLATE=Path('/hpctmp/e1192548/SLA-HOPPER-ARX5-V6-20261126-01/v71-fe-night-repair.iy5odsq1/SEGMENT-5000/job.pbs')

def submit(root,code_commit,attempt='01'):
    assert len(code_commit)==40 and os.getuid()==22182 and os.environ['USER']=='e1192548'
    capsule=root/('F1-QUALIFICATION-'+attempt);budget=3600
    code=root/('CODE'if attempt=='01'else'CODE_R2')
    authority_path=root/('AUTHORITY.json'if attempt=='01'else'AUTHORITY_R2.json')
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not capsule.exists(),'Existing qualification intent/capsule must be reconciled, no duplicate'
        jobs=subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True,timeout=30).split()
        assert not jobs,'Healthy or unknown PBS job owner exists'
        authority=json.loads(authority_path.read_bytes());assert authority['plan']==PLAN
        if attempt=='02':
            prior=root/'F1-QUALIFICATION-01';first=json.loads((prior/'JOB.json').read_bytes());old=native(first['job'])
            assert old['job_state']=='F'and old['Job_Owner'].split('@')[0]=='e1192548'
            assert(prior/'FAILURE.json').exists()and not(prior/'OPTIMIZER_INVOCATIONS.jsonl').exists()
            assert authority['inherited_reservation_upper_seconds']==572400+3600
        assert authority['new_engineering_actual']==0 and authority['engineering_A_remaining']==32
        assert authority['old_actual']==dict(formal=10100,engineering=26,student=46,recovery=17)
        assert authority['new_formal_actual']==0 and not authority['B_GPU_allowed']
        assert authority['inherited_reservation_upper_seconds']+budget<=320*3600
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        assert(root/'ASSET_SITE_READY.json').exists()
        package=root/'F0/PACKAGE';proof=json.loads((root/'F0/ACTUAL.json').read_bytes())
        assert proof['examples']==1419 and proof['teacher20_actual_success']
        for row in proof['manifest_files']:assert sha(package/row['file'])==row['sha256']
        available=int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1]);assert available>80*1024**3
        capsule.mkdir(mode=0o700);grant=project_grant(budget);assert grant['account']=='e1192548'
        write_once(capsule/'GRANT.json',grant)
        binding=dict(plan=PLAN,scope='V92_A_SLA_FAST_FULL_TARGET_ENGINEERING_4_REAL_OPTIMIZER_INVOCATIONS',
            parent_repo='haofuly/SLA_base',parent_revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',data_sha256=sha(root/'F0/ACTUAL.json'),
            asset_receipt_sha256=sha(root/'ASSET_SITE_READY.json'),formal_updates=0,engineering_updates_max=4,
            cold_restore_witness_counts_as_actual_update=True,logical_end_saved=2,reference_and_restored_next_logical_step=3,
            effective_batch=64,microbatch=8,trainable=['Expert','target_IO','VLM_LoRA'],frozen=['nonLoRA_VLM','SigLIP'],
            loss='FM_ONLY_32CH_VALID_TIME',schedule='100_WARMUP_2K_COSINE',state_dropout=.25,EMA=.999,
            new_formal_initialization='FRESH_OFFICIAL_BASE_NEVER_ENGINEERING_STATE',authority_sha256=sha(authority_path),
            code_commit=code_commit,budget_seconds=budget,offline_deployment_generations_max=1,WBC_changes=0,physics_ticks=0)
        write_once(capsule/'BINDING.json',binding)
        # Reuse the exact known training runtime; prepend only the new task and
        # pinned upstream source. No old task's inputs, parent or optimizer load.
        oldline=next(l for l in TEMPLATE.read_text().splitlines()if l.startswith('export PYTHONPATH='));oldpath=shlex.split(oldline.split('=',1)[1])[0]
        path=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        paths=[*sorted(code.glob('*.py')),capsule/'BINDING.json',authority_path,root/'ASSET_SITE_READY.json',root/'F0/ACTUAL.json']
        with(capsule/'INPUTS.sha256').open('x')as f:
            for p in paths:f.write(f'{sha(p)}  {p}\n')
        lines=['#!/bin/bash -l','#PBS -N slav92sftqual','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(capsule/'stdout.log'),'#PBS -e '+str(capsule/'stderr.log'),'set -euo pipefail','umask 077',
            'cd '+shlex.quote(str(capsule)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(path),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_fast_worker.py'),'qualify',str(root),str(capsule)])]
        script=capsule/'job.pbs';script.open('x').write('\n'.join(lines)+'\n');subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,run_id=capsule.name,expected_save_step=2,engineering_updates_max=4,formal_updates=0,
            prior_upper_gpu_s=authority['inherited_reservation_upper_seconds'],budget_seconds=budget,
            binding_sha256=sha(capsule/'BINDING.json'),inputs_sha256=sha(capsule/'INPUTS.sha256'),program_sha256=sha(script),code_commit=code_commit)
        job=admit(capsule,intent,script,'slav92sftqual',budget,grant)
        current=native(job);assert current['job_state']in('Q','R','H')and current['Job_Owner'].split('@')[0]=='e1192548'
        write_once(capsule/'ACCEPTED_ACTUAL.json',dict(job=job,owner='e1192548',project='CFP04-CF-007',state=current['job_state'],
            expected_end='4_ENGINEERING_INVOCATIONS_COLD_RESTORE_H40; NO_FORMAL_AUTO_START',code_commit=code_commit,
            binding_sha256=sha(capsule/'BINDING.json'),PBS=current,monotonic=time.monotonic()))
        print(json.dumps(dict(job=job,state=current['job_state'],capsule=str(capsule))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('code_commit');p.add_argument('--attempt',choices=('01','02'),default='01');submit(**vars(p.parse_args()))
