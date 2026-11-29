"""Admit only fresh-base0→250 after actual F1 pass and closed PBS owner.

Uses the existing held admit/Journal, no additional scheduler. This file's
presence is preparation; failed or running qualification cannot release it.
"""
import argparse,datetime,json,os,shlex,subprocess,time
from contextlib import closing
from pathlib import Path
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE

def submit(root,qualification,code_commit):
    assert os.getuid()==22182 and len(code_commit)==40
    # Observed qualification steady update26s plus19.02GB complete saves:
    # reserve3h for250 updates and3 full checkpoints, rather than a tight2h.
    capsule=root/'F2-FORMAL-0000-0250-01';budget=10800;code=root/'CODE_FORMAL'
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not capsule.exists(),'Reconcile existing formal identity; no repeat'
        accepted=json.loads((qualification/'ACCEPTED_ACTUAL.json').read_bytes());prior=native(accepted['job'])
        assert prior['job_state']=='F'and prior['Exit_status']==0 and prior['Job_Owner'].split('@')[0]=='e1192548'
        qp=qualification/'QUALIFICATION.json';q=json.loads(qp.read_bytes())
        assert q['job']==accepted['job']and q['status']=='REAL_H200_FULL_SLA_BASE_TARGET_FM_GRADIENT_4OPT_COLD_RESTORE_NEXT_AND_H40_PASS'
        assert q['actual_engineering_optimizer_invocations']==4 and all(q['next_step_comparison'].values())
        rows=[json.loads(l)for l in(qualification/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
        assert len([r for r in rows if r['kind']=='COMPLETE'])==4 and len([r for r in rows if r['kind']=='START'])==4
        jobs=subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split();assert not jobs
        authority=json.loads((root/'FORMAL_AUTHORITY.json').read_bytes())
        assert authority['plan']==PLAN and authority['new_engineering_actual']==4 and authority['new_formal_actual']==0
        assert authority['formal_A_fast_remaining']==1000 and authority['inherited_reservation_upper_seconds']==572400+7200
        assert authority['inherited_reservation_upper_seconds']+budget<320*3600
        assert time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        teacher=json.loads((root/'F0/PACKAGE/TEACHER_FEASIBILITY.json').read_bytes());assert len(teacher['episodes'])==20
        assert all(r['original_mode']=='M_FREE'and r['original_task_success']and r['lift_m']>=.02 and r['hold_s']>=1 and r['base_directional_motion_m']>=.08 for r in teacher['episodes'])
        package=json.loads((root/'F0/ACTUAL.json').read_bytes());assert package['examples']==1419
        for row in package['manifest_files']:assert sha(root/'F0/PACKAGE'/row['file'])==row['sha256']
        free=int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1]);assert free>80*1024**3
        grant=project_grant(budget);capsule.mkdir(mode=0o700);write_once(capsule/'GRANT.json',grant)
        binding=dict(plan=PLAN,phase='FORMAL',scope='V92_A_SLA_FAST_FRESH_BASE0_TO250',parent_repo='haofuly/SLA_base',
            parent_revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',start_step=0,end_step=250,formal_updates_max=250,engineering_updates=0,
            qualification_receipt=dict(path=str(qp),sha256=sha(qp)),qualification_job=accepted['job'],
            data_sha256=sha(root/'F0/ACTUAL.json'),asset_sha256=sha(root/'ASSET_SITE_READY.json'),authority_sha256=sha(root/'FORMAL_AUTHORITY.json'),
            teacher_feasibility_sha256=sha(root/'F0/PACKAGE/TEACHER_FEASIBILITY.json'),
            schedule='WARMUP100_FIXED_COSINE2000',effective_batch=64,microbatch=8,FM_only=True,state_dropout=.25,EMA=.999,
            checkpoints=[0,100,250],new_Adam=True,engineering_weights_or_optimizer_not_loaded=True,code_commit=code_commit,
            endpoint_is_not_task_success=True,automatic_continuation=False,remaining_course_steps_after_segment=750,WBC_changes=0,physics_ticks=0)
        write_once(capsule/'BINDING.json',binding)
        oldpath=shlex.split(next(l for l in TEMPLATE.read_text().splitlines()if l.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),oldpath])
        files=[*sorted(code.glob('*.py')),capsule/'BINDING.json',root/'FORMAL_AUTHORITY.json',root/'F0/ACTUAL.json',root/'ASSET_SITE_READY.json',qp]
        with(capsule/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(f'{sha(p)}  {p}\n')
        script=capsule/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92fast250','#PBS -P CFP04-CF-007','#PBS -q auto',
            '#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB','#PBS -l walltime=03:00:00','#PBS -m n','#PBS -r n',
            '#PBS -o '+str(capsule/'stdout.log'),'#PBS -e '+str(capsule/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(capsule)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PBS_SERVER=hopper-m-02','export PYTHONPATH='+shlex.quote(paths),
            'sha256sum --status -c INPUTS.sha256','exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_fast_worker.py'),'formal',str(root),str(capsule)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='FORMAL',run_id=capsule.name,start=0,end=250,parent='OFFICIAL_SLA_BASE',prior_upper_gpu_s=authority['inherited_reservation_upper_seconds'],
            budget_seconds=budget,binding_sha256=sha(capsule/'BINDING.json'),program_sha256=sha(script),inputs_sha256=sha(capsule/'INPUTS.sha256'),code_commit=code_commit)
        job=admit(capsule,intent,script,'slav92fast250',budget,grant);current=native(job)
        assert current['job_state']in('Q','R','H')and current['Job_Owner'].split('@')[0]=='e1192548'
        write_once(capsule/'ACCEPTED_ACTUAL.json',dict(job=job,state=current['job_state'],owner='e1192548',project='CFP04-CF-007',
            code_commit=code_commit,binding_sha256=sha(capsule/'BINDING.json'),expected_end_step=250,formal_updates_max=250,PBS=current))
        print(json.dumps(dict(job=job,state=current['job_state'],phase='FORMAL_0_TO250')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('qualification',type=Path);p.add_argument('code_commit');submit(**vars(p.parse_args()))
