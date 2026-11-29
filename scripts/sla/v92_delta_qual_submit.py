"""Existing held PBS admission for the preregistered F4 max8 qualification."""
import argparse,datetime,json,os,shlex,subprocess,time
from pathlib import Path
from contextlib import closing
from hopper_pbs import PBS,native,project_grant
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from v6_dual_source_submit import admit
from v91_runtime_audit import sha
from v92_fast_submit import PLAN,RUNTIME,TEMPLATE


def submit(root,commit):
    assert os.getuid()==22182 and len(commit)==40
    out=root/'F4-DELTA-QUALIFICATION-01';code=root/'CODE_F4_DELTA_Q1';budget=3600
    with closing(OwnerLock(root/'SUBMIT.lock')):
        assert not out.exists(),'Reconcile existing or unknown F4 qualification; do not duplicate'
        assert not subprocess.check_output([str(PBS/'qselect'),'-q','@hopper-m-02','-u','e1192548'],text=True).split()
        old=native('740303.hopper-m-02');assert old['job_state']=='F'and old['Exit_status']==0
        usage=root/'USAGE_AFTER_MECHANISM_ACTUAL.json';u=json.loads(usage.read_bytes())
        assert u['new_formal_updates']==250 and u['new_engineering_updates']==12 and u['A_engineering_remaining']==20
        assert u['fixed_offline_attempts_charged']==112 and 112+2<=1800
        assert u['combined_reservation_upper_seconds']+budget<=320*3600
        assert u['Hopper_A_reserved_upper_seconds']+budget<=20*3600
        assert 12+8<=32 and time.time()+budget+600<datetime.datetime.fromisoformat('2026-12-05T12:41:52+08:00').timestamp()
        registry=root/'F4_PHYSICAL_DELTA_MATCHED_REGISTRY.json';s=json.loads(registry.read_bytes())
        assert s['plan']==PLAN and s['arms']==dict(CONTROL=0.,TREATMENT=.1)
        assert s['qualification_updates_max']==8 and s['formal_total_cap']==1000 and not s['formal_training_submitted']
        assert sha(code/'v92_physical_delta_aux.py')==s['source_candidate_SHA256']
        folder=root/'F4_PHYSICAL_DELTA_DATA';proof=json.loads((folder/'ACTUAL.json').read_bytes())
        assert sha(folder/'ACTUAL.json')==s['candidate_CPU_receipt_SHA256']
        assert not proof['formal_training_admitted'] and proof['real_label_self_loss']==0.
        for f in proof['members']:assert sha(folder/f['file'])==f['SHA256']
        asset=root/'ASSET_SITE_READY.json';assert asset.exists()
        assert int(subprocess.check_output(['df','-B1','--output=avail',str(root)],text=True).splitlines()[-1])>60*1024**3
        grant=project_grant(budget);out.mkdir(mode=0o700);write_once(out/'GRANT.json',grant)
        binding=dict(plan=PLAN,scope='V92_F4_PHYSICAL_DELTA_QUALIFICATION_MAX8_NO_FORMAL',
            parent_repo='haofuly/SLA_base',parent_revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',
            engineering_updates_max=8,formal_updates=0,sampler_calls_max=2,arms=s['arms'],
            registry_SHA256=sha(registry),data_CPU_proof_SHA256=sha(folder/'ACTUAL.json'),
            usage_SHA256=sha(usage),asset_site_SHA256=sha(asset),code_commit=commit,
            checkpoints_are_engineering_only=True,no_formal_auto_submit=True,physics_ticks=0,
            sampler_physical_tolerances=dict(TCP_m=.0001,SO3_deg=.1,jaw_m=.00005))
        write_once(out/'BINDING.json',binding)
        previous=shlex.split(next(x for x in TEMPLATE.read_text().splitlines()if x.startswith('export PYTHONPATH=')).split('=',1)[1])[0]
        paths=':'.join([str(code),str(root/'UPSTREAM/SLA/src'),str(root/'UPSTREAM/SLA/packages/openpi-client/src'),previous])
        files=[*sorted(code.glob('*.py')),out/'BINDING.json',usage,registry,asset,folder/'ACTUAL.json',
               *sorted(folder.glob('*.npy')),root/'F0/ACTUAL.json']
        with(out/'INPUTS.sha256').open('x')as f:
            for p in files:f.write(f'{sha(p)}  {p}\n')
        script=out/'job.pbs';script.open('x').write('\n'.join(['#!/bin/bash -l','#PBS -N slav92deltaq',
            '#PBS -P CFP04-CF-007','#PBS -q auto','#PBS -l select=1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB',
            '#PBS -l walltime=01:00:00','#PBS -m n','#PBS -r n','#PBS -o '+str(out/'stdout.log'),
            '#PBS -e '+str(out/'stderr.log'),'set -euo pipefail','umask 077','cd '+shlex.quote(str(out)),
            'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.90 PBS_SERVER=hopper-m-02',
            'export PYTHONPATH='+shlex.quote(paths),'sha256sum --status -c INPUTS.sha256',
            'exec '+shlex.join([str(RUNTIME/'interpreter/bin/python3.12'),'-Bu',str(code/'v92_delta_qualification.py'),'run',str(root),str(out)]),'']))
        subprocess.run(['bash','-n',str(script)],check=True)
        intent=dict(plan=PLAN,phase='ENGINEERING',run_id=out.name,engineering_updates_max=8,formal_updates=0,
            prior_upper_gpu_s=u['combined_reservation_upper_seconds'],budget_seconds=budget,
            binding_sha256=sha(out/'BINDING.json'),inputs_sha256=sha(out/'INPUTS.sha256'),program_sha256=sha(script),code_commit=commit)
        job=admit(out,intent,script,'slav92deltaq',budget,grant);p=native(job);assert p['job_state']in('Q','R','H')
        write_once(out/'ACCEPTED_ACTUAL.json',dict(status='F4_REAL_QUALIFICATION_PBS_ACCEPTED_NOT_YET_QUALIFIED',
            job=job,state=p['job_state'],owner='e1192548',project='CFP04-CF-007',PBS=p,
            engineering_updates_max=8,formal_updates=0,sampler_calls_max=2,code_commit=commit,
            binding_SHA256=sha(out/'BINDING.json'),automatic_formal_successor=False))
        print(json.dumps(dict(job=job,state=p['job_state'],engineering_max=8,formal=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit')
    submit(**vars(p.parse_args()))
