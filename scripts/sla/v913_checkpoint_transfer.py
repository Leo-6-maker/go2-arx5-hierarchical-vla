"""Export one genuinely terminal registered role, preserving full Adam/endpoints."""
import argparse
from pathlib import Path
import tarfile
from v97_f9_dataset_contract import read,sha
from v97_f9_pair_train import write
from hopper_pbs import native


def run(root,role,step):
    first=root/'V913-NIGHT-FIRST4-100-01';accepted=read(first/'ACCEPTED_ACTUAL.json');job=native(accepted['job'])
    assert job['job_state']=='F'and int(job['Exit_status'])==0 and job['Job_Owner'].split('@')[0]=='e1192548'
    b=root/'V913/READY_01/HOPPER_BINDING.json';state=Path(read(b)['role_runs'][role]);terminal=state/'SEGMENT100_TERMINAL_ACTUAL.json'
    assert step==100 and read(terminal)['formal_updates']==100 and read(terminal)['engineering_updates']==2
    events=[__import__('json').loads(s)for s in(state/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
    starts=[(s['role'],s['step'],s['kind'])for s in events if s['event']=='START'];complete=[(s['role'],s['step'],s['kind'])for s in events if s['event']=='COMPLETE']
    assert len(starts)==len(set(starts))==102 and set(starts)==set(complete)
    assert all(s['finite']and s['jaw_output_gradient']==s['jaw_output_parameter_activity']==0 for s in events if s['event']=='COMPLETE')
    members={'HOPPER_BINDING.json':b}
    for s in [0,100]:
        directory=state/f'STEP{s:04d}';c=read(directory/'COMPLETE.json');assert c['binding_SHA256']==sha(b)and c['role']==role and c['step']==s
        for n,h in c['files'].items():assert sha(directory/n)==h
        for p in directory.iterdir():members[str(Path(role)/directory.name/p.name)]=p
    for n in ['QUALIFICATION_ACTUAL.json','INITIAL.json','GPU_STARTED.json','VISITS.jsonl','OPTIMIZER_INVOCATIONS.jsonl',terminal.name]:members[str(Path(role)/n)]=state/n
    out=root/f'V913/TRANSFER_{role}_0100_01';out.mkdir(mode=0o700)
    archive=out/'STATES.tar.gz'
    with tarfile.open(archive,'w:gz')as t:
        for name,p in sorted(members.items()):t.add(p,arcname=name,recursive=False)
    write(out/'ACTUAL.json',dict(job=accepted['job'],job_state='F',exit=0,role=role,formal_updates=100,engineering_updates=2,
        START=102,COMPLETE=102,all_finite_jaw_zero=True,full_states=[0,100],actual_job_walltime=job.get('resources_used'),
        archive_SHA256=sha(archive),members={n:sha(p)for n,p in members.items()},Core_restore_status='PENDING'))
    print('V913_TERMINAL_ROLE_PACKAGE',role,archive.stat().st_size,sha(archive),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('role');p.add_argument('step',type=int);a=p.parse_args();run(a.root,a.role,a.step)
