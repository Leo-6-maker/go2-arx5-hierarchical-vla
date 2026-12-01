"""Package only a terminal, hash-verified PBS R1 endpoint for Core recovery."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from hopper_pbs import native


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())


def run(root,step):
    first=root/'V912-R1-QUAL2-100-01';accepted=read(first/'ACCEPTED_ACTUAL.json');run=first/'run'
    if step==250:accepted=read(root/'V912-R1-CONTINUE-101-250-01/ACCEPTED_ACTUAL.json')
    actual=native(accepted['job'])
    if actual['job_state']!='F':
        print(json.dumps(dict(job=accepted['job'],state=actual['job_state'],terminal=False)));return
    if int(actual['Exit_status'])!=0:raise RuntimeError('ACTUAL_PBS_TERMINAL_FAILURE_KEEP_UNKNOWN_UPDATES')
    assert actual['Job_Owner'].split('@')[0]=='e1192548'and actual['project']=='CFP04-CF-007'
    terminal=run/('SEGMENT100_TERMINAL_ACTUAL.json'if step==100 else'FORMAL250_TERMINAL_ACTUAL.json')
    assert terminal.exists()
    events=[json.loads(x)for x in(run/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
    starts=[(r['role'],r['step'],r['kind'])for r in events if r['event']=='START']
    complete=[(r['role'],r['step'],r['kind'])for r in events if r['event']=='COMPLETE']
    assert len(set(starts))==len(starts)and set(starts)==set(complete)
    assert sum(k=='FORMAL'for _,_,k in starts)==step and len(starts)==step+2
    assert all(r['finite']and r['jaw_output_gradient']==0 and r['jaw_output_parameter_activity']==0 for r in events if r['event']=='COMPLETE')
    binding=root/'V912/READY_01/HOPPER_BINDING.json';members={}
    for s in ([0,100]if step==100 else[250]):
        directory=run/f'STEP{s:04d}';c=read(directory/'COMPLETE.json')
        assert c['binding_SHA256']==sha(binding)and c['step']==s and c['role']=='R1'and c['kind']=='FORMAL'
        for n,h in c['files'].items():assert sha(directory/n)==h,n
        for p in directory.iterdir():
            assert p.is_file();members[str(p.relative_to(run))]=p
    for n in ['R1_QUALIFICATION_ACTUAL.json','GPU_STARTED.json','INITIAL.json','OPTIMIZER_INVOCATIONS.jsonl','VISITS.jsonl',terminal.name]:
        members[n]=run/n
    members['HOPPER_BINDING.json']=binding
    out=root/f'V912/TRANSFER_STEP{step:04d}_01';assert not out.exists();out.mkdir(mode=0o700)
    archive=out/'STATES.tar.gz'
    with tarfile.open(archive,'w:gz')as tar:
        for name,p in sorted(members.items()):tar.add(p,arcname=name,recursive=False)
    v=dict(schema='V912_ACTUAL_TERMINAL_CHECKPOINT_PACKAGE',job=accepted['job'],job_state=actual['job_state'],exit=actual['Exit_status'],
        owner=actual['Job_Owner'],execution_host=actual.get('exec_host'),resources_used=actual.get('resources_used'),
        formal_updates_total=step,engineering_updates=2,all_finite=True,all_jaw_gradients_and_output_parameters_zero=True,
        actual_optimizer_START=len(starts),actual_optimizer_COMPLETE=len(complete),
        qualification=read(run/'R1_QUALIFICATION_ACTUAL.json'),binding_SHA256=sha(binding),
        archive_SHA256=sha(archive),members={n:sha(p)for n,p in members.items()},
        file_bytes=archive.stat().st_size,Core_independent_restore='PENDING_NOT_CLAIMED')
    (out/'ACTUAL.json').write_text(json.dumps(v,indent=2)+'\n')
    print(json.dumps(v),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('step',type=int,choices=[100,250]);a=p.parse_args();run(a.root,a.step)
