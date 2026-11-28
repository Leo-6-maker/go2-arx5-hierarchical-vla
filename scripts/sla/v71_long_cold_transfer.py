"""Stream a completed registered FE1K/5K and full native lineage to Core.

Run from the Windows coordinator, not from a new watcher. Source must be actual
F/0 before any transfer intent is created. An existing intent always requires
reconciliation, even if the connection timed out. No cleanup or optimizer.
"""
import argparse,base64,hashlib,json,shlex,shutil,struct,subprocess
from pathlib import Path

BASE="/hpctmp/e1192548/SLA-HOPPER-ARX5-V6-20261126-01"
SCOPE="V71_FE_REQUESTED_1K_5K_EXPOSURE_EXTENSION_V1"

GETTER=r'''import base64,hashlib,json,pathlib,subprocess,sys
step=int(sys.argv[1]);base=pathlib.Path(sys.argv[2])
scope='V71_FE_REQUESTED_1K_5K_EXPOSURE_EXTENSION_V1'
caps={250:base/'v71-fe-formal.kepqxa88/FORMAL-0250',1000:base/'v71-fe-night-repair.iy5odsq1/SEGMENT-1000',5000:base/'v71-fe-night-repair.iy5odsq1/SEGMENT-5000'}
jobs={250:'739394.hopper-m-02',1000:'739422.hopper-m-02',5000:'739423.hopper-m-02'}
bind={250:'620d56979e0c97b490d7065aed780c0549d7251b56c963d6998ee572b90949f7',1000:'e51fbea4d5bd2a13c3cba537f167177b342c658fcb7dba1975348341b5463c64',5000:'c20c1aa0fea23b4807aee8cb9c97ef0044a52d7e5dc00036ff193b8f4006305a'}
ends=[250,1000]if step==1000 else[250,1000,5000]
assert step in(1000,5000)
files={};previous=0;h=lambda b:hashlib.sha256(b).hexdigest()
for end in ends:
 p=caps[end];job=jobs[end]
 payload=json.loads(subprocess.check_output(['/cm/shared/apps/pbspro/current/bin/qstat','-x','-f','-F','json',job+'@hopper-m-02']))
 row=payload['Jobs'][job]
 if row['job_state']!='F' or row.get('Exit_status')!=0:
  raise RuntimeError('PRODUCER_NOT_REAL_F0:'+job+':'+row['job_state'])
 assert row['project']=='CFP04-CF-007'and row['Job_Owner'].split('@')[0]=='e1192548'
 run=p/('FROZEN_SHARED_EXPERT'if end==250 else'run')
 binding=(p/'BINDING.json').read_bytes();assert h(binding)==bind[end]
 b=json.loads(binding);terminal=(run/'TERMINAL.json').read_bytes();t=json.loads(terminal)
 assert t['status']==('FORMAL_FROZEN_EXPERT_250_COMPLETE'if end==250 else'FE_LONG_SEGMENT_COMPLETE')
 assert t['updates_not_in_ledger']==0 and t['checkpoint']['step']==end
 if end!=250:
  assert b['scope']==scope and b['producer']['binding_sha256']==bind[previous]and b['producer']['job']==jobs[previous]
  assert t['formal_updates']==t['optimizer_updates_confirmed']==end-previous and t['optimizer_updates_uncertain']==0
 ledger=(run/'UPDATES.jsonl').read_bytes();assert h(ledger)==t['ledger_sha256']
 assert[json.loads(x)['step']for x in ledger.splitlines()]==list(range(previous+1,end+1))
 seal=(run/f'STEP{end:04d}_SEALED.json').read_bytes();assert json.loads(seal)==t['checkpoint']
 selected={k:row.get(k)for k in ['Job_Name','Job_Owner','job_state','Exit_status','resources_used','project','exec_host','stime','obittime']}
 selected['Job_Id']=job
 own={'BINDING.json':binding,'TERMINAL.json':terminal,'UPDATES.jsonl':ledger,
      'RUN_CONTRACT.json':(run/'RUN_CONTRACT.json').read_bytes(),f'STEP{end:04d}_SEALED.json':seal,
      'PRODUCER_PBS.json':(json.dumps(selected,indent=2)+'\n').encode()}
 files.update({f'lineage/{end}/{n}':v for n,v in own.items()});previous=end
name=f'STEP{step:04d}'
files['LINEAGE.json']=(json.dumps(dict(scope=scope,endpoints=ends,producer_jobs=jobs,not_a_new_training_run=True),indent=2)+'\n').encode()
print(json.dumps(dict(source=str(run),step=step,checkpoint_name=name,seal_sha256=h(seal),checkpoint_members=json.loads(seal)['files'],
 metadata={n:base64.b64encode(v).decode()for n,v in files.items()},metadata_sha256={n:h(v)for n,v in files.items()})))
'''

RECEIVER=r'''import base64,hashlib,json,pathlib,struct,sys,tarfile,time
started=time.monotonic();stream=sys.stdin.buffer;size=struct.unpack('>Q',stream.read(8))[0]
assert size<64*1024**2
raw=stream.read(size);assert len(raw)==size;header=json.loads(raw)
dest=pathlib.Path(sys.argv[1]);assert not dest.exists()
# A complete state is currently1.66GB; reserve the larger inherited7.13GB
# custody bound twice on the actual destination filesystem, plus1GB.
import shutil
assert shutil.disk_usage(dest.parent).free>2*7131860173+1024**3
dest.mkdir(mode=0o700)
for name,encoded in header['metadata'].items():
 q=pathlib.PurePosixPath(name);assert not q.is_absolute()and'..'not in q.parts
 data=base64.b64decode(encoded);assert hashlib.sha256(data).hexdigest()==header['metadata_sha256'][name]
 p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);p.open('xb').write(data)
count=total=0
with tarfile.open(fileobj=stream,mode='r|')as archive:
 for member in archive:
  q=pathlib.PurePosixPath(member.name)
  assert not q.is_absolute()and'..'not in q.parts and(member.isfile()or member.isdir())
  assert q.parts[0]in(header['checkpoint_name'],header['checkpoint_name']+'_SEALED.json')
  p=dest/member.name
  if member.isdir():p.mkdir(parents=True,exist_ok=True);continue
  p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb')as f:
   src=archive.extractfile(member)
   while True:
    data=src.read(2**20)
    if not data:break
    f.write(data);total+=len(data)
  count+=1
name=header['checkpoint_name'];seal=dest/(name+'_SEALED.json')
assert hashlib.sha256(seal.read_bytes()).hexdigest()==header['seal_sha256']
members={str(p.relative_to(dest/name)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()for p in(dest/name).rglob('*')if p.is_file()}
assert members==header['checkpoint_members']
actual=dict(status='COMPLETE_LONG_FE_AND_NATIVE_LINEAGE_COPIED_ALL_SHA256_VERIFIED',step=header['step'],files=count,bytes=total,
 seconds=time.monotonic()-started,checkpoint_seal_sha256=header['seal_sha256'],checkpoint_members=len(members),
 metadata_sha256=header['metadata_sha256'],source_unchanged=True,optimizer_invocations=0,physics_integrations=0)
(dest/'TRANSFER_ACTUAL.json').open('x').write(json.dumps(actual,indent=2)+'\n');print(json.dumps(actual),flush=True)
'''

def transfer(step,state):
    if state.exists():raise RuntimeError("Existing transfer intent: reconcile both processes and cold files")
    command=shlex.join(['python3','-c',GETTER,str(step),BASE])
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',command],capture_output=True,timeout=60)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace'))
    header=result.stdout;metadata=json.loads(header)
    dest=f'/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/v71-fe-step{step:04d}-cold-20261129-01'
    intent=dict(status='COMPLETE_F0_LONG_TRANSFER_INTENT_RECONCILE_IF_INTERRUPTED',step=step,destination=dest,
        checkpoint_seal_sha256=metadata['seal_sha256'],source=metadata['source'])
    state.open('x',encoding='utf-8').write(json.dumps(intent,indent=2)+'\n')
    name=metadata['checkpoint_name']
    producer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',
        shlex.join(['tar','-C',metadata['source'],'-cf','-',name,name+'_SEALED.json'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    inner=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-4080s',shlex.join(['python3','-c',RECEIVER,dest])])
    consumer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-amd-server',inner],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    consumer.stdin.write(struct.pack('>Q',len(header)));consumer.stdin.write(header)
    try:shutil.copyfileobj(producer.stdout,consumer.stdin,length=2**20)
    finally:consumer.stdin.close();consumer.stdin=None
    out,err=consumer.communicate(timeout=600);code=producer.wait(timeout=30)
    if code or consumer.returncode:raise RuntimeError(repr((code,consumer.returncode,out,err,producer.stderr.read())))
    intent.update(status='COMPLETE_LONG_FE_AND_NATIVE_LINEAGE_COPIED_ALL_SHA256_VERIFIED',transfer=json.loads(out))
    state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8');print(json.dumps(intent,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('step',type=int,choices=(1000,5000));p.add_argument('state',type=Path)
    transfer(**vars(p.parse_args()))
