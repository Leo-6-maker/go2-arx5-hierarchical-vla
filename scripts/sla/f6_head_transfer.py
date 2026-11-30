"""Transfer the small complete F6 head states to Core, using the existing SSH relay."""
import argparse, json, shlex, shutil, struct, subprocess
from pathlib import Path
SOURCE='/hpctmp/e1192548/SLA-V92-SLA-BASE-FIRST-20261129-01/F6-A-QUAL4-FORMAL250-01'
DEST='/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v92-sla-base-first-20261129-01/F6/HEAD_STATES_01'
GETTER=r'''import pathlib,json,hashlib,subprocess
r=pathlib.Path('''+repr(SOURCE)+r''');h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
t=json.loads((r/'TERMINAL.json').read_bytes());job=t['job']
j=json.loads(subprocess.check_output(['/cm/shared/apps/pbspro/current/bin/qstat','-x','-f','-F','json',job+'@hopper-m-02']))['Jobs'][job]
assert j['job_state']=='F' and j['Exit_status']==0 and j['Job_Owner'].split('@')[0]=='e1192548'
assert t['actual_formal_updates']==250 and t['actual_engineering_updates']==4
names=['BINDING.json','TERMINAL.json','QUALIFICATION.json','INITIAL.json','OPTIMIZER_INVOCATIONS.jsonl','VISITS.jsonl','ACCEPTED_ACTUAL.json','F6_RESOURCE_READBACK_REPAIR.json']
for step in [0,100,250]:
 p=r/f'STEP{step:04d}';c=json.loads((p/'COMPLETE.json').read_bytes());assert c['step']==step
 assert c['binding_SHA256']==h(r/'BINDING.json')
 for n,d in c['files'].items():assert h(p/n)==d
 names += [f'STEP{step:04d}/'+n for n in ['state.npz','tree.pkl','COMPLETE.json']]
print(json.dumps(dict(files={n:h(r/n)for n in names},bytes=sum((r/n).stat().st_size for n in names),job=job,PBS=j)))
'''
RECEIVER=r'''import pathlib,sys,struct,json,tarfile,hashlib,os
f=sys.stdin.buffer
def exact(n):
 b=bytearray()
 while len(b)<n:
  a=f.read(n-len(b));assert a;b.extend(a)
 return bytes(b)
n=struct.unpack('>Q',exact(8))[0];assert n<1048576;header=json.loads(exact(n))
r=pathlib.Path(sys.argv[1]);assert not r.exists();r.mkdir(mode=0o700);seen={}
with tarfile.open(fileobj=f,mode='r|')as tar:
 for m in tar:
  q=pathlib.PurePosixPath(m.name);assert m.isfile()and m.name in header['files']and m.name not in seen
  assert not q.is_absolute()and '..'not in q.parts
  p=r/m.name;p.parent.mkdir(mode=0o700,exist_ok=True);d=hashlib.sha256()
  with p.open('xb')as out:
   s=tar.extractfile(m)
   while True:
    a=s.read(1048576)
    if not a:break
    out.write(a);d.update(a)
   out.flush();os.fsync(out.fileno())
  assert d.hexdigest()==header['files'][m.name];seen[m.name]=d.hexdigest()
assert seen==header['files']
actual=dict(status='F6_SMALL_FULL_HEAD_STATE_RELAY_ALL_MEMBERS_SHA_VERIFIED',**header,new_model_calls=0,new_updates=0,physics_ticks=0)
(r/'TRANSFER_ACTUAL.json').open('x').write(json.dumps(actual,indent=2)+'\n');print(json.dumps(dict(status=actual['status'],files=len(seen),bytes=header['bytes'],job=header['job'])))
'''

def transfer(receipt):
    assert not receipt.exists()
    query=subprocess.run(['ssh','-o','BatchMode=yes','nus-hopper',shlex.join(['python3','-c',GETTER])],capture_output=True,timeout=60)
    assert query.returncode==0,query.stderr
    header=query.stdout;meta=json.loads(header)
    receipt.open('x',encoding='utf-8').write(json.dumps(dict(status='TRANSFER_INTENT',source=SOURCE,destination=DEST,job=meta['job']))+'\n')
    producer=subprocess.Popen(['ssh','-o','BatchMode=yes','nus-hopper',shlex.join(['tar','-C',SOURCE,'-cf','-',*meta['files']])],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    inner=shlex.join(['ssh','-o','BatchMode=yes','corelab-4080s',shlex.join(['python3','-c',RECEIVER,DEST])])
    consumer=subprocess.Popen(['ssh','-o','BatchMode=yes','corelab-amd-server',inner],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    consumer.stdin.write(struct.pack('>Q',len(header)));consumer.stdin.write(header)
    try:shutil.copyfileobj(producer.stdout,consumer.stdin,2**20)
    finally:consumer.stdin.close();consumer.stdin=None
    out,err=consumer.communicate(timeout=120);a=producer.wait(timeout=30)
    assert a==consumer.returncode==0,(a,consumer.returncode,err,producer.stderr.read())
    actual=json.loads(out);receipt.write_text(json.dumps(actual,indent=2)+'\n',encoding='utf-8');print(json.dumps(actual))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);transfer(p.parse_args().receipt)
