"""Relay one already sealed raw SLA inference subset from Hopper to Core.

Uses the existing Windows binary SSH relay pattern (v71_long_cold_transfer),
not a resource scheduler or watcher. STEP0000 may transfer while its immutable
producer continues training. No Adam/EMA/training data or deletion is needed.
Existing/unknown intents are reconciled, never blindly launched again.
"""
import argparse,base64,json,shlex,shutil,struct,subprocess
from pathlib import Path

ROOT='/hpctmp/e1192548/SLA-V92-SLA-BASE-FIRST-20261129-01'
DEST='/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v92-sla-base-first-20261129-01'

GETTER=r'''import base64,hashlib,json,pathlib,subprocess,sys
r=pathlib.Path(sys.argv[1]);step=int(sys.argv[2]);capsule=r/'F2-FORMAL-0000-0250-01'
assert step in(0,100,250)
a=json.loads((capsule/'ACCEPTED_ACTUAL.json').read_bytes());job=a['job']
p=json.loads(subprocess.check_output(['/cm/shared/apps/pbspro/current/bin/qstat','-x','-f','-F','json',job+'@hopper-m-02']))['Jobs'][job]
assert p['Job_Owner'].split('@')[0]=='e1192548'and p['project']=='CFP04-CF-007'
assert p['job_state']in('R','F')
if step==250:assert p['job_state']=='F'and p['Exit_status']==0
h=lambda b:hashlib.sha256(b).hexdigest()
binding=(capsule/'BINDING.json').read_bytes();assert h(binding)==a['binding_sha256']
b=json.loads(binding);assert b['parent_repo']=='haofuly/SLA_base'and b['new_Adam']and b['end_step']==250
s=capsule/f'STEP{step:04d}';complete=(s/'COMPLETE.json').read_bytes();full=json.loads(complete)
raw=(s/'INFERENCE.json').read_bytes();m=json.loads(raw)
assert full['step']==m['step']==step and full['inference_manifest_sha256']==h(raw)
assert m['binding_sha256']==a['binding_sha256']and m['raw_parameters']and not any(m[k]for k in('optimizer_required','training_dataset_required','EMA_loaded'))
assert len(m['members'])==61 and set(x['root_role']for x in m['members'])=={'parameters','frozen'}
files={x['file']:x['sha256']for x in m['members']}
files.update({'INFERENCE.json':h(raw),'inference_tree.pkl':m['tree_sha256']})
for name in files:
 q=pathlib.PurePosixPath(name);assert len(q.parts)==1 and not q.is_absolute()and q.name!='..'
 assert(s/name).is_file()
metadata={'SOURCE_BINDING.json':binding,'SOURCE_COMPLETE.json':complete,
 'PRODUCER.json':(json.dumps(dict(job=job,owner='e1192548',state=p['job_state'],step=step,full_state_not_transferred=True,source_complete_sha256=h(complete)))+'\n').encode()}
print(json.dumps(dict(source=str(s),step=step,job=job,files=files,bytes=sum(x['bytes']for x in m['members']),
 inference_sha256=h(raw),metadata={k:base64.b64encode(v).decode()for k,v in metadata.items()})))
'''

RECEIVER=r'''import base64,hashlib,json,pathlib,shutil,struct,sys,tarfile,time,os
start=time.monotonic();stream=sys.stdin.buffer
def exact(n):
 b=bytearray()
 while len(b)<n:
  v=stream.read(n-len(b))
  if not v:raise EOFError('TRANSFER_HEADER_TRUNCATED')
  b.extend(v)
 return bytes(b)
n=struct.unpack('>Q',exact(8))[0];assert n<4*1024**2;header=json.loads(exact(n))
dest=pathlib.Path(sys.argv[1]);assert not dest.exists()
assert shutil.disk_usage(dest.parent).free>2*header['bytes']+1024**3
dest.mkdir(mode=0o700);expected=header['files'];seen={};total=0
for name,encoded in header['metadata'].items():
 q=pathlib.PurePosixPath(name);assert len(q.parts)==1 and q.name not in('.','..')
 (dest/name).open('xb').write(base64.b64decode(encoded))
with tarfile.open(fileobj=stream,mode='r|')as archive:
 for member in archive:
  assert member.isfile()and member.name in expected and member.name not in seen
  q=pathlib.PurePosixPath(member.name);assert len(q.parts)==1 and not q.is_absolute()
  digest=hashlib.sha256()
  with(dest/member.name).open('xb')as f:
   src=archive.extractfile(member)
   while True:
    data=src.read(2**20)
    if not data:break
    f.write(data);digest.update(data);total+=len(data)
   f.flush();os.fsync(f.fileno())
  seen[member.name]=digest.hexdigest();assert seen[member.name]==expected[member.name]
assert seen==expected
actual=dict(status='RAW_INFERENCE_SUBSET_ALL_MEMBERS_SHA_VERIFIED_NOT_FULL_TRAINING_STATE',
 step=header['step'],job=header['job'],files=len(seen),bytes=total,seconds=time.monotonic()-start,
 inference_sha256=header['inference_sha256'],optimizer_transferred=False,EMA_transferred=False,
 new_neural_calls=0,new_optimizer_updates=0,physics_ticks=0,actual_reader_qualification='PENDING_REAL_PROVIDER_LOAD')
(dest/'TRANSFER_ACTUAL.json').open('x').write(json.dumps(actual,indent=2)+'\n');print(json.dumps(actual),flush=True)
'''

def transfer(step,state):
    if state.exists():raise RuntimeError('Existing transfer intent: reconcile; never duplicate an unknown transfer')
    get=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',shlex.join(['python3','-c',GETTER,ROOT,str(step)])],capture_output=True,timeout=60)
    if get.returncode:raise RuntimeError(get.stderr.decode(errors='replace'))
    header=get.stdout;metadata=json.loads(header);dest=f'{DEST}/F3_PROVIDER_STEP{step:04d}_STAGING'
    intent=dict(status='RAW_INFERENCE_TRANSFER_INTENT_RECONCILE_IF_INTERRUPTED',source=metadata['source'],destination=dest,
        step=step,job=metadata['job'],inference_sha256=metadata['inference_sha256'],members=len(metadata['files']),bytes=metadata['bytes'])
    state.open('x',encoding='utf-8').write(json.dumps(intent,indent=2)+'\n')
    producer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',
        shlex.join(['tar','-C',metadata['source'],'-cf','-',*metadata['files']])],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    inner=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-4080s',shlex.join(['python3','-c',RECEIVER,dest])])
    consumer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-amd-server',inner],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    intent.update(producer_pid=producer.pid,consumer_pid=consumer.pid)
    state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8');print(json.dumps(intent),flush=True)
    try:
        consumer.stdin.write(struct.pack('>Q',len(header)));consumer.stdin.write(header)
        shutil.copyfileobj(producer.stdout,consumer.stdin,length=2**20)
    finally:consumer.stdin.close();consumer.stdin=None
    out,err=consumer.communicate(timeout=600);code=producer.wait(timeout=30)
    if code or consumer.returncode:raise RuntimeError(repr((code,consumer.returncode,out,err,producer.stderr.read())))
    intent.update(status='RAW_INFERENCE_SUBSET_ALL_MEMBERS_SHA_VERIFIED',actual=json.loads(out))
    state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8');print(json.dumps(intent),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('step',type=int,choices=(0,100,250));p.add_argument('state',type=Path);transfer(**vars(p.parse_args()))
