"""Reuse the existing binary inference relay for sealed F5 raw endpoints."""
import argparse,json,shlex,shutil,struct,subprocess
from pathlib import Path
from v92_inference_transfer import ROOT,DEST,RECEIVER

GETTER=r'''import base64,hashlib,json,pathlib,subprocess,sys
r=pathlib.Path(sys.argv[1]);step=int(sys.argv[2]);role=sys.argv[3];assert step in(0,100,250)and role in('F5','CONTROL')
capsule=r/('F5-TREATMENT-FORMAL-0000-0250-01'if role=='F5'else'F4-CONTROL-FORMAL-0000-0250-01');s=capsule/f'STEP{step:04d}';h=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((capsule/'ACCEPTED_ACTUAL.json').read_bytes());job=a['job']
p=json.loads(subprocess.check_output(['/cm/shared/apps/pbspro/current/bin/qstat','-x','-f','-F','json',job+'@hopper-m-02']))['Jobs'][job]
assert p['job_state']in('R','F')and p['Job_Owner'].split('@')[0]=='e1192548'and p['project']=='CFP04-CF-007'
if step==250:assert p['job_state']=='F'and p['Exit_status']==0
binding=(capsule/'BINDING.json').read_bytes();assert h(binding)==a['binding_SHA256']
b=json.loads(binding);assert b['fresh_official_base_Adam_EMA']and b['end_step']==250
if role=='F5':assert b['F5_plan']=='89e03b01fc761acbb27999cf3aa83a591a1c7909'
else:assert b['arm']=='CONTROL'and p['job_state']=='F'and p['Exit_status']==0
full=(s/'COMPLETE.json').read_bytes();raw=(s/'INFERENCE.json').read_bytes();m=json.loads(raw)
assert json.loads(full)['inference_manifest_sha256']==h(raw)and m['step']==step and m['binding_sha256']==h(binding)
assert m['raw_parameters']and not any(m[k]for k in('optimizer_required','training_dataset_required','EMA_loaded'))
assert len(m['members'])==61
base=(r/'F2-FORMAL-0000-0250-01/STEP0000/INFERENCE.json').read_bytes()
prior={x['file']:x for x in json.loads(base)['members']};files={x['file']:x['sha256']for x in m['members']};reuse={}
for x in m['members']:
 assert x['root_role']in('parameters','frozen')
 if x['root_role']=='frozen':
  old=prior[x['file']];assert all(x[k]==old[k]for k in('sha256','shape','dtype'));reuse[x['file']]=x['sha256']
files.update({'INFERENCE.json':h(raw),'inference_tree.pkl':m['tree_sha256']})
for name in files:
 q=pathlib.PurePosixPath(name);assert len(q.parts)==1 and q.name not in('.','..')and(s/name).is_file()
metadata={'SOURCE_BINDING.json':binding,'SOURCE_COMPLETE.json':full,'PRODUCER.json':(json.dumps(dict(job=job,owner='e1192548',state=p['job_state'],step=step,source_complete_sha256=h(full)))+'\n').encode()}
print(json.dumps(dict(source=str(s),step=step,job=job,files=files,reuse_files=reuse,initial_inference_sha256=h(base),bytes=sum(x['bytes']for x in m['members']),inference_sha256=h(raw),metadata={k:base64.b64encode(v).decode()for k,v in metadata.items()})))
'''


def transfer(step,state,role='F5'):
    assert not state.exists(),'Reconcile existing or unknown transfer, never duplicate'
    query=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',shlex.join(['python3','-c',GETTER,ROOT,str(step),role])],capture_output=True,timeout=60)
    if query.returncode:raise RuntimeError(query.stderr.decode(errors='replace'))
    header=query.stdout;meta=json.loads(header);dest=f'{DEST}/F5_{"TREATMENT"if role=="F5"else"CONTROL"}_STEP{step:04d}_STAGING'
    intent=dict(status='F5_SEALED_RAW_ENDPOINT_TRANSFER_INTENT',source=meta['source'],destination=dest,job=meta['job'],step=step,inference_sha256=meta['inference_sha256'],members=len(meta['files']))
    state.open('x',encoding='utf-8').write(json.dumps(intent,indent=2)+'\n')
    producer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',shlex.join(['tar','-C',meta['source'],'-cf','-',*[x for x in meta['files']if x not in meta['reuse_files']]])],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    inner=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-4080s',shlex.join(['python3','-c',RECEIVER,dest])])
    consumer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-amd-server',inner],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    intent.update(producer_pid=producer.pid,consumer_pid=consumer.pid);state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8')
    try:
        consumer.stdin.write(struct.pack('>Q',len(header)));consumer.stdin.write(header);shutil.copyfileobj(producer.stdout,consumer.stdin,length=2**20)
    finally:consumer.stdin.close();consumer.stdin=None
    out,err=consumer.communicate(timeout=600);code=producer.wait(timeout=30)
    if code or consumer.returncode:raise RuntimeError(repr((code,consumer.returncode,out,err,producer.stderr.read())))
    intent.update(status='F5_RAW_INFERENCE_ALL63_MEMBERS_SHA_VERIFIED_NOT_FULL_TRAINING_STATE',actual=json.loads(out))
    state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8');print(json.dumps(intent),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('step',type=int,choices=(0,100,250));p.add_argument('state',type=Path);p.add_argument('--role',choices=('F5','CONTROL'),default='F5');transfer(**vars(p.parse_args()))
