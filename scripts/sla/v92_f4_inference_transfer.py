"""Existing binary relay for one sealed F4 inference subset; no job dispatch."""
import argparse,base64,json,shlex,shutil,struct,subprocess
from pathlib import Path
from v92_inference_transfer import ROOT,DEST,RECEIVER

GETTER=r'''import base64,hashlib,json,pathlib,subprocess,sys
r=pathlib.Path(sys.argv[1]);arm=sys.argv[2];assert arm in('CONTROL','TREATMENT')
capsule=r/f'F4-{arm}-FORMAL-0000-0250-01';s=capsule/'STEP0250';h=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((capsule/'ACCEPTED_ACTUAL.json').read_bytes());job=a['job']
p=json.loads(subprocess.check_output(['/cm/shared/apps/pbspro/current/bin/qstat','-x','-f','-F','json',job+'@hopper-m-02']))['Jobs'][job]
assert p['job_state']=='F'and p['Exit_status']==0 and p['Job_Owner'].split('@')[0]=='e1192548'and p['project']=='CFP04-CF-007'
binding=(capsule/'BINDING.json').read_bytes();assert h(binding)==a['binding_SHA256']
b=json.loads(binding);assert b['arm']==arm and b['fresh_official_base_Adam_EMA']and b['end_step']==250
full=(s/'COMPLETE.json').read_bytes();raw=(s/'INFERENCE.json').read_bytes();m=json.loads(raw)
assert json.loads(full)['inference_manifest_sha256']==h(raw)and m['step']==250 and m['binding_sha256']==h(binding)
assert m['raw_parameters']and not any(m[k]for k in('optimizer_required','training_dataset_required','EMA_loaded'))
assert len(m['members'])==61
# Reuse the already transferred original frozen arrays, individually verified.
base=(r/'F2-FORMAL-0000-0250-01/STEP0000/INFERENCE.json').read_bytes()
prior={x['file']:x for x in json.loads(base)['members']};files={x['file']:x['sha256']for x in m['members']};reuse={}
for x in m['members']:
 assert x['root_role']in('parameters','frozen')
 if x['root_role']=='frozen':
  old=prior[x['file']];assert all(x[k]==old[k]for k in('sha256','shape','dtype'))
  reuse[x['file']]=x['sha256']
files.update({'INFERENCE.json':h(raw),'inference_tree.pkl':m['tree_sha256']})
for name in files:
 q=pathlib.PurePosixPath(name);assert len(q.parts)==1 and q.name not in('.','..')and(s/name).is_file()
metadata={'SOURCE_BINDING.json':binding,'SOURCE_COMPLETE.json':full,'PRODUCER.json':(json.dumps(dict(job=job,arm=arm,owner='e1192548',state='F',step=250,source_complete_sha256=h(full)))+'\n').encode()}
print(json.dumps(dict(source=str(s),arm=arm,step=250,job=job,files=files,reuse_files=reuse,initial_inference_sha256=h(base),bytes=sum(x['bytes']for x in m['members']),inference_sha256=h(raw),metadata={k:base64.b64encode(v).decode()for k,v in metadata.items()})))
'''


def transfer(arm,state):
    assert not state.exists(),'Reconcile existing transfer; do not duplicate unknown effects'
    query=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',
        shlex.join(['python3','-c',GETTER,ROOT,arm])],capture_output=True,timeout=60)
    if query.returncode:raise RuntimeError(query.stderr.decode(errors='replace'))
    header=query.stdout;meta=json.loads(header);dest=f'{DEST}/F4_{arm}_STEP0250_STAGING'
    intent=dict(status='F4_SEALED_RAW_INFERENCE_TRANSFER_INTENT',arm=arm,source=meta['source'],destination=dest,
        job=meta['job'],step=250,inference_sha256=meta['inference_sha256'],members=len(meta['files']))
    state.open('x',encoding='utf-8').write(json.dumps(intent,indent=2)+'\n')
    producer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',
        shlex.join(['tar','-C',meta['source'],'-cf','-',*[x for x in meta['files']if x not in meta['reuse_files']]])],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    inner=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-4080s',shlex.join(['python3','-c',RECEIVER,dest])])
    consumer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-amd-server',inner],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    intent.update(producer_pid=producer.pid,consumer_pid=consumer.pid);state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8');print(json.dumps(intent),flush=True)
    try:
        consumer.stdin.write(struct.pack('>Q',len(header)));consumer.stdin.write(header)
        shutil.copyfileobj(producer.stdout,consumer.stdin,length=2**20)
    finally:consumer.stdin.close();consumer.stdin=None
    out,err=consumer.communicate(timeout=600);code=producer.wait(timeout=30)
    if code or consumer.returncode:raise RuntimeError(repr((code,consumer.returncode,out,err,producer.stderr.read())))
    intent.update(status='F4_RAW_INFERENCE_SUBSET_ALL_MEMBERS_SHA_VERIFIED',actual=json.loads(out))
    state.write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8');print(json.dumps(intent),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=('CONTROL','TREATMENT'));p.add_argument('state',type=Path)
    transfer(**vars(p.parse_args()))
