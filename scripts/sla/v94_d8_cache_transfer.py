"""Relay the small sealed F6 feature dataset Core->Hopper, no GPU computation."""
import argparse,json,shlex,shutil,struct,subprocess
from pathlib import Path
from v92_inference_transfer import RECEIVER as BASE_RECEIVER

CORE='/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v92-sla-base-first-20261129-01/V93/D8_INPUTS_01'
HOPPER='/hpctmp/e1192548/SLA-V92-SLA-BASE-FIRST-20261129-01/D8_INPUTS_01'
RECEIVER=BASE_RECEIVER.replace('RAW_INFERENCE_SUBSET_ALL_MEMBERS_SHA_VERIFIED_NOT_FULL_TRAINING_STATE','D8_DATA_CACHE_ALL4_MEMBERS_SHA_VERIFIED_NO_MODEL_WEIGHTS').replace('inference_sha256','cache_SHA256').replace('PENDING_REAL_PROVIDER_LOAD','PENDING_REAL_HEAD_TRAINING_READER')
GETTER="""import pathlib,json,hashlib
p=pathlib.Path('"""+CORE+"""');a=json.loads((p/'ACTUAL.json').read_bytes());assert a['rows']==456 and a['new_cache_components_COMPLETE']==192 and a['inverse_all_supported_points_pass']
names=['CACHE.npz','ROWS.json','BATCHES.json','ACTUAL.json'];h=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
assert h(p/'CACHE.npz')==a['cache_SHA256']and h(p/'ROWS.json')==a['row_manifest_SHA256']and h(p/'BATCHES.json')==a['BATCHES_SHA256']
print(json.dumps(dict(files={n:h(p/n)for n in names},bytes=sum((p/n).stat().st_size for n in names),step=0,job='D8_CORE_CACHE192_NOT_PBS',cache_SHA256=a['cache_SHA256'],metadata={})))
"""


def transfer(state):
    assert not state.exists()
    route=lambda argv: ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-amd-server',
        shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','corelab-4080s',shlex.join(argv)])]
    query=subprocess.run(route(['python3','-c',GETTER]),capture_output=True,timeout=60);assert query.returncode==0,query.stderr
    header=query.stdout;meta=json.loads(header)
    value=dict(status='D8_FEATURE_CACHE_TRANSFER_INTENT',source=CORE,destination=HOPPER,cache_SHA256=meta['cache_SHA256'])
    state.open('x',encoding='utf-8').write(json.dumps(value,indent=2)+'\n')
    producer=subprocess.Popen(route(['tar','-C',CORE,'-cf','-',*meta['files']]),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    consumer=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','nus-hopper',shlex.join(['python3','-c',RECEIVER,HOPPER])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    consumer.stdin.write(struct.pack('>Q',len(header)));consumer.stdin.write(header)
    try:shutil.copyfileobj(producer.stdout,consumer.stdin,length=2**20)
    finally:consumer.stdin.close();consumer.stdin=None
    out,err=consumer.communicate(timeout=120);code=producer.wait(timeout=30)
    assert code==consumer.returncode==0,(code,consumer.returncode,err,producer.stderr.read())
    value.update(status='D8_SMALL_FEATURE_CACHE_ALL4_MEMBERS_SHA_VERIFIED_AT_HOPPER',actual=json.loads(out))
    state.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps(value))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('state',type=Path);transfer(p.parse_args().state)
