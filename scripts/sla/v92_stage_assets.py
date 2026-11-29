"""Finite exact official SLA-base transfer to the training site, no model load.

Only files already SHA-verified on Core at the pinned HF revision. This is
training-required staging, not public data preparation or a new scheduler.
"""
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request
from pathlib import Path

def run(root):
    manifest=json.loads((root/'OFFICIAL_BASE_MEMBERS.json').read_bytes())
    assert(manifest['repo'],manifest['revision'])==('haofuly/SLA_base','5bbdf3012ab643554aa2eb83ddeae9ace3dce476')
    out=root/'official-SLA-base';out.mkdir(mode=0o700);start=time.monotonic();members=[]
    def one(row):
        relative=Path(row['file']);assert not relative.is_absolute()and'..'not in relative.parts
        p=out/relative;p.parent.mkdir(parents=True,exist_ok=True)
        url=f'https://huggingface.co/haofuly/SLA_base/resolve/{manifest["revision"]}/{relative.as_posix()}'
        h=hashlib.sha256();size=0
        request=urllib.request.Request(url,headers={'User-Agent':'SLA-V92-scientific-asset-staging'})
        with urllib.request.urlopen(request,timeout=180)as response,p.open('xb')as f:
            for block in iter(lambda:response.read(8*1024**2),b''):
                if time.monotonic()-start>1800:raise TimeoutError('Finite30min asset staging bound')
                f.write(block);h.update(block);size+=len(block)
            f.flush();os.fsync(f.fileno())
        assert size==row['bytes']and h.hexdigest()==row['sha256'],str(relative)
        print('OFFICIAL_MEMBER_SHA_PASS',str(relative),size,flush=True);return dict(file=str(relative),sha256=h.hexdigest(),bytes=size)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3)as pool:members=list(pool.map(one,manifest['files']))
    value=dict(status='OFFICIAL_SLA_BASE_ALL201_SITE_SHA_PASS_NO_MODEL_LOAD',model_root=str(out),repo=manifest['repo'],revision=manifest['revision'],
        original_manifest_sha256=manifest['manifest_sha256'],members=members,total_bytes=sum(r['bytes']for r in members),model_calls=0,optimizer_updates=0,wall_seconds=time.monotonic()-start)
    (root/'ASSET_SITE_READY.json').open('x').write(json.dumps(value,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    try:run(a.root)
    except Exception as e:
        with(a.root/'ASSET_SITE_FAILURE.json').open('x')as f:json.dump(dict(error_type=type(e).__name__,error=str(e),no_automatic_retry=True,optimizer_updates=0,model_calls=0),f,indent=2)
        raise
