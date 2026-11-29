"""Core-only full SHA readback of cached official base/teacher and pinned source.

No model, optimizer, PBS submission or physics. Historical assets are read-only.
"""
import argparse,hashlib,json,os,tarfile,time,urllib.request
from pathlib import Path

PLAN='9df4a3a999890a02ae43fec7292b7f143c1500ef'
UPSTREAM='db09d6141f58b113261aaba840a835df5883c2cc'
PROJECT=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02')
ASSETS={
 'base':('sla-base-assets-20261112-01','haofuly/SLA_base','5bbdf3012ab643554aa2eb83ddeae9ace3dce476'),
 'teacher':('sla-omnivggt-assets-20261112-01','haofuly/SLA_training_component','4a0917605798f1e8a645153ab8cdfb12aa453354')}
EXPECTED_BLOBS={
 'SLA/src/openpi/external_config/train_robotwin.py':'fbb29c9c24f23eb2de34fd8f9b8df98a05866ce7',
 'SLA/src/openpi/models/pi0_align.py':'8501371531b5338a9e85d70a66ad95d421e3313b',
 'SLA/scripts/train_align.py':'c760269bf532e1216bf4492ef84a031c415c7926',
 'SLA/src/openpi/training/data_loader.py':'de4445d6ac64a5703bd9268556f55e147c2386ab',
 'SLA/src/openpi/training/optimizer.py':'1d1cc9d7e53656f671468054be45f09b97529b96',
 'SLA/src/openpi/models/pi0_config.py':'b0f6b662ac1450e31721f9860145496720e26b5e'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def write(p,v):
 with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def run(root):
 if root.resolve()!=PROJECT/'sla-v9-base-multisource-20261129-01':raise ValueError('Exact new project root')
 out=root/'P1_ASSETS';out.mkdir(mode=0o700)
 start=time.monotonic();write(out/'START.json',dict(plan_sha=PLAN,code_sha256=sha(Path(__file__)),pid=os.getpid(),optimizer_updates=0))
 result=dict(plan_sha=PLAN,assets={},upstream={},model_loads=0,optimizer_updates=0,physics_ticks=0)
 try:
  for role,(folder,repo,revision)in ASSETS.items():
   base=PROJECT/folder;manifest=base/'BYTE_MANIFEST.private.json';body=json.loads(manifest.read_bytes())
   if(body['repo'],body['revision'])!=(repo,revision):raise ValueError('Official cached asset identity changed')
   verified=[]
   for row in body['files']:
    rel=Path(row['file']);p=base/'model'/rel
    if rel.is_absolute()or'..'in rel.parts or not p.resolve().is_relative_to((base/'model').resolve()):raise ValueError('Asset member escapes declared root')
    stat=p.stat();digest=sha(p)
    if stat.st_size!=row['bytes']or digest!=row['sha256']:raise ValueError('Official cached asset member changed: '+str(p))
    verified.append(dict(file=str(rel),bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,sha256=digest))
   result['assets'][role]=dict(repo=repo,revision=revision,path=str(base/'model'),manifest_sha256=sha(manifest),
       files=verified,bytes=sum(r['bytes']for r in verified),all_members_current_SHA256_verified=True,
       load_scope='OFFICIAL_BYTES_ONLY_NO_PROJECT_POSTTRAINED_INITIALIZATION',license_files=[r for r in verified if 'license'in r['file'].lower()])
   write(out/(role.upper()+'_BYTE_READBACK.json'),result['assets'][role]);print(role,'ALL_CURRENT_BYTES_SHA_PASS',flush=True)
  archive=out/f'Spatial-Forcing-{UPSTREAM}.tar.gz'
  url='https://api.github.com/repos/OpenHelix-Team/Spatial-Forcing/tarball/'+UPSTREAM
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SLA-V9-authorized-research'}),timeout=45)as src,archive.open('xb')as dst:
   total=0
   while True:
    chunk=src.read(1024**2)
    if not chunk:break
    total+=len(chunk)
    if total>256*1024**2:raise ValueError('Bounded source archive exceeds256MiB; no bulk weights')
    dst.write(chunk)
  tree=out/'UPSTREAM';tree.mkdir(mode=0o700);members=[]
  with tarfile.open(archive,'r:gz')as tar:
   names=tar.getmembers();prefix=Path(names[0].name).parts[0]
   if not prefix.endswith(UPSTREAM[:7]):raise ValueError('Unexpected commit archive root')
   for m in names:
    parts=Path(m.name).parts
    if parts[0]!=prefix or'..'in parts or Path(m.name).is_absolute():raise ValueError('Unsafe source archive path')
    rel=Path(*parts[1:]);p=tree/rel
    if m.isdir():p.mkdir(parents=True,exist_ok=True);continue
    if not m.isfile():raise ValueError('Non-regular source member requires explicit review')
    p.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(m)as s,p.open('xb')as d:
     while True:
      b=s.read(1024**2)
      if not b:break
      d.write(b)
    members.append(dict(file=str(rel),bytes=m.size,sha256=sha(p)))
  for rel,expected in EXPECTED_BLOBS.items():
   data=(tree/rel).read_bytes();actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
   if actual!=expected:raise ValueError('Fetched source does not match separately read GitHub commit blob')
  result['upstream']=dict(repo='OpenHelix-Team/Spatial-Forcing',commit=UPSTREAM,path=str(tree),archive_sha256=sha(archive),
      bytes=archive.stat().st_size,members=members,independent_GitHub_blobs_verified=EXPECTED_BLOBS,
      license_files=[r for r in members if 'license'in r['file'].lower()])
  result.update(status='OFFICIAL_BASE_TEACHER_CURRENT_FULL_SHA_AND_PINNED_UPSTREAM_PASS',wall_seconds=time.monotonic()-start)
  write(out/'ACTUAL.json',result);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)
 except Exception as e:
  write(out/'FAILURE.json',dict(**result,status='ASSET_AUDIT_TECHNICAL_FAILURE',error=type(e).__name__+': '+str(e),wall_seconds=time.monotonic()-start));raise

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
