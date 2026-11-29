"""Retire only three closed V65 STEP2800 blobs under the user's V8 authority.

All metadata is retained. STEP2800 becomes non-restorable; final3K is protected.
This is a one-shot exact-file operation, never a recursive directory deletion.
"""
import argparse,hashlib,json,os,stat,subprocess,time
from pathlib import Path
from v8_minimal_retirement_readback import CAPSULE,SUCCESSOR,FILES,SEAL,TERMINAL,SUCCESSOR_SEAL,SUCCESSOR_TERMINAL

Q='/cm/shared/apps/pbspro/current/bin/'
PREPARED_CORE='/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/v8-step2800-retirement-check-20261129-01/PRE_RESTORE.json'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())

def run(output,pre_restore_sha):
    if os.getuid()!=22182 or len(pre_restore_sha)!=64 or output.exists():raise ValueError('Exact owner/fresh retirement intent required')
    group=CAPSULE/'run/STEP2800'
    if group.is_symlink()or group.resolve()!=group:raise ValueError('Exact lexical endpoint only')
    protected={CAPSULE/'run/STEP2800_SEALED.json':SEAL,CAPSULE/'run/TERMINAL.json':TERMINAL,
        SUCCESSOR/'run/STEP3000_SEALED.json':SUCCESSOR_SEAL,SUCCESSOR/'run/TERMINAL.json':SUCCESSOR_TERMINAL}
    for p,h in protected.items():
        if sha(p)!=h:raise ValueError('Closed endpoint identity changed')
    seal=json.loads((CAPSULE/'run/STEP2800_SEALED.json').read_bytes())
    for job in ('737920.hopper-m-02','737978.hopper-m-02'):
        p=subprocess.run([Q+'qstat','-xf',job],capture_output=True,text=True,check=True,timeout=25)
        if 'job_state = F'not in p.stdout or 'Exit_status = 0'not in p.stdout:raise ValueError('Closed lineage not F/0')
    q=subprocess.run([Q+'qselect','-u','e1192548'],capture_output=True,text=True,check=True,timeout=25)
    if q.stdout.strip():raise ValueError('An own job is queued/running; reconcile first')
    candidates=[]
    for rel,h in FILES.items():
        p=group/rel;s=p.lstat()
        if p.resolve()!=p or not stat.S_ISREG(s.st_mode)or s.st_uid!=os.getuid()or s.st_nlink!=1:raise ValueError('Exact independent own regular file required')
        if seal['files'].get(rel)!=h or sha(p)!=h:raise ValueError('Current full payload SHA differs')
        s2=p.lstat()
        if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(s2.st_dev,s2.st_ino,s2.st_size,s2.st_mtime_ns):raise ValueError('Payload changed during hash')
        candidates.append(dict(path=str(p),relative=rel,sha256=h,device=s.st_dev,inode=s.st_ino,nlink=s.st_nlink,bytes=s.st_size,allocated_bytes=s.st_blocks*512))
    remaining={r:h for r,h in seal['files'].items()if r not in FILES}
    if len(remaining)!=11 or any(sha(group/r)!=h for r,h in remaining.items()):raise ValueError('Preserved eleven members changed')
    opened=[];restricted=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            if proc.stat().st_uid!=os.getuid():continue
            argv=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            comm=(proc/'comm').read_text().strip()
            if str(group)in argv and int(proc.name)!=os.getpid():raise ValueError('An active process references the retired endpoint')
            for fd in(proc/'fd').iterdir():
                try:
                    if os.readlink(fd).removesuffix(' (deleted)')in{r['path']for r in candidates}:opened.append(str(fd))
                except FileNotFoundError:pass
        except PermissionError as e:
            comm=(proc/'comm').read_text().strip()
            restricted.append(dict(pid=int(proc.name),comm=comm,errno=e.errno,coverage='FD_UNKNOWN_SESSION_NOT_APPLICATION'))
            if comm not in('sshd-session','sshd','(sd-pam)'):raise ValueError('Unknown application FD access denied')
        except(FileNotFoundError,ProcessLookupError):pass
    if opened:raise ValueError('A selected blob has an observed open descriptor')
    before=os.statvfs(group);output.mkdir(mode=0o700)
    intent=dict(scope='V8_EXACT_CLOSED_V65_STEP2800_THREE_BLOB_RETIREMENT',status='READY_THREE_FILES_SHA_VERIFIED',
        authority='USER_V8_POINTS_7_8_20261129',wall_time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        code_sha256=sha(Path(__file__)),pre_restore=dict(path=PREPARED_CORE,sha256=pre_restore_sha),
        original_endpoint=str(group),original_seal_sha256=SEAL,protected_final3K_seal=SUCCESSOR_SEAL,
        payloads=candidates,preserved_members=remaining,protected_metadata={str(p):h for p,h in protected.items()},
        restricted_session_FDs=restricted,observed_open_payloads=opened,own_live_PBS_jobs=[],
        bytes_free_before=before.f_bavail*before.f_frsize,
        allocated_bytes_selected=sum(r['allocated_bytes']for r in candidates),
        consequence='STEP2800_NO_LONGER_RESTORABLE_AND_OLD_WHOLE_CHAIN_PAYLOAD_CHECK_INVALID; FINAL_1K_3K_AND_HISTORY_RETAINED',
        model_updates=0,physics_ticks=0)
    write(output/'INTENT.json',intent)
    for i,row in enumerate(candidates):
        p=Path(row['path']);s=p.lstat()
        if(s.st_dev,s.st_ino,s.st_nlink,s.st_size)!=(row['device'],row['inode'],1,row['bytes']):raise ValueError('File changed after intent')
        write(output/f'{i}.UNLINK_INTENT.json',row)
        p.unlink()
        fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
        write(output/f'{i}.UNLINK_APPLIED.json',dict(**row,exists_after=p.exists()))
    after=os.statvfs(group)
    if any(sha(group/r)!=h for r,h in remaining.items())or any(sha(p)!=h for p,h in protected.items()):raise ValueError('Preserved files changed')
    actual=dict(**intent,status='THREE_PAYLOADS_UNLINKED_POST_CORE_RESTORE_PENDING',deleted_files=3,
        deleted_allocated_bytes=sum(r['allocated_bytes']for r in candidates),
        bytes_free_after=after.f_bavail*after.f_frsize,filesystem_free_delta_bytes=(after.f_bavail-before.f_bavail)*after.f_frsize,
        post_local_preserved_SHA_pass=True,post_Core_reader_verified=False,
        no_recursive_deletion=True,protected_R4_FE_assets_changed=False)
    write(output/'ACTUAL.json',actual);print(json.dumps(actual,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('pre_restore_sha');a=p.parse_args();run(**vars(a))
