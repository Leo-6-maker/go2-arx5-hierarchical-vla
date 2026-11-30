"""Exact cold directory repair after independently confirmed zero-child entry failure."""
from pathlib import Path
import json,os,time,hashlib,subprocess,sys
r=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v92-sla-base-first-20261129-01')
old=r/'F6_GQ_N1_NATIVE_02';p=json.loads((old/'EXECUTION_SPEC.json').read_bytes())
state=subprocess.check_output(['systemctl','--user','show','wm02-V92-F6-GQ-N1-02.service','-p','MainPID','-p','ActiveState'],text=True)
assert 'MainPID=0'in state and'ActiveState=failed'in state
log=(old/'logs/supervisor.log').read_text()
assert 'FileNotFoundError'in log and'    dirs(case_root);register(spec,[(case_root,case)])'in log
assert not(old/'CURRENT_CASE.json').exists()and not list(old.glob('cases/*/EXECUTION_SPEC.json'))
sys.path[:0]=p['native_environment']['PYTHONPATH'].split(':')
from scripts.pi0292.durable import write,OwnerLock
from go2arx5_vla.world_model.mfree_recovery_v2 import register,launch_service
from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
record=dict(status='INDEPENDENTLY_RECONCILED_PARENT_DIRECTORY_ERROR_BEFORE_CHILD_REGISTER_OR_POPEN',physical_requests=0,physics_ticks=0,
 log_SHA256=sha(old/'logs/supervisor.log'),prior_Journal_INTENT_retained=True,service_state=state,no_replay_of_uncertain_native=True)
write(old/'ENTRY_FAILURE_ACTUAL.json',record)
write(old/'control/LEASE.json',dict(status='CLOSED',owner=p['owner'],spec_sha256=sha(old/'EXECUTION_SPEC.json'),physical_requests=0,actual_native_integrations=0))
new=r/'F6_GQ_N1_NATIVE_03';assert not new.exists();dirs(new);(new/'cases').mkdir()
def rebind(v):
 if isinstance(v,str):return v.replace(str(old),str(new))
 if isinstance(v,dict):return {rebind(k):rebind(x)for k,x in v.items()}
 if isinstance(v,list):return [rebind(x)for x in v]
 return v
s=rebind(p);deadline=min(1796445712,time.time()+4200)
for f in s['gq_templates']:
 path=Path(f);path.parent.mkdir(parents=True,exist_ok=True)
 oldpath=Path(str(path).replace(str(new),str(old)));t=rebind(json.loads(oldpath.read_bytes()))
 t.update(deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
 assert Path(t['registered_root']).parent.is_dir()
 write(path,t)
s.update(deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
register(s,[(new,s)])
source=Path(s['source_root']);check=subprocess.run([s['python'],'-B',str(source/'scripts/wm02/v6_bootstrap.py'),'--gq-n1-entry-cpu',str(new/'EXECUTION_SPEC.json')],cwd=source,env=dict(os.environ,**s['native_environment']),capture_output=True,text=True,timeout=180)
write(new/'ENTRY_CPU_ACTUAL.json',dict(returncode=check.returncode,out=check.stdout,err=check.stderr,all_case_parent_directories_present=True,physical_requests=0,physics_ticks=0))
assert check.returncode==0,check.stderr
print(json.dumps(launch_service(s,'wm02-V92-F6-GQ-N1-03','--core-hopper-collection',bootstrap='v6_bootstrap.py')),flush=True)
