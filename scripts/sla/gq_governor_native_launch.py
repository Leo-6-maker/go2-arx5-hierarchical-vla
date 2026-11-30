"""Bind the explicit one-card Governor grant and launch via existing owner once."""
import argparse,hashlib,json,os,subprocess,sys,time
from contextlib import closing
from pathlib import Path


def run(root,commit):
    prepared=root/'GQ/GOVERNOR_NATIVE_OVERLAY_03'
    parent=json.loads((prepared/'PARENT_UNREGISTERED.json').read_bytes())
    proof=json.loads((prepared/'EPISODE_CPU_ACTUAL.json').read_bytes())
    assert proof['status']=='ACTUAL_GOVERNOR_EXECUTE_EPISODE_CPU_BOUNDARY_STUB_REHEARSAL_PASS_NOT_NATIVE'
    source=Path(parent['source_root']);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(source/'scripts/sla/gq_stop_native.py')==proof['exact_episode_source_SHA256']
    authority=root/'GQ/GQ_G40_GOVERNOR_FIRST_USER_ALLOCATION_ACTUAL.json';grant=json.loads(authority.read_bytes())
    assert grant['actual_grant'] and grant['scope']==parent['scope']
    assert grant['native_starts_max']==1 and grant['total_physics_cap']==6204
    assert grant['request_SHA256']==parent['gq_governor_request']['sha256']
    assert os.getuid()==2009 and os.uname().nodename=='corelab-4080s'
    sys.path[:0]=[str(source/'scripts/sla'),*parent['native_environment']['PYTHONPATH'].split(':')]
    from scripts.pi0292.durable import OwnerLock,write
    from go2arx5_vla.world_model.mfree_recovery_v2 import register,launch_service
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    with closing(OwnerLock(root/'GQ_GOVERNOR_DISPATCH.lock')):
        with closing(OwnerLock(parent['mobile_world_lock'])):
            pass
        mem=dict(line.split(':',1)for line in Path('/proc/meminfo').read_text().splitlines())
        assert int(mem['MemAvailable'].split()[0])*1024>=36*1024**3
        disk=os.statvfs(root);assert disk.f_bavail*disk.f_frsize>=60*1024**3
        for p,h in parent['source_files'].items():assert sha(source/p)==h
        runtime=root/'GQ_GOVERNOR_NATIVE_01';assert not runtime.exists()
        dirs(runtime);(runtime/'cases').mkdir();(runtime/'templates').mkdir()
        original=parent['registered_root']
        def rebind(v):
            if isinstance(v,str):return v.replace(original,str(runtime))
            if isinstance(v,dict):return {rebind(k):rebind(x)for k,x in v.items()}
            if isinstance(v,list):return [rebind(x)for x in v]
            return v
        contract=runtime/'RUNTIME_CONTRACT.json';write(contract,dict(scope=parent['scope'],plan_commit=parent['plan_commit'],
            actual_authority=dict(path=str(authority),sha256=sha(authority)),request=parent['gq_governor_request'],
            native_starts_max=1,total_physics_cap=6204,Governor_queries=20,
            actual_movement_criterion='Each finger peak excursion during20queries>=0.5mm, and speed immediately before fault>=1mm/s; return-to-open waveform need not end away from initial position',
            unchanged_WBC_L1_driver_guards_and50ms_25tick_freshness=True,no_TTL_or_contact_qualification=True))
        newparent=rebind(parent);deadline=min(1796445712,time.time()+4200)
        templates=[]
        for old in parent['gq_templates']:
            case=rebind(json.loads(Path(old).read_bytes()))
            case.update(source_sha=commit,gq_actual_authority=dict(path=str(authority),sha256=sha(authority)),
                sim_only_project_authorization=dict(path=str(authority),sha256=sha(authority)),
                gq_runtime_contract=dict(path=str(contract),sha256=sha(contract)),
                stage_identity_sha256=hashlib.sha256((commit+sha(authority)+case['source_seal']).encode()).hexdigest(),
                deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
            path=runtime/'templates'/Path(old).name;write(path,case);templates.append(str(path))
        assert len(templates)==1
        newparent.update(source_sha=commit,gq_templates=templates,
            gq_actual_authority=dict(path=str(authority),sha256=sha(authority)),
            sim_only_project_authorization=dict(path=str(authority),sha256=sha(authority)),
            gq_runtime_contract=dict(path=str(contract),sha256=sha(contract)),
            deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
        unregistered=runtime/'PARENT_UNREGISTERED.json';write(unregistered,newparent)
        # Validate strict actual grant, then the complete service bootstrap CPU route.
        code='from scripts.sla.gq_stop_native import validate,read;validate(read('+repr(templates[0])+'))'
        env=dict(os.environ,**newparent['native_environment'])
        strict=subprocess.run([newparent['python'],'-B','-c',code],cwd=source,env=env,capture_output=True,text=True,timeout=30)
        assert strict.returncode==0,strict.stderr
        boot=source/'scripts/wm02/v6_bootstrap.py'
        checked=subprocess.run([newparent['python'],'-B',str(boot),'--gq-gov-entry-cpu',str(unregistered)],
            cwd=source,env=env,capture_output=True,text=True,timeout=180)
        (runtime/'ENTRY_CPU.log').write_text(checked.stdout+checked.stderr);assert checked.returncode==0,checked.stderr
        write(runtime/'ENTRY_CPU_ACTUAL.json',dict(status='APPROVED_EXACT_G40_GOVERNOR_FULL_ENTRY_CPU_PASS_NOT_STARTED',
            source_commit=commit,source_seal=newparent['source_seal'],authority_SHA256=sha(authority),
            strict_native_scope_grant_validated=True,cases_parent_directory_present=True,new_physics_ticks=0))
        register(newparent,[(runtime,newparent)])
        print(json.dumps(launch_service(newparent,'wm02-V92-G40-GOVERNOR-NATIVE-01',
            '--core-hopper-collection',bootstrap='v6_bootstrap.py')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');a=p.parse_args();run(a.root,a.commit)
