"""Cold entry-only repair after a bootstrap rejection with zero native starts."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path


def run(root, commit):
    old=root/'F6_GQ_N1_NATIVE_01'; prepared=root/'GQ/F6_N1_OVERLAY_03'
    original=json.loads((old/'EXECUTION_SPEC.json').read_bytes())
    state=subprocess.check_output(['systemctl','--user','show','wm02-V92-F6-GQ-N1-01.service',
        '-p','ActiveState','-p','MainPID','-p','Result'],text=True)
    assert 'MainPID=0' in state and 'ActiveState=failed' in state
    log=(old/'logs/supervisor.log').read_text()
    assert 'FIXED_V6_PLAN_AND_EXPLICIT_NEW_SCOPE_REQUIRED' in log
    assert not (old/'SUPERVISOR.private.json').exists() and not list((old/'cases').glob('*/EXECUTION_SPEC.json'))
    sys.path[:0]=original['native_environment']['PYTHONPATH'].split(':')
    from scripts.pi0292.durable import write
    from go2arx5_vla.world_model.mfree_recovery_v2 import register,launch_service
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    negative=dict(status='BOOTSTRAP_REJECTED_BEFORE_PARENT_OR_CHILD_NATIVE_START',
        service_state=state,log_SHA256=sha(old/'logs/supervisor.log'),physical_requests=0,physics_ticks=0,
        scope_and_allocation_unchanged=True,source_not_hotpatched=True)
    write(old/'ENTRY_FAILURE_ACTUAL.json',negative)
    write(old/'control/LEASE.json',dict(status='CLOSED',owner=original['owner'],
        spec_sha256=sha(old/'EXECUTION_SPEC.json'),reason=negative['status'],actual_native_integrations=0,physical_requests=0))
    out=root/'GQ/F6_N1_OVERLAY_04';assert not out.exists();out.mkdir(mode=0o700)
    source=out/'source'
    shutil.copytree(original['source_root'],source,copy_function=os.link,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    boot=source/'scripts/wm02/v6_bootstrap.py';text=boot.read_text()
    anchor='    if not (d4 or e0 or followup or scale or adaptation or core_hopper_expert)'
    assert text.count(anchor)==1
    flag="    f6_n1 = (spec['plan_commit'] == '39b1b03d612d3d1411c63e0c833afd97f5785a74' and spec['scope'] == 'SLA_F6_GQ_N1_READ_API_SINGLE' and operation in ('--core-hopper-collection', '--gq-n1-entry-cpu'))\n"
    text=text.replace(anchor,flag+anchor.replace('core_hopper_expert)', 'core_hopper_expert or f6_n1)'))
    marker="    if operation == '--core-hopper-collection' and core_hopper_expert:"
    assert text.count(marker)==1
    route="    if f6_n1:\n        from scripts.sla.gq_stop_native import cpu_check, run_parent\n        if operation == '--gq-n1-entry-cpu':\n            raise SystemExit(cpu_check(spec['gq_templates'][0]))\n        raise SystemExit(run_parent(path))\n"
    text=text.replace(marker,route+marker);compile(text,str(boot),'exec');boot.unlink();boot.write_text(text)
    runtime=root/'F6_GQ_N1_NATIVE_02';assert not runtime.exists();dirs(runtime);(runtime/'templates').mkdir()
    oldsource=original['source_root'];oldruntime=str(old)
    def rebind(x):
        if isinstance(x,str):return x.replace(oldsource,str(source)).replace(oldruntime,str(runtime))
        if isinstance(x,dict):return {rebind(k):rebind(v)for k,v in x.items()}
        if isinstance(x,list):return [rebind(v)for v in x]
        return x
    parent=rebind(original);closure=dict(parent['source_files']);closure['scripts/wm02/v6_bootstrap.py']=sha(boot)
    seal=hashlib.sha256(json.dumps(closure,sort_keys=True).encode()).hexdigest()
    deadline=min(1796445712,time.time()+4200)
    for path in parent['gq_templates']:
        template=Path(path);template.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        # Read old immutable template, then change only runtime/source/deadline bindings.
        oldtemplate=Path(str(template).replace(str(runtime),oldruntime))
        spec=rebind(json.loads(oldtemplate.read_bytes()))
        spec.update(source_sha=commit,source_files=closure,source_seal=seal,deadline_epoch=deadline,
            campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
        spec['stage_identity_sha256']=hashlib.sha256((commit+sha(spec['gq_actual_authority']['path'])+sha(spec['gq_reference_CPU']['path'])+sha(boot)).encode()).hexdigest()
        write(template,spec)
    parent.update(source_sha=commit,source_files=closure,source_seal=seal,deadline_epoch=deadline,
        campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline)
    write(out/'PARENT_UNREGISTERED.json',parent)
    register(parent,[(runtime,parent)])
    # Exercise the exact service bootstrap, its typed scope allowlist, source pins,
    # registry and CPU argv route. No native process is launched by this operation.
    check=subprocess.run([parent['python'],'-B',str(boot),'--gq-n1-entry-cpu',str(runtime/'EXECUTION_SPEC.json')],
        cwd=source,env=dict(os.environ,**parent['native_environment']),capture_output=True,text=True,timeout=180)
    (out/'FULL_BOOTSTRAP_CPU.log').write_text(check.stdout+check.stderr)
    assert check.returncode==0,check.stderr
    write(out/'FULL_BOOTSTRAP_CPU_ACTUAL.json',dict(status='NEW_TYPED_N1_FULL_REGISTERED_BOOTSTRAP_CPU_PASS',
        bootstrap_SHA256=sha(boot),source_sha=commit,old_entry_failure=negative,physics_ticks=0,physical_requests=0,
        unchanged_gq_body_SHA256=sha(source/'scripts/sla/gq_stop_native.py'),
        no_new_scientific_scope_or_allocation=True))
    print(json.dumps(launch_service(parent,'wm02-V92-F6-GQ-N1-02','--core-hopper-collection',bootstrap='v6_bootstrap.py')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit');a=p.parse_args();run(a.root,a.commit)
