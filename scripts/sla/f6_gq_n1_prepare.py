"""New single-card scope on the previously qualified GQ runner/clock/owner."""
import argparse
import copy
import errno
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from v91_runtime_audit import sha, write

SCOPE = 'SLA_F6_GQ_N1_READ_API_SINGLE'
PLAN = '39b1b03d612d3d1411c63e0c833afd97f5785a74'

VALIDATE = '''def validate(spec):
    authority=read_pin(spec['gq_actual_authority'])
    assert authority['actual_grant'] and authority['native_starts_max']==1 and authority['total_physics_cap']==6204
    assert authority['status']=='USER_APPROVED_GQ_N1_READ_API_SINGLE_NO_CONTACT_STOP_CARD'
    assert spec['scope']==spec['role']==spec['registry_scope']==SCOPE and spec['plan_commit']==PLAN
    assert spec['max_ticks']==6204 and spec['gq_card_id']=='GQ-F6-G40-READAPI-STOP-01'
    assert spec['new_model_generations_budget']==spec['new_optimizer_updates_budget']==spec['new_training_visits_budget']==0
    assert spec['new_physical_requests_budget']==1 and not spec['expert_training_eligible']
    proof=read_pin(spec['gq_reference_CPU'])
    assert proof['normal_control_and_fault_results_unchanged'] and proof['physics_ticks']==0
    assert sha(spec['outer_library'])==proof['qualified_API_driver_SHA256']
    assert sha(spec['gq_step_observer'])==proof['observer_library_SHA256']
    assert spec['native_environment']['GQ_REFERENCE_TRACE'].endswith('GQ_REFERENCE.private.bin')
    for path,digest in spec['frozen_files'].items():assert sha(path)==digest,('FROZEN_EXECUTOR_CHANGED',path)
    for path,digest in spec['source_files'].items():assert sha(Path(spec['source_root'])/path)==digest
    assert os.getuid()==2009 and os.uname().nodename=='corelab-4080s'


'''

AUDIT = '''def audit(spec,out):
    original=audit_original(spec,out)
    from gq_step_trace import events
    import struct
    fmt=struct.Struct('<8sIIQdQ4d2QII')
    data=(out/'GQ_REFERENCE.private.bin').read_bytes();assert len(data)%fmt.size==0
    refs=list(fmt.iter_unpack(data));steps=list(events(out/'GQ_STEPS.private.bin'))
    assert len(refs)==len(steps) and len(refs)>=12408
    for r,s in zip(refs,steps,strict=True):
        assert r[0]==b'GQREF01\\0' and r[1]==s['kind'] and r[3]==s['call']
        assert r[4]==s['time'] and r[5]==s['tid'] and r[-1]==1
    normal=[r for r in refs if r[1]==1 and r[3]==6203]
    fault=[r for r in refs if r[1]==1 and r[3]==6204]
    assert len(normal)==len(fault)==1 and normal[0][10]==147 and fault[0][10]==147
    assert normal[0][-2]==3 and fault[0][-2]&4
    assert normal[0][4]==fault[0][4] and normal[0][6:10]==fault[0][6:10]
    actual=json.loads((out/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()[-1])
    assert actual['native_end_step']==6203 and actual['gripper_command']['sequence']==normal[0][10]
    original.update(status='GQ_N1_ACTUAL_READ_API_AND_INVALID_PACKET_STOP_QUALIFIED_ONLY',
        reference_records=len(refs),same_thread_step_clock_joins=len(refs),
        actual_pre_fault_consumed_sequence=147,fault_not_accepted_as_new_command=True,
        actual_internal_slew_references_not_measured_joint_positions=True,
        reference_trace_SHA256=sha(out/'GQ_REFERENCE.private.bin'),
        whole_TTL_Governor_contact_and_WBC_selected_reference_not_qualified=True)
    return original


'''


def stage(root, commit):
    scope = root / 'F6'; auth = root / 'GQ/F6_GQ_N1_USER_ALLOCATION_ACTUAL.json'
    a = json.loads(auth.read_bytes()); assert a['actual_grant'] and a['native_starts_max'] == 1
    request = root / 'GQ/F6_GQ_READ_API_NATIVE_REQUEST.json'
    assert sha(request) == a['request_SHA256']
    previous = json.loads((root / 'GQ_STOP_NATIVE_04/control/LEASE.json').read_bytes()); assert previous['status'] == 'CLOSED'
    previous_spec = json.loads((root / 'GQ_STOP_NATIVE_04/EXECUTION_SPEC.json').read_bytes())
    original = Path(previous_spec['source_root']); closure = dict(previous_spec['source_files'])
    for name, expected in closure.items(): assert sha(original / name) == expected
    out = root / 'GQ/F6_N1_OVERLAY_03'; assert not out.exists(); out.mkdir(mode=0o700)
    source = out / 'source'
    def copied(source,target):
        try: os.link(source,target)
        except OSError as exc:
            if exc.errno != errno.EXDEV: raise
            shutil.copyfile(source,target)
    shutil.copytree(original, source, copy_function=copied, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    target = source / 'scripts/sla/gq_stop_native.py'; text = target.read_text()
    text = text.replace("SCOPE='SLA_V92_GQ_STOP_NATIVE_2CARD'", 'SCOPE=' + repr(SCOPE))
    text = text.replace("PLAN='a31c0c1fcff0ac40082b619fbfab2e60ef285d56'", 'PLAN=' + repr(PLAN))
    start, end = text.index('def validate(spec):'), text.index('def allow_fault_boundary(')
    text = text[:start] + VALIDATE + text[end:]
    text = text.replace('def audit(spec,out):', 'def audit_original(spec,out):')
    text = text.replace('def run_case(path,lock_fd):', AUDIT + 'def run_case(path,lock_fd):')
    text = text.replace('len(results)==2', 'len(results)==1').replace("'TWO_STOP_CARDS_CLOSED'", "'ONE_READ_API_STOP_CARD_CLOSED'")
    compile(text, str(target), 'exec'); target.unlink(); target.write_text(text)
    closure[str(target.relative_to(source))] = sha(target)
    bootstrap = source / 'scripts/wm02/v6_bootstrap.py'
    text = bootstrap.read_text(); old = 'SLA_V92_GQ_STOP_NATIVE_2CARD'
    if old in text:
        bootstrap.unlink(); bootstrap.write_text(text.replace(old, SCOPE))
        closure[str(bootstrap.relative_to(source))] = sha(bootstrap)
    # The actual advance/freshness body is unchanged from the successful ending03.
    clock = source / 'src/go2arx5_vla/world_model/target_sequential.py'
    clock_proof = json.loads((root / 'GQ/FAULT_GRANT_FULL_ENTRY_CPU_01/ACTUAL.json').read_bytes())
    assert sha(clock) == clock_proof['prepared_new_source_SHA256']
    proof = root / 'GQ/F6_READ_API_OBSERVER_CPU_01/ACTUAL.json'
    p = json.loads(proof.read_bytes())
    driver = root / 'GQ/REFERENCE_TELEMETRY_CPU_01/G40_STOP_LATCH/task_actuation.so'
    observer = proof.parent / 'gq_reference_observer.so'
    assert sha(driver) == p['qualified_API_driver_SHA256'] and sha(observer) == p['observer_library_SHA256']
    contract=out/'RUNTIME_CONTRACT.json'
    write(contract,dict(scope=SCOPE,plan_commit=PLAN,actual_authority=dict(path=str(auth),sha256=sha(auth)),
        new_read_API_CPU=dict(path=str(proof),sha256=sha(proof)),normal_waveform_and_fault_clock_unchanged=True,
        starts=1,actual_tick_cap=6204,not_Governor_or_TTL_or_contact_qualification=True))
    templates = previous_spec['gq_templates']; oldspec = json.loads(Path(templates[0]).read_bytes())
    runtime = root / 'F6_GQ_N1_NATIVE_01'; assert not runtime.exists()
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(runtime); (runtime / 'templates').mkdir()
    name = 'GQ-F6-G40-READAPI-STOP-01'; case_root = runtime / 'cases' / name
    deadline = min(1796445712, time.time() + 4200)
    spec = copy.deepcopy(oldspec)
    env = dict(spec['native_environment']); env.update(PYTHONPATH=f'{source}:{source}/src:' + env['PYTHONPATH'],
        TMPDIR=str(case_root / 'tmp'), XDG_CACHE_HOME=str(case_root / 'cache'), ROS_LOG_DIR=str(case_root / 'logs/ros'),
        GQ_STEP_TRACE=str(case_root / 'native-01/GQ_STEPS.private.bin'), GQ_SIGNAL_IDENTITY=str(case_root / 'native-01/GQ_SIGNAL.private.tsv'),
        GQ_REFERENCE_TRACE=str(case_root / 'native-01/GQ_REFERENCE.private.bin'))
    spec.update(source_sha=commit,source_root=str(source),source_files=closure,source_seal=hashlib.sha256(json.dumps(closure,sort_keys=True).encode()).hexdigest(),
        registry_scope=SCOPE,scope=SCOPE,role=SCOPE,plan_commit=PLAN,goal_plan_sha=PLAN,
        registered_root=str(case_root),campaign_root=str(runtime),mobile_group=str(runtime),unattended_control=str(runtime/'control'),collection_root=str(runtime/'technical-records'),
        gq_card_id=name,gq_variant='G40_STOP_LATCH',gq_actual_authority=dict(path=str(auth),sha256=sha(auth)),
        gq_runtime_contract=dict(path=str(contract),sha256=sha(contract)),
        gq_reference_CPU=dict(path=str(proof),sha256=sha(proof)),gq_step_observer=str(observer),outer_library=str(driver),
        sim_only_project_authorization=dict(path=str(auth),sha256=sha(auth)),native_environment=env,
        deadline_epoch=deadline,campaign_deadline_epoch=deadline,allocation_deadline_epoch=deadline,
        logs=str(case_root/'logs'),tmp=str(case_root/'tmp'),cache=str(case_root/'cache'),data=str(case_root/'data'))
    for path in (driver,observer): spec['frozen_files'][str(path)] = sha(path)
    spec['stage_identity_sha256'] = hashlib.sha256((commit+sha(auth)+sha(proof)).encode()).hexdigest()
    template = runtime/'templates'/(name+'.json');write(template,spec)
    parent = copy.deepcopy(previous_spec); parent.update(source_sha=commit,source_root=str(source),source_files=closure,source_seal=spec['source_seal'],
        registry_scope=SCOPE,scope=SCOPE,role=SCOPE,plan_commit=PLAN,goal_plan_sha=PLAN,
        registered_root=str(runtime),campaign_root=str(runtime),mobile_group=str(runtime),gq_templates=[str(template)],
        gq_actual_authority=dict(path=str(auth),sha256=sha(auth)),deadline_epoch=deadline,campaign_deadline_epoch=deadline,new_physical_requests_budget=1,
        gq_runtime_contract=dict(path=str(contract),sha256=sha(contract)),
        logs=str(runtime/'logs'),tmp=str(runtime/'tmp'),cache=str(runtime/'cache'),data=str(runtime/'data'))
    parent['native_environment'] = dict(previous_spec['native_environment'],PYTHONPATH=f'{source}:{source}/src:'+previous_spec['native_environment']['PYTHONPATH'])
    write(out/'PARENT_UNREGISTERED.json',parent)
    check = subprocess.run([spec['python'],'-B',str(target),'--cpu',str(template)],cwd=source,env=dict(os.environ,**env),capture_output=True,text=True,timeout=180)
    (out/'CPU.log').write_text(check.stdout+check.stderr);assert check.returncode==0,check.stderr
    write(out/'ACTUAL.json',dict(status='F6_N1_SINGLE_CARD_FULL_NATIVE_ENTRY_CPU_BOUND_NOT_STARTED',source_sha=commit,
        parent_template=str(out/'PARENT_UNREGISTERED.json'),parent_SHA256=sha(out/'PARENT_UNREGISTERED.json'),
        new_driver_API_SHA256=sha(driver),new_observer_SHA256=sha(observer),clock_source_exact_previous_qualified=True,
        allocated_starts=1,allocated_ticks=6204,physics_ticks=0,model_calls=0,optimizer_updates=0))
    print(out/'ACTUAL.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('commit')
    a=p.parse_args();stage(a.root,a.commit)
