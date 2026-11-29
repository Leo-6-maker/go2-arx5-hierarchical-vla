"""Two explicitly allocated native STOP cards on the existing owner/Journal.

No model, Teacher/data admission, new scheduler or automatic retry. The
technical invalid packet is injected only at its registered fault boundary.
"""
import argparse,hashlib,json,os,signal,struct,subprocess,sys,time,traceback
from contextlib import closing
from pathlib import Path
import numpy as np

SCOPE='SLA_V92_GQ_STOP_NATIVE_2CARD'
PLAN='a31c0c1fcff0ac40082b619fbfab2e60ef285d56'


def read(path):return json.loads(Path(path).read_bytes())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def pin(path):return dict(path=str(path),sha256=sha(path))


def read_pin(value):
    assert sha(value['path'])==value['sha256'];return read(value['path'])


def jaw_fraction_grid(first_index):
    from scripts.pi0294.task_gripper_contract import WORKING_OPEN,MECHANICAL_TRAVEL,require_working_target
    t=.05*(first_index+np.arange(40,dtype=np.float64))
    fraction=(WORKING_OPEN-.020*np.minimum(t,.95))/MECHANICAL_TRAVEL
    require_working_target(fraction)
    return fraction


def validate(spec):
    authority=read_pin(spec['gq_actual_authority'])
    assert authority['actual_grant']and authority['native_starts_max']==2 and authority['total_physics_cap']==12408
    assert spec['scope']==spec['role']==spec['registry_scope']==SCOPE and spec['plan_commit']==PLAN
    assert spec['max_ticks']==6204 and spec['sim_only_role']=='GQ_STOP'
    assert spec['gq_card_id']in authority['cards']and spec['gq_variant']in('G40_STOP_LATCH','G60_STOP_LATCH')
    assert spec['new_model_generations_budget']==spec['new_optimizer_updates_budget']==spec['new_training_visits_budget']==0
    assert spec['new_physical_requests_budget']==1 and not spec['expert_training_eligible']
    proof=read_pin(spec['gq_driver_CPU'])
    assert proof['both_fingers_prevalidated_before_packet_acceptance_or_any_motor_write']
    assert proof['motor_physics_position_velocity_caps_and_PD_unchanged']
    assert sha(spec['outer_library'])==proof['variants'][spec['gq_variant']]['library_SHA256']
    observer=read_pin(spec['gq_observer_CPU'])
    assert observer['pre_step_driver_fault_ctrl_and_state_unchanged']
    assert sha(spec['gq_step_observer'])==observer['library_SHA256']
    for path,digest in spec['frozen_files'].items():assert sha(path)==digest,('FROZEN_EXECUTOR_CHANGED',path)
    for path,digest in spec['source_files'].items():assert sha(Path(spec['source_root'])/path)==digest,('SOURCE_CLOSURE_CHANGED',path)
    assert os.getuid()==2009 and os.uname().nodename=='corelab-4080s'


def allow_fault_boundary(adapter,ticks):
    """The only extra clock grant: one potentially detecting tick, never retry."""
    spec=adapter.spec
    if spec.get('scope')!=SCOPE or ticks!=6204 or spec['max_ticks']!=6204:return False
    if adapter.observe()['step']!=6203:return False
    intent=read(adapter.output/'GQ_FAULT_INTENT.json')
    from go2arx5_vla.world_model.native_live_control_v3 import live_path
    if sha(live_path(adapter,'gripper.bin'))!=intent['invalid_packet_SHA256']:return False
    log=adapter.output/'CLOCK_RESUME_REQUESTS.jsonl'
    if log.exists()and any(json.loads(x)['requested_step']==6204 for x in log.read_text().splitlines()):return False
    return True


def mapped(adapter):
    from go2arx5_vla.world_model.target_sequential import owned_simulator_pid
    wrapper=next(p for name,p in adapter.processes if name=='sim');pid=owned_simulator_pid(wrapper.pid,adapter.spec['native_binary'])
    paths=set()
    for line in(Path('/proc')/str(pid)/'maps').read_text().splitlines():
        f=line.split(None,5)
        if len(f)==6 and f[5].startswith('/'):paths.add(f[5])
    required=[adapter.spec[n]for n in ('gq_step_observer','trace_library','mobile_safety_library','outer_library','observer_library')]
    assert all(path in paths for path in required)
    assert sha(Path('/proc')/str(pid)/'exe')==adapter.spec['frozen_files'][adapter.spec['native_binary']]
    controller=next(p for name,p in adapter.processes if name=='controller')
    assert sha(Path('/proc')/str(controller.pid)/'exe')=='9e8ce46837d09bc39ae04d4b49f1ce4dd8c8c2d31bea39eac56c5806d108c1f3'
    return dict(sim_pid=pid,controller_pid=controller.pid,ordered_expected_preload=required,
        loaded_library_SHA256={path:sha(path)for path in required},
        controller_SHA256=sha(Path('/proc')/str(controller.pid)/'exe'),
        process_signal_status=[x for x in(Path('/proc')/str(pid)/'status').read_text().splitlines()if x.startswith(('SigCgt:','SigIgn:','SigBlk:'))])


def execute_episode(adapter):
    from scripts.pi0291_arx5_data.native_dataset import pose10
    from scripts.wm02.mobile_boundary_runner_v1 import arm,install,consume
    from scripts.pi0292.durable import write
    from go2arx5_vla.world_model.native_live_control_v3 import live_path
    from scripts.pi0294.task_gripper_contract import WORKING_OPEN,MECHANICAL_TRAVEL
    adapter.prepare_dynamic();mount=arm(adapter);sample=adapter.measured_task_state()
    hold=np.repeat(pose10(sample['tcp'],WORKING_OPEN/MECHANICAL_TRAVEL)[None],40,axis=0)
    base=np.repeat(mount[None],41,axis=0)
    for i in range(128):
        if i%7==0:install(adapter,hold,base)
        sample,_=consume(adapter,hold,sequence=i)
    assert adapter.observe()['step']==5703
    write(adapter.output/'GQ_LOADED_BEFORE_MOTION.private.json',mapped(adapter))
    initial=np.array(sample['finger_q'],dtype=float);assert initial.shape==(2,)
    for i in range(20):
        action=hold.copy();action[:,9]=jaw_fraction_grid(i)
        if i%7==0:install(adapter,action,base)
        sample,_=consume(adapter,action,sequence=128+i)
    before=adapter.observe();assert before['step']==6203
    state=adapter.measured_task_state();finger=np.array(state['finger_q'],dtype=float)
    raw=before['qvel'];m=adapter.actual_state.model
    velocity=np.array([raw[m.jnt_dofadr[m.joint('task_'+side+'_slide').id]]for side in('left','right')])
    assert np.all(abs(finger-initial)>=.0005)and np.all(abs(velocity)>=.001),'REGISTERED_ACTIVE_MOTION_NOT_PRESENT'
    assert not state['left_object_contact']and not state['right_object_contact'],'UNEXPECTED_PAD_CONTACT'
    last=json.loads((adapter.output/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()[-1])
    assert last['native_end_step']==6203 and last['gripper_command']['sequence']==147
    source=float(before['time_s']);packet=struct.pack('<8sQddd',b'GRTGRIP1',148,source,.043/.044,source+.4)
    intent=dict(boundary_native_step=6203,boundary_native_time_s=source,pre_fault_fingers_m=finger.tolist(),
        pre_fault_velocity_m_s=velocity.tolist(),previous_actual_atom=last,
        intended_invalid_field='opening',invalid_packet_SHA256=hashlib.sha256(packet).hexdigest())
    write(adapter.output/'GQ_FAULT_INTENT.json',intent)
    path=live_path(adapter,'gripper.bin');pending=path.with_suffix('.pending')
    with pending.open('xb')as f:f.write(packet)
    os.replace(pending,path)
    observed=None
    try:adapter.advance_to(6204)
    except BaseException as exc:observed=dict(type=type(exc).__name__,message=str(exc))
    write(adapter.output/'GQ_FAULT_RETURN.json',dict(expected_native_exit_or_refused_grant=observed,
        actual_state_step=adapter.observe()['step']))
    # Do not publish a second ENTER or another reference after STOP. Repeated
    # requests are explicitly refused from the observed terminated owner.
    until=time.monotonic()+10
    wrapper=next(p for name,p in adapter.processes if name=='sim')
    while wrapper.poll()is None and time.monotonic()<until:time.sleep(.02)
    assert wrapper.poll()is not None,'NATIVE_OWNER_DID_NOT_TERMINATE_AFTER_FAULT'
    write(adapter.output/'GQ_POST_STOP_REQUESTS.json',dict(requested_targets=[6204,6204],published_ENTER=0,
        newly_installed_references=0,reason='OWNED_NATIVE_WRAPPER_ALREADY_TERMINATED',wrapper_exit=wrapper.poll()))
    return intent


def audit(spec,out):
    from gq_step_trace import pairs
    from go2arx5_vla.world_model.multitask_state_v6 import packets
    from go2arx5_vla.world_model.init_trace_reader import read_trace
    steps=list(pairs(out/'GQ_STEPS.private.bin'));assert steps
    positive=[(b,a)for b,a in steps if a['time']>b['time']]
    assert len(positive)<=6204
    for b,a in positive:assert abs(a['time']-b['time']-.002)<1e-9
    actual=max(a['actual_steps']for b,a in steps)
    assert actual==len(positive)
    count=sum(1 for _ in packets(out/'state.bin.journal'))
    assert count==actual==6203,'ACTUAL_COUNTER_JOURNAL_OR_EXPECTED_BOUNDARY_MISMATCH'
    inner=read_trace(out/'init.trace')
    for kind,offset in ((11,1),(12,0)):
        rr=[x for x in inner if x['kind']==kind]
        assert len(rr)==actual and [x['token']for x in rr]==list(range(1,actual+1))
        assert all(abs(x['sim_time_s']-.002*(x['token']-offset))<1e-8 for x in rr)
    faults=[(b,a)for b,a in steps if b['actual_steps']==6203]
    assert faults and all(a['actual_steps']==6203 and a['time']==b['time']for b,a in faults)
    for b,a in faults:
        assert np.array_equal(a['q'],b['q'])and np.array_equal(a['v'],b['v'])and np.array_equal(a['ctrl'],b['ctrl'])
    errors=(out/'task_errors.txt').read_text().splitlines();assert errors==['INVALID_GRIPPER_PACKET']
    signal_rows=[x.split('\t')for x in(out/'GQ_SIGNAL.private.tsv').read_text().splitlines()]
    assert any(float(x[2])>=11.406-1e-8 and x[5]==spec['native_binary']and x[6]=='_Z13signalHandleri'for x in signal_rows)
    installs=[json.loads(x)for x in(out/'COMMANDS.private.jsonl').read_text().splitlines()]
    assert not any(x.get('native_step',0)>6203 and x.get('phase')=='proposed'for x in installs)
    return dict(status='GQ_STOP_INVALID_PACKET_QUALIFIED_ONLY',actual_integrations=actual,driver_journal_samples=count,
        pre_step_fault_attempts=len(faults),integrations_after_fault=0,new_ctrl_after_fault=0,new_installs_after_fault=0,
        actual_runtime_SIGINT_handler='PINNED_NATIVE_SIGNAL_HANDLER_OBSERVED_AFTER_INITIALIZATION',
        original_inner_pre_and_post_step_tokens_match_all_actual_integrations=True,
        inner_trace_SHA256=sha(out/'init.trace'),controller_selected_reference_still_not_exported=True,
        signal_identity_SHA256=sha(out/'GQ_SIGNAL.private.tsv'),step_trace_SHA256=sha(out/'GQ_STEPS.private.bin'),
        broader_stale_reordered_whole_reference_expiry_not_physically_qualified=True)


def run_case(path,lock_fd):
    from scripts.pi0292.durable import write
    from scripts.wm02.mobile_boundary_runner_v1 import registered
    from go2arx5_vla.world_model.multitask_adapter_v6 import MultitaskAdapter
    spec=read(path);validate(spec);registered(spec,path)
    held=os.fstat(lock_fd);expected=os.stat(spec['mobile_world_lock'])
    assert(held.st_dev,held.st_ino)==(expected.st_dev,expected.st_ino)
    lease=read_pin(spec['gq_site_lease']);assert lease['owner_pid']==os.getppid()and lease['condition']==spec['gq_card_id']
    assert lease['uid']==os.getuid()and lease['lock']==spec['mobile_world_lock']
    assert(lease['lock_device'],lease['lock_inode'])==(held.st_dev,held.st_ino)
    assert time.time()<spec['deadline_epoch']<=lease['deadline_epoch']<=1796445712
    assert lease['deadline_epoch']-lease['acquired_epoch']<=1980.000001
    out=Path(spec['registered_root'])/'native-01';out.mkdir(mode=0o700)
    adapter=MultitaskAdapter(spec,out);failure=None;detail=None;started=time.monotonic()
    try:
        adapter.start();detail=execute_episode(adapter)
    except BaseException:failure=traceback.format_exc()
    finally:
        try:adapter.close()
        except BaseException:failure=(failure or'')+traceback.format_exc()
    result=None
    if failure is None:
        try:result=audit(spec,out)
        except BaseException:failure=traceback.format_exc()
    actual=None
    try:
        from gq_step_trace import pairs
        actual=max((a['actual_steps']for b,a in pairs(out/'GQ_STEPS.private.bin')),default=0)
    except BaseException:pass
    success=failure is None and result is not None
    value=dict(status='QUALIFIED_INVALID_PACKET_ONLY'if success else'NOT_QUALIFIED_NO_RETRY',
        source_sha=spec['source_sha'],card=spec['gq_card_id'],variant=spec['gq_variant'],scope=SCOPE,
        physical_requests=int(any(name=='sim'for name,p in adapter.processes)),actual_native_integrations=actual,
        unknown_tick_charge=6204 if actual is None else None,passed=success,failure=failure,detail=result,
        owned_process_exits=adapter.exit_records,wall_seconds=time.monotonic()-started,
        model_calls=0,optimizer_updates=0,Teacher_or_student_count=0,new_training_data=0,
        original_G40_and_F4_unchanged=True)
    write(Path(spec['registered_root'])/'RESULT.private.json',value)
    return 0 if success else 1


def run_parent(path):
    from scripts.pi0292.durable import OwnerLock,write
    from scripts.pi0294.e1.journal import Journal
    from go2arx5_vla.world_model.mfree_recovery_v2 import register
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    from scripts.wm02.mobile_boundary_runner_v1 import registered
    spec=read(path);registered(spec,path);root=Path(spec['registered_root'])
    authority=read_pin(spec['gq_actual_authority']);assert authority['actual_grant']
    journal=Journal(root/'control/journal',root.name);results=[]
    write(root/'SUPERVISOR.private.json',dict(pid=os.getpid(),source_sha=spec['source_sha']))
    for template_path in spec['gq_templates']:
        template=read(template_path);case_root=Path(template['registered_root'])
        with closing(OwnerLock(spec['mobile_world_lock']))as world:
            def launch():
                case=dict(template);now=time.time();inode=os.fstat(world.handle.fileno())
                lease_path=root/'control'/('world-'+case['gq_card_id']+'.json')
                write(lease_path,dict(owner_pid=os.getpid(),condition=case['gq_card_id'],uid=os.getuid(),
                    acquired_epoch=now,deadline_epoch=now+1980,lock=case['mobile_world_lock'],lock_inode=inode.st_ino,lock_device=inode.st_dev))
                case.update(gq_site_lease=pin(lease_path),deadline_epoch=now+1920,allocation_deadline_epoch=now+1980)
                dirs(case_root);register(spec,[(case_root,case)])
                with(case_root/'logs/child.log').open('xb')as log:
                    p=subprocess.Popen([case['python'],'-B',str(Path(case['source_root'])/'scripts/sla/gq_stop_native.py'),
                        '--case',str(case_root/'EXECUTION_SPEC.json'),'--world-lock-fd',str(world.handle.fileno())],
                        cwd=case['source_root'],env=dict(os.environ,**case['native_environment']),pass_fds=(world.handle.fileno(),),stdout=log,stderr=subprocess.STDOUT)
                    write(root/'CURRENT_CASE.json',dict(card=case['gq_card_id'],pid=p.pid));p.wait(timeout=1980)
                result=read(case_root/'RESULT.private.json')
                write(case_root/'control/LEASE.json',dict(status='CLOSED',owner=case['owner'],spec_sha256=sha(case_root/'EXECUTION_SPEC.json'),
                    actual_native_integrations=result['actual_native_integrations'],physical_requests=result['physical_requests']))
                return dict(result=pin(case_root/'RESULT.private.json'),exit=p.returncode)
            receipt=journal.once(template['gq_card_id'],dict(scope=SCOPE,template_SHA256=sha(template_path)),launch)
        result=read_pin(receipt['result']);results.append(result);write(root/'RECORDS.json',results)
        if not result['passed']:break
    write(root/'ACTUAL.json',dict(status='TWO_STOP_CARDS_CLOSED'if len(results)==2 and all(r['passed']for r in results)else'STOP_CARD_PANEL_CLOSED_INCOMPLETE_OR_NEGATIVE',
        records=results,actual_native_starts=sum(r['physical_requests']for r in results),
        actual_integrations=sum(r['actual_native_integrations']or 0 for r in results),
        unstarted_cards=[read(p)['gq_card_id']for p in spec['gq_templates'][len(results):]],
        model_calls=0,optimizer_updates=0,original24_capacity_panel_not_started=True))
    write(root/'control/LEASE.json',dict(status='CLOSED',owner=spec['owner'],spec_sha256=sha(path)))
    return 0 if len(results)==2 and all(r['passed']for r in results)else 1


def cpu_check(path):
    from scripts.pi0292.durable import write
    from scripts.pi0294.e1.journal import Journal
    from go2arx5_vla.world_model.mfree_recovery_v2 import register,launch_service
    from go2arx5_vla.world_model.multitask_adapter_v6 import MultitaskAdapter
    from go2arx5_vla.world_model.target_sequential import native_display_command
    import rclpy,ocs2_msgs.msg,nav_msgs.msg,sensor_msgs.msg,trajectory_msgs.msg
    spec=read(path);validate(spec)
    out=Path(path).parent/('CPU-'+spec['gq_variant']);out.mkdir(mode=0o700)
    adapter=MultitaskAdapter(spec,out)
    argv,env=native_display_command(spec,out,dict(spec['native_environment']))
    order=next(x.split('=',1)[1]for x in argv if x.startswith('LD_PRELOAD=')).split(':')
    assert order==[spec[n]for n in ('gq_step_observer','trace_library','mobile_safety_library','outer_library','observer_library')]
    assert allow_fault_boundary(adapter,6205)is False
    stub_calls=[];journal=Journal(out/'journal','GQ_STOP_CPU_NOT_NATIVE')
    body=dict(scope=SCOPE,CPU_fixture=True)
    first=journal.once('IMPORT_AND_ONCE_SEAM',body,lambda:stub_calls.append(1)or dict(CPU_only=True))
    again=journal.once('IMPORT_AND_ONCE_SEAM',body,lambda:stub_calls.append(2)or dict(CPU_only=True))
    assert first==again and stub_calls==[1]
    # No start(), ROS node or integration occurs. This dry run checks imports,
    # the exact native launch argv and the typed new-role binding only.
    write(out/'ACTUAL.json',dict(status='NEW_GQ_ROLE_NATIVE_ENTRY_IMPORT_AND_ARGV_CPU_PASS_NOT_NATIVE',
        source_sha=spec['source_sha'],variant=spec['gq_variant'],candidate_driver_SHA256=sha(spec['outer_library']),
        preload_order=order,actual_role=spec['scope'],original_WBC_SHA256=sha(spec['controller_binary']),
        parent_registry_launcher_Journal_imports_and_once_replay_CPU_checked=True,
        new_native_starts=0,new_integrations=0,new_model_calls=0,new_optimizer_updates=0))
    print(out/'ACTUAL.json',flush=True);return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--case',type=Path);g.add_argument('--parent',type=Path);g.add_argument('--cpu',type=Path);p.add_argument('--world-lock-fd',type=int)
    args=p.parse_args();raise SystemExit(cpu_check(args.cpu)if args.cpu else run_case(args.case,args.world_lock_fd)if args.case else run_parent(args.parent))
