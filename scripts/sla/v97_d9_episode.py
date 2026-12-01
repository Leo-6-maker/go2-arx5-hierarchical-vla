"""Approved D9 upper role selection; original install/consume/clock/guard unchanged."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,sha
from scripts.pi0292.durable import write
from v97_d9_boundary import ProposedD9,complete_boundary
from v97_d9_cpu import load_teacher


def bind_consumer(module):
    """Change only the receipt's neural-call counter, never its physical operations."""
    source=inspect.getsource(module.consume_prefix)
    old='actual_model_generations=1,'
    assert source.count(old)==1
    updated=source.replace(old,"actual_model_generations=adapter.v97_decision_model_calls,")
    namespace=dict(module.__dict__);exec(compile(updated,'<V97-original-consumer-receipt-counter-only>','exec'),namespace)
    return namespace['consume_prefix'],dict(original_SHA256=hashlib.sha256(source.encode()).hexdigest(),
        receipt_counter_only_SHA256=hashlib.sha256(updated.encode()).hexdigest())


def wrist_gap(model,data,sample,color):
    import mujoco
    wrist=[i for i in range(model.ngeom)if model.body(int(model.geom_bodyid[i])).name=='x5_link6']
    target_body='task_blue_cube'if color=='blue'else'task_cube'
    target=[i for i in range(model.ngeom)if model.body(int(model.geom_bodyid[i])).name==target_body]
    assert wrist and target
    data.qpos[:]=sample['qpos'];mujoco.mj_fwdPosition(model,data)
    return float(min(mujoco.mj_geomDistance(model,data,a,b,.25,None)for a in wrist for b in target))


def checked_live_sample(adapter,sample,result):
    adapter.guard()
    assert sample['native_step']==result['native_step']and abs(sample['time_s']-.002*sample['native_step'])<1e-8
    assert sample['safety_valid']and sample['gripper_state_valid']and not sample.get('native_abort')and not sample.get('illegal_contact')
    assert sample['native_grasp']==result['target_grasp']
    assert not any(result[k]for k in ['unsafe_states','missing_native_intervals','wrong_object_contact_ever','wrong_object_grasp_ever'])


def episode(original,adapter):
    import mujoco
    from scripts.sla.m38_native_link_v1 import compile_link
    spec=adapter.spec;allocation=read(Path(spec['v97_allocation']['path']))
    assert sha(Path(spec['v97_allocation']['path']))==spec['v97_allocation']['sha256']
    assert allocation['actual_grant']and (allocation.get('approved_plan_SHA')=='f4d3d07643cc294998020aa0e42701ccb366f671'
        or(allocation.get('V910_actual_task_grant')and allocation['approved_proposal_SHA']=='c74b489d9057ae519a71d0b4231a2fd3b0894cbc')
        or(allocation.get('V99_A2_actual_scientific_grant')and allocation['approved_proposal_SHA']=='b1705aa452662f331a28ccfd8487cca32cc77c3c')
        or(allocation.get('V99_actual_scientific_grant')and allocation['approved_proposal_SHA']=='0c9dcca668320a3dfdbc4655c1cbb61d5e934ca5'))
    assert spec['v97_role']=='D9_ASSISTED_NOT_NATURAL'and spec['max_ticks']==35703
    t1_sync=None
    if allocation.get('V99_actual_scientific_grant')or allocation.get('V99_A2_actual_scientific_grant')or allocation.get('V910_actual_task_grant'):
        import v99_handoff_estimator as estimator
        assert sha(Path(estimator.__file__))==allocation['estimator_SHA256']
        t1_sync=estimator.apply
    if allocation.get('V99_A2_actual_scientific_grant')or allocation.get('V910_actual_task_grant'):
        import v99_local_timing_candidate as timing
        assert sha(Path(timing.__file__))==allocation['A2_candidate_SHA256']
        compile_link=timing.compile_link_candidate
    collection=None
    if allocation.get('V910_actual_task_grant'):
        from v910_collection_terminal import CollectionTerminal,closing_preview
        from go2arx5_vla.world_model.native_collection_performance_v1 import PerformanceTrace
        collection=CollectionTerminal();adapter.performance=PerformanceTrace()
    from go2arx5_vla.world_model.native_collection_performance_v1 import measure
    def timed(label,function,*args,**kwargs):
        with measure(adapter,label):return function(*args,**kwargs)
    consume,consumer_binding=bind_consumer(original)
    teacher_module=load_teacher();state=ProposedD9();initial,mount,reference,_,frame=timed('v910.initialize',original.initialize,adapter)
    adapter.shift7_fixed_task_frame=frame.copy()
    score=original.Score(adapter.task.instruction,initial,spec['multitask_geometry'])
    reader=original.TwoObjectState(adapter.actual_state.model,adapter.task.color)
    risk_data=mujoco.MjData(adapter.actual_state.model)
    camera=original.TwoObjectCameraSession(spec['model_path'])
    teacher=None;previous_consumed=None;records=[];queries=atoms=teacher_queries=0;rejection=None
    if collection:write(adapter.output/'V97_ROLE_PROGRESS.private.json',records)
    write(adapter.output/'V97_UPPER_BINDING.private.json',dict(source=ref(Path(__file__)),consumer=consumer_binding,
        original_Teacher_source=ref(Path(teacher_module.__file__)),new_continuous_World=True,no_controller_restore=True,
        all_original_physical_functions_unchanged=True))
    try:
        with(adapter.output/'state.bin.journal').open('rb')as stream:
            result=original.score_through(stream,reader,score,initial['native_step'])
            for query in range(spec['policy_queries']):
                sample=adapter.measured_task_state();checked_live_sample(adapter,sample,result)
                if sample['native_step']+250>spec['max_ticks']and not collection:break
                prepared=timed('v910.capture',original.capture,adapter,sample,camera,frame,reference,query)
                meta=prepared['metadata'];folder=Path(meta['input']['path']).parent
                if previous_consumed is not None:complete_boundary(meta,previous_consumed)
                if collection and collection.pending:
                    terminal=collection.finish(meta,previous_consumed,state.last_consumer,guard_passed=True,
                        model_requests=queries,task_atoms=atoms,reason='FIRST_STICKY_TEACHER_POST_RGB')
                    write(adapter.output/'COLLECTION_TERMINAL_OBSERVATION.private.json',terminal);break
                if collection and sample['native_step']+250>spec['max_ticks']:break
                if teacher is None:
                    teacher=teacher_module.EarlyTeacher(initial,sample,spec['mobile_condition'],spec['multitask_geometry'],
                        spec['task_instruction_id'],prepared['previous_reference']['width_m'])
                if state.last_consumer=='STUDENT'and teacher.last_committed_step is not None:
                    # Cold successor candidate only; no write to the sealed runtime.
                    if t1_sync is not None:sync=t1_sync(teacher,meta,previous_consumed,'T1')
                    else:
                        from v97_teacher_external_prefix import synchronize
                        sync=synchronize(teacher,meta,previous_consumed)
                    write(folder/'V97_EXTERNAL_CONSUMPTION_SYNC.private.json',sync)
                gap=wrist_gap(adapter.actual_state.model,risk_data,sample,adapter.task.color)
                if collection:
                    closing=timed('v910.Teacher_phase_only',closing_preview,teacher,sample)
                else:
                    trial=copy.deepcopy(teacher)
                    trial,tprogram,tevidence,tmargin=teacher_module.checked_plan(trial,sample,reference,prepared['previous_reference'],adapter.base_pose_hold)
                    closing=trial.close_start is not None or trial.stage in ['CLOSE','LIFT','HOLD','CARRY','LOWER','OPEN','WITHDRAW']
                role=state.next_role(oracle_distance_m=gap,teacher_closing=closing,measured_grasp=sample['native_grasp'],
                    all_original_gates_pass=True,known_safe_boundary=True)
                if collection and state.sticky_teacher and state.last_consumer!='STUDENT':
                    terminal=collection.finish(meta,previous_consumed,state.last_consumer,guard_passed=True,
                        model_requests=queries,task_atoms=atoms,reason='FIRST_STICKY_AT_EXISTING_TEACHER_BOUNDARY')
                    write(adapter.output/'COLLECTION_TERMINAL_OBSERVATION.private.json',terminal);break
                requested=False;student_rejected=None
                if role=='STUDENT':
                    assert queries<40
                    response=timed('v910.Student_request',original.request_policy,adapter,prepared,query);queries+=1;requested=True
                    try:
                        program,evidence,speed=timed('v910.Student_compile',compile_link,adapter,prepared,sample,reference,response)
                        if speed['original_execution_speed_exceeded']and not evidence.get('link_retiming_qualified'):
                            raise original.StudentProposalRejected('G7_ACTUAL_PREVIOUS_COMMAND_SPEED_REJECTED')
                    except original.StudentProposalRejected as error:
                        student_rejected=dict(reason=str(error),query=query,action=response['action'],installed=False,
                            actual_model_generations=1,confirmed_atoms=0,native_step=sample['native_step'])
                        write(folder/'V97_REJECTED_STUDENT_CANDIDATE.private.json',student_rejected)
                        state.sticky_teacher=True;role='TEACHER'
                        if collection:
                            terminal=collection.finish(meta,previous_consumed,state.last_consumer,guard_passed=True,
                                model_requests=queries,task_atoms=atoms,reason='UNINSTALLED_STUDENT_REFUSAL_AT_COMPLETE_BOUNDARY')
                            write(adapter.output/'COLLECTION_TERMINAL_OBSERVATION.private.json',terminal);break
                    else:action=response['action']
                if role=='TEACHER':
                    if collection:
                        trial=copy.deepcopy(teacher)
                        trial,tprogram,tevidence,tmargin=timed('v910.Teacher_generate',teacher_module.checked_plan,
                            trial,sample,reference,prepared['previous_reference'],adapter.base_pose_hold)
                        assert closing==(trial.close_start is not None or trial.stage in ['CLOSE','LIFT','HOLD','CARRY','LOWER','OPEN','WITHDRAW'])
                    teacher=trial;program,evidence,speed=tprogram,tevidence,tmargin
                    teacher_queries+=1
                    path=folder/'V97_TEACHER_CANDIDATE.npz'
                    with path.open('xb')as f:np.savez(f,world_reference_H40=program.decoded_H40)
                    action=dict(**ref(path),kind='V97_ALGORITHMIC_TEACHER_NOT_NETWORK',v97_role='TEACHER')
                    adapter.mobile_contact_stage='approach'if teacher.stage in ['PREGRASP','DESCEND']else teacher.stage.lower()
                original.verify_query_return(adapter,prepared)
                adapter.v97_decision_model_calls=int(requested)
                origin=state.last_consumer
                decision=dict(query=query,native_step=sample['native_step'],role=role,prestate_origin=origin,
                    genuine_student_prestate_candidate=role=='TEACHER'and origin=='STUDENT',
                    wrist_Oracle_gap_m=gap,Oracle_role_selection_not_Actor_input=True,
                    actual_neural_requests=int(requested),student_rejected=student_rejected,
                    input=meta['input'],state_packet_SHA256=meta['native_state_sha256'],
                    actual_previous_reference=prepared['previous_reference'],Teacher_stage=teacher.stage,
                    original_full_H40_margin=speed,candidate_consumed=False,not_autonomous_episode=True)
                write(folder/'V97_DECISION.private.json',decision)
                adapter.command_event(dict(phase='V97_APPROVED_UPPER_SOURCE',query=query,role=role,
                    original_gripper_speed=speed,**evidence))
                reference,consumed=timed('v910.consume_P10',consume,adapter,prepared,program,query,action,speed);atoms+=consumed
                actual=read(folder/'QUERY_ACTUAL.private.json')
                assert consumed==10 and actual['full_P10']and actual['unconfirmed_native_ticks']==0
                joined=state.record(role,native_step=sample['native_step'],confirmed_atoms=consumed)
                if role=='TEACHER':teacher.commit(program,adapter.observe()['step'])
                if collection and role=='TEACHER':collection.after_teacher(state.sticky_teacher)
                row=dict(decision,**joined,candidate_consumed=True,actual=ref(folder/'QUERY_ACTUAL.private.json'))
                records.append(row);write(folder/'V97_CONSUMED_ORIGIN.private.json',row)
                write(adapter.output/'V97_ROLE_PROGRESS.private.json',records)
                previous_consumed=actual
                result=original.score_through(stream,reader,score,adapter.observe()['step'])
                write(adapter.output/'MULTITASK_SCORE_PROGRESS.private.json',result)
                if result['task_success']and not collection:break
    finally:
        camera.close()
        if collection:write(adapter.output/'V910_TIMING.private.json',adapter.performance.report())
    roles=[r['role']for r in records]
    genuine=[r for r in records if r['genuine_student_visited_correction']]
    continuation=[r for r in records if r['teacher_continuation']]
    selected=genuine[:24]
    selected+=continuation[:max(0,10-len(selected))]
    if allocation.get('V99_A2_actual_scientific_grant')or allocation.get('V910_actual_task_grant'):
        from v99_genuine_only_selection import select
        selection=timed('v910.genuine_index',select,adapter.output.parent)
        selected=selection['selected']
        write(adapter.output/'GENUINE_ONLY_SELECTION.private.json',selection)
    assert len(selected)<=24
    qualification=any(roles[i:i+4]==['STUDENT','TEACHER','STUDENT','TEACHER']for i in range(max(0,len(roles)-3)))
    write(adapter.output/'V97_D9_DATA_ACTUAL.private.json',dict(roles=roles,selected=selected,
        selected_genuine=sum(x['genuine_student_visited_correction']for x in selected),
        selected_continuation=sum(x['teacher_continuation']for x in selected),
        all_genuine=len(genuine),all_continuation=len(continuation),
        genuine_min8_and_selected_min10_pass=len(genuine)>=8 and len(selected)>=10 and (collection is None or collection.done and collection.record['collection_completed']),
        collection_completed=None if collection is None else collection.done and collection.record['collection_completed'],
        data_admission_pass=None,original_native_and_array_audit_still_required=True,
        actual_bidirectional_S_T_S_T=qualification,new_continuous_World=True,no_teleport_or_controller_reset=True,
        auxiliary_not_autonomous=True,teacher_continuation_not_sampled_in_first_F9_pair=True))
    cancel=timed('v910.cancel_reference',adapter.cancel_reference)
    if collection:write(adapter.output/'V910_TIMING.private.json',adapter.performance.report())
    return dict(schema='SLA_V97_D9_ASSISTED_ACTUAL',arm=spec['arm'],task_instruction=adapter.task.instruction,
        task_success=result['task_success'],score=result,actual_SLA_queries=queries,expert_queries=teacher_queries,
        consumed_task_atoms=atoms,ever_grasp=result['ever_target_grasp'],maximum_lift_m=result['maximum_lift_m'],
        longest_grasp_lift_hold_s=result['longest_grasp_lift_hold_s'],valid_policy_rejection=rejection,
        collection_completed=None if collection is None else collection.done and collection.record['collection_completed'],
        data_admission_pass=None,
        terminal_native_step=adapter.observe()['step'],terminal_reason=(collection.record['reason']if collection and collection.done else'TASK_SUCCESS'if result['task_success']else'FIXED_TASK_BUDGET_EXHAUSTED'),
        initial_mount=mount.tolist(),initial_TCP=initial['tcp'].tolist(),fixed_frame=frame.tolist(),cancel=cancel,
        teacher_phase_input=False,teacher_takeover=True,BASE_reference_present=False,
        strict_wall_realtime_qualified=False,controller_selected_reference='UNKNOWN',not_autonomous_success=True,
        actual_bidirectional_handoff=qualification,genuine_correction_windows=len(genuine))
