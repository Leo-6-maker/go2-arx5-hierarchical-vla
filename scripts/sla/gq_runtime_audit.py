"""GQ0 archived/runtime identity and static-model audit, zero integration."""
import argparse,json,os
from pathlib import Path
from v91_runtime_audit import sha,write


def run(root):
    import mujoco
    gq=root/'GQ';output=gq/'GQ_RUNTIME_BINDING_ACTUAL.json';assert not output.exists()
    prep=root/'F3_NATIVE_PREPARATION.json';data=json.loads(prep.read_bytes())
    current=[]
    for row in data['current_frozen_files']:
        path=Path(row['path']);actual=sha(path)
        assert actual==row['current_sha256']
        current.append(dict(role=row['role'],SHA256=actual,path=str(path),provenance='CURRENT_ON_DISK_HASH_NOT_LIVE_MAP'))
    proof=json.loads((gq/'G40_BUILD_BINDING_01/ACTUAL.json').read_bytes());assert proof['whole_ELF_exact']
    baseline='/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases'
    cases=[];scenes=[]
    for case in sorted(Path(baseline).iterdir()):
        if not case.is_dir():continue
        spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes())
        result=json.loads((case/'RESULT.private.json').read_bytes())
        loaded=json.loads((case/'native-01/LOADED_EXECUTOR_01.private.json').read_bytes())
        commands=json.loads((case/'native-01/PROCESS_COMMANDS.private.json').read_bytes())
        sim=next(x for x in commands if x['name']=='sim')
        preload=next(x.split('=',1)[1]for x in sim['argv']if x.startswith('LD_PRELOAD='))
        paths=preload.split(':');observed=loaded['sim']['loaded_files_sha256']
        assert spec['outer_library']in paths and sha(Path(spec['outer_library']))==proof['actual_original_library_SHA256']
        assert loaded['controller']['executable_sha256']=='9e8ce46837d09bc39ae04d4b49f1ce4dd8c8c2d31bea39eac56c5806d108c1f3'
        cases.append(dict(case=case.name,task_success=result['detail']['task_success'],
            controller_loaded_SHA256=loaded['controller']['executable_sha256'],
            configured_preload=[dict(file=Path(p).name,SHA256=sha(Path(p)),included_in_archived_loaded_map=p in observed)for p in paths],
            archived_loaded_map_SHA256=sha(case/'native-01/LOADED_EXECUTOR_01.private.json'),
            command_launch_SHA256=sha(case/'native-01/PROCESS_COMMANDS.private.json'),
            actual_integrations=result['actual_native_integrations'],original_result_SHA256=sha(case/'RESULT.private.json')))
        scene=Path(spec['model_path']);model=mujoco.MjModel.from_binary_path(str(scene))
        fingers=[]
        for side in('left','right'):
            joint=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'task_'+side+'_slide')
            motor=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,'task_'+side+'_motor')
            pad=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'task_'+side+'_pad')
            assert joint>=0 and motor in(18,19)
            fingers.append(dict(side=side,joint_id=joint,qpos_address=int(model.jnt_qposadr[joint]),
                qvel_address=int(model.jnt_dofadr[joint]),actuator=motor,gear=model.actuator_gear[motor].tolist(),
                joint_range_m=model.jnt_range[joint].tolist(),joint_limited=bool(model.jnt_limited[joint]),
                joint_damping=float(model.dof_damping[model.jnt_dofadr[joint]]),
                ctrl_limited=bool(model.actuator_ctrllimited[motor]),ctrl_range=model.actuator_ctrlrange[motor].tolist(),
                pad_geom_id=pad,pad_size=model.geom_size[pad].tolist(),pad_friction=model.geom_friction[pad].tolist()))
        scenes.append(dict(case=case.name,scene_SHA256=sha(scene),nq=model.nq,nv=model.nv,nu=model.nu,
            physics_dt_s=model.opt.timestep,fingers=fingers))
    assert len(cases)==6 and all(x['task_success']for x in cases)
    sample=next(Path(baseline).iterdir());s=json.loads((sample/'EXECUTION_SPEC.json').read_bytes())
    source=Path(s['source_root'])
    receiver=source/'scripts/pi0294/native_receiver.py'
    protection=dict(driver_source_SHA256=proof['source_SHA256'],driver_source_whole_ELF_bound=True,
        gripper_reference_slew_m_s=.04,physical_speed_pre_step_STOP_m_s=.25,
        motor_input_cap_N=8,PD_kp=400,PD_kd=3,packet_future_and_stale_s=.025,packet_expiry_max_s=.400000001,
        packet_working_range_m=[.002,.042],range_margin_speed_independent_candidate=True,
        WBC_axes=18,independent_finger_actuators=[18,19],
        observer_source=sha(root.parent/'sla-v6-multitask-binding-audit-20261118-01/observer.cpp'),
        observer_library=sha(Path(s['observer_library'])),
        joint_guard_source_values=dict(slide_warning_m=1e-6,slide_immediate_STOP_excess_m=1e-4,
            persistent_warning_duration_s=.020,hinge_warning_rad=1e-4,hinge_immediate_STOP_excess_rad=1e-3),
        allowed_task_contact_penetration_source_m=.004,
        motor_input_cap_not_contact_force_cap=True,actual_contact_force_guard_limit_N=None,
        actual_slew_internal_target_not_in_old_state_journal=True,
        configured_preview_full_H40=True,direct_controller_selected_preview_still_not_observed=True,
        original_gripper_contract_source=sha(source/'scripts/pi0294/task_gripper_contract.py'),
        original_state_reader_source=sha(source/'scripts/pi0294/task_state.py'),
        receiver_source=sha(receiver))
    write(output,dict(status='GQ_CURRENT_FILES_AND_WHOLE_ELF_DRIVER_BINDING_WITH_SIX_ARCHIVED_CONTROL_MAPS',
        current_files=current,driver_rebuild=proof,archived_native_cases=cases,static_scenes=scenes,
        protection=protection,live_native_process_or_fresh_map_checked=False,
        missing=['ACTUAL_GRIPPER_AND_GUARD_MAPS_NOT_INCLUDED_IN_CLOSED_EXECUTOR_MAP_WHITELIST',
            'INTERNAL_SLEW_TARGET_FIELD_ABSENT_IN_ORIGINAL_STATE_JOURNAL',
            'WHOLE_CHAIN_STOP_FAULT_QUALIFICATION_FOR_G60_NOT_RUN',
            'PHYSICAL_CONTACT_FORCE_AND_IMPULSE_NUMERIC_QUALIFICATION_LIMITS_NOT_PREREGISTERED'],
        G60_native_admitted=False,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='GQ_RUNTIME_CPU_AUDIT_COMPLETE_WITH_EXPLICIT_GAPS',cases=len(cases),scene_count=len(scenes),physical_ticks=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
