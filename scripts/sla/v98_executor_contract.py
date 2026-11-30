"""Read-only actual executor identity/launch/driver contract, using closed native evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import numpy as np


def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reference(p):return dict(name=Path(p).name,sha256=sha(p))


def parameters(argv):
    return dict(a.split(':=',1)for a in argv if ':='in a)


def run(root):
    out=root/'V98/EXECUTOR_AUDIT_01';assert not out.exists()
    inp=root/'V98/INPUT/SOURCE_SNAPSHOT_ACTUAL.json';snapshot=read(inp)
    case=root/'V97/D9_ENTRY_02/V97_D9_F1_FIT_01';spec=read(case/'EXECUTION_SPEC.json');native=case/'native-01'
    result=read(case/'RESULT.private.json');assert result['shutdown_clean']and result['actual_native_integrations']==6453
    assert read(case/'control/LEASE.json')['status']=='CLOSED'
    native_root=Path(spec['native_root']);compared=[]
    for row in snapshot['core_files']+snapshot['excluded_weight_identities']:
        p=native_root/row['path'];digest=sha(p)if p.is_file()else None
        compared.append(dict(path=row['path'],expected_SHA256=row.get('sha256'),actual_SHA256=digest,
            exists=p.is_file(),same=digest==row.get('sha256')))
    bypath={r['path']:r for r in compared}
    required=['src/ctrl/go2_x5_ocs2/src/WbcBridgeCore.cpp','src/ctrl/ocs2_ros2/mpc/ocs2_mpc/src/MRT_BASE.cpp',
        'src/ctrl/go2_x5_ocs2/config/task_floating.info','src/ctrl/go2_x5_description/urdf/arx5_ac1_floating.urdf',
        'src/ctrl/rl_sar/src/rl_sar_zoo/go2_x5_description/mjcf/go2_x5.xml',
        'src/ctrl/rl_sar/policy/go2_x5/base.yaml','src/ctrl/rl_sar/policy/go2_x5/N1_s29_175632/config.yaml',
        'src/ctrl/rl_sar/policy/go2_x5/N1_s29_175632/policy.pt']
    assert all(bypath[n]['same']for n in required)
    commands=read(native/'PROCESS_COMMANDS.private.json');launch={x['name']:x for x in commands}
    assert set(launch)=={'sim','solver','controller','planner'}
    pars={name:parameters(d['argv'])for name,d in launch.items()}
    for name in ['solver','controller']:
        assert pars[name]['taskFile']==str(native_root/required[2])and pars[name]['urdfFile']==str(native_root/required[3])
        assert pars[name]['use_sim_time']=='true'
    assert pars['planner']['use_sim_time']=='true'and pars['planner']['mode']=='trajectory'
    assert Path(launch['controller']['argv'][0])==Path(spec['controller_binary'])
    assert Path(launch['solver']['argv'][0]).name=='mobile_manipulator_mpc_node'
    identities=[]
    maps=[read(native/f'LOADED_EXECUTOR_{i:02d}.private.json')for i in [0,1]]
    for key in ['native_binary','controller_binary','solver_binary','outer_library','observer_library','mobile_safety_library','trace_library','terminal_step_library']:
        p=Path(spec[key]);digest=sha(p)
        expected=spec['frozen_files'].get(str(p),spec.get('terminal_step_sha256')if key=='terminal_step_library'else None)
        assert expected==digest,(key,expected,digest)
        witnesses=[dict(capture=i,process=role)for i,m in enumerate(maps)for role,v in m.items()
            if v.get('executable_sha256')==digest or v.get('loaded_files_sha256',{}).get(str(p))==digest]
        identities.append(dict(role=key,name=p.name,SHA256=digest,current_matches_frozen=True,
            archived_loaded_identity_witnesses=witnesses,
            archive_maps_scope_limited_not_absence_of_load_when_missing=not bool(witnesses)))
    preload=next(x for x in launch['sim']['argv']if x.startswith('LD_PRELOAD=')).split('=',1)[1].split(':')
    expected_order=[spec[k]for k in ['terminal_step_library','trace_library','mobile_safety_library','outer_library','observer_library']]
    assert preload==expected_order
    assert 'manipulatorModelType: 3'in(native/'controller.log').read_text()
    source=Path(spec['source_root']);receiver=source/'scripts/pi0294/native_receiver.py'
    recv=receiver.read_text();assert 'bound.ee.start_pose=None'in recv and 'self.publish_trajectory()'in recv
    assert "ttl!=.4"in recv and "p['frame']!='world'"in recv
    outer=Path(spec['outer_library']).parent/'task_actuation.cpp';outer_text=outer.read_text()
    assert 'value<.002/.044 || value>.042/.044'in outer_text
    assert '-.04*m->opt.timestep,.04*m->opt.timestep'in outer_text and 'std::abs(dq)>.25'in outer_text
    assert '400*(target[i]-q)-3*dq,-8.,8.'in outer_text
    builds={}
    for name in ['outer','observer']:
        ref=spec['compiled_'+name+'_result'];p=Path(ref['path']);assert sha(p)==ref['sha256']
        j=read(p);candidate=j[name+'_candidate'];lib=Path(spec['outer_library'if name=='outer'else'observer_library'])
        sourcefile=lib.parent/('task_actuation.cpp'if name=='outer'else'observer.cpp')
        assert sha(sourcefile)==candidate['source_sha256']and sha(lib)==candidate['library_sha256']
        builds[name]=dict(result_SHA256=sha(p),source_SHA256=sha(sourcefile),library_SHA256=sha(lib))
    model_path=Path(spec['model_path']);assert sha(model_path)==spec['frozen_files'][str(model_path)]
    import mujoco
    model=mujoco.MjModel.from_binary_path(str(model_path));assert (model.nq,model.nv,model.nu)==(41,38,20)
    assert model.opt.timestep==.002
    assert model.body(int(model.geom_bodyid[73])).name=='x5_link6'
    # Structural model metadata only; no MjData/FK/step/render calls.
    model_metadata=dict(SHA256=sha(model_path),nq=model.nq,nv=model.nv,nu=model.nu,dt=model.opt.timestep,
        wrist_geom_id=73,wrist_geom_type=int(model.geom_type[73]),wrist_geom_size=model.geom_size[73].tolist(),
        two_gripper_joint_names=[model.joint('task_left_slide').name,model.joint('task_right_slide').name],
        two_gripper_actuator_indices=[model.actuator('task_left_motor').id,model.actuator('task_right_motor').id],
        frozen_scene_includes_task_geometry_not_stock_scene=True)
    boundaries=[json.loads(x)for x in(native/'COMMANDS.private.jsonl').read_text().splitlines()
        if json.loads(x).get('phase')=='mobile-accepted-boundary-050']
    times=[abs(x['native_time_s']-x['receiver_knot_time_s'])for x in boundaries]
    queries=[read(p)for p in sorted((native/'g7-queries').glob('*/INPUT_META.private.json'))]
    assert len(queries)==4 and all(x['pause_before']['clock_paused']and x['pause_after']['clock_paused']
        and x['pause_before']['step']==x['pause_after']['step']==x['native_step']for x in queries)
    result_source=Path(spec['controller_binary']).parent/'MANIFEST.private.json';cust=read(result_source)
    assert cust['byte_identical']and cust['binary']['sha256']==sha(Path(spec['controller_binary']))
    units={}
    for unit in ['wm02-V96-F7B-DATA16-02.service','wm02-V97-D9-02.service']:
        p=subprocess.run(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],capture_output=True,text=True,check=True)
        d=dict(x.split('=',1)for x in p.stdout.splitlines()if '='in x);assert d['MainPID']=='0';units[unit]=d
    corrections=dict(height_42_32mm='REFERENCE_SEMANTICS_TO_AUDIT_NOT_PROVEN_FK_ERROR',
        height_gain0='HISTORICAL_SYSID_DOMAIN_ONLY_NOT_ALL_STATE_ZERO_RESPONSE',
        capsule120mm='FARTHEST_AXIAL_LOCATION_INCLUDING_RADIUS_END_CAP_NOT_CENTERLINE_LENGTH',
        descent_percent='NO_CAUSAL_RATIO_FROM_DIFFERENT_TIME_WINDOWS_OR_STATIC_FK',
        MrtObserver='NO_CONTROL_LAW_EDIT_STILL_NEEDS_TIMING_AND_OUTPUT_EQUIVALENCE_NATIVE_QUALIFICATION',
        repeated_updatePolicy='SECOND_CALL_MAY_SWITCH_IF_BUFFER_CHANGED_CONCURRENTLY_NOT_ALWAYS_FALSE',
        prefix_jaw='SUFFIX_CLOSURE_MAY_REMAIN_UNCONSUMED_IF_REPLANNED_NOT_LOGICALLY_ALWAYS_FOR_ALL_OUTPUTS')
    value=dict(schema='SLA_V98_EXECUTOR_CONTRACT_ACTUAL_V1',client_date_sgt='2026-12-01',epoch=time.time(),
        evidence_scope='CLOSED_LATEST_NATIVE_EPISODE_PLUS_CURRENT_FROZEN_FILE_HASHES_NOT_NEW_LIVE_RUN',
        historical_case=dict(id=case.name,spec_SHA256=sha(case/'EXECUTION_SPEC.json'),result_SHA256=sha(case/'RESULT.private.json'),
            process_commands_SHA256=sha(native/'PROCESS_COMMANDS.private.json')),
        supplied_source_snapshot=reference(inp),source_comparison=dict(total=len(compared),same=sum(x['same']for x in compared),
            missing=sum(not x['exists']for x in compared),different=sum(x['exists']and not x['same']for x in compared),
            required_core_matches=[bypath[n]for n in required],
            differences=[x for x in compared if not x['same']]),
        frozen_executables_and_libraries=identities,source_to_binary_build_equivalence='CORE_SOURCE_MATCHES_CUSTODY_BINARY_NOT_REBUILT_REPRODUCIBILITY_PROOF',
        frozen_controller_custody=dict(SHA256=sha(result_source),byte_identity=True,original_source_commit=cust['original_qualified_controller_source_sha']),
        actual_launch=dict(controllerProfile_inferred_from_taskFile='native',taskFile_SHA256=sha(Path(pars['controller']['taskFile'])),
            URDF_SHA256=sha(Path(pars['controller']['urdfFile'])),mpc_solver='DDP_SLQ_BINARY',manipulatorModelType=3,
            use_sim_time_solver_controller_planner=True,controller_node_source_not_same_as_default_binary=True,
            planner='PINNED_NATIVE_RECEIVER_PLUS_SERIALIZED_TERMINAL_LIFECYCLE',planner_source_SHA256=sha(Path(spec['terminal_planner_path'])),
            native_receiver_source_SHA256=sha(receiver),source_frame='EXPLICIT_WORLD',wire_points=41,wire_dt_s=.05,
            automatic_bind_to_current_measured_start_disabled=True,immediate_publish_on_accept=True,
            full_H40_semantics='MODEL_H40_NOT_RAW_WBC_INPUT; ORIGINAL_L1_TRANSPORT_AND_41POINT_RECEIVER_WIRE',
            new_model_forward_sim_clock_pauses=True,all_steady_clock_watchdogs_freeze='NOT_PROVEN_DO_NOT_INFER_FROM_ROS_SIM_CLOCK'),
        native_layers=dict(preload_order=[Path(x).name for x in preload],build_source_identity=builds,
            gripper=dict(independent_of_WBC_18axes=True,actuator_indices=[18,19],reference_working_width_m=[.002,.042],
                mechanical_coordinate_range_m=[0,.044],G40_reference_and_internal_slew_m_s=.040,
                measured_joint_speed_STOP_m_s=.250,PD_kp=400,PD_kd=3,torque_limit_N=8,
                packet_max_age_s=.025,packet_TTL_s=.4,sequence_required=True,
                same_sequence_expiry='INTERNAL_TARGET_HOLD_NOT_PHYSICAL_INTEGRATION_STOP',
                driver_command_coordinate='PER_SLIDE_REFERENCE_NOT_AUTOMATIC_TOTAL_FINGER_GAP')),
        actual_scene=model_metadata,clock_and_boundaries=dict(execution_profile=spec['execution_clock_profile'],
            captured_real_pause_queries=len(queries),accepted_boundaries=len(boundaries),
            max_abs_receiver_knot_vs_native_s=max(times),actual_2ms_integrations=6453,
            original_trace_ACK_checks_pass=result['trace_audit']['status']=='RECORDED_TRACE_CHECKS_PASS'),
        evidence_not_conflated=dict(raw_model='RECORDED_RAW_AND_NORMALIZED',accepted_reference='RECEIVER_KNOT_AND_SOLVER_TARGET_WITNESS',
            controller_selected_policy_ID='NOT_EXPORTED',driver_arm_PD='ACTUAL_CONTROL_LOG_AND_PHYSICS',actual_TCP='ARCHIVED_PHYSICAL_OBSERVATION',
            selected_ref_not_relabelled_from_solver=True),
        corrections=corrections,observer_candidate_deployed=False,MrtObserver_native_output_and_timing_equivalence=False,
        currently_closed_units=units,no_new_native_or_control_build=True,new_model_calls=0,physics_ticks=0,optimizer_updates=0,
        source_SHA256=sha(Path(__file__)))
    out.mkdir(mode=0o700)
    (out/'SOURCE_COMPARISON.private.json').write_text(json.dumps(compared,indent=2)+'\n')
    (out/'EXECUTOR_CONTRACT_ACTUAL.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(source_compare=value['source_comparison']|dict(required_core_matches='8_MATCHED',differences='SEE_RECEIPT'),
        contract='ACTUAL_CLOSED_ENTRY_PINNED',selected_policy_ID=False,physics=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
