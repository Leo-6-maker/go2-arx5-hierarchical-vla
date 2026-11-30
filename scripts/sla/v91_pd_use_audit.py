"""Audit recorded real PD writes with actual sensor/actuator axis identities.

No model inference, physics, controller launch, or original archive mutation.
OBS is the actually consumed float32 sensor vector; raw qpos is separately
reported and never silently substituted for it. Truncated PD ctrl stays missing.
"""
import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from v91_runtime_audit import sha,write,WORK

CASES=[('V7-D1-EARLY-NATIVE-01','V7_D1_EARLY_TRAIN_15'),
       ('V7-D1-EARLY-NATIVE-02','V7_D1_EARLY_TRAIN_17'),
       ('V7-D1-EARLY-NATIVE-03','V7_D1_EARLY_TRAIN_19')]

def mapping_in(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key=='joint_mapping':yield item
            yield from mapping_in(item)
    elif isinstance(value,list):
        for item in value:yield from mapping_in(item)

def analyze(case,out):
    import mujoco
    from go2arx5_vla.world_model import init_trace_reader as tr
    from go2arx5_vla.world_model.multitask_state_v6 import packets
    lease=json.loads((case/'control/LEASE.json').read_bytes());assert lease['status']=='CLOSED'
    assert sha(case/'EXECUTION_SPEC.json')==lease['spec_sha256']
    spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());result=json.loads((case/'RESULT.private.json').read_bytes())
    model_path=Path(spec['model_path']);assert sha(model_path)==spec['frozen_files'][str(model_path)]
    model=mujoco.MjModel.from_binary_path(str(model_path));assert(model.nq,model.nv,model.nu)==(41,38,20)
    configs=[];maps=[]
    for name,expected in spec['frozen_files'].items():
        if name.endswith(('.yaml','.yml')):
            p=Path(name);assert sha(p)==expected
            found=list(mapping_in(yaml.safe_load(p.read_bytes())))
            if found:maps.extend(found);configs.append(dict(path=str(p),sha256=expected))
    assert maps and all(m==maps[0]for m in maps)
    mapping=np.asarray(maps[0],np.int64);assert mapping.shape==(18,)and sorted(mapping.tolist())==list(range(18))
    axes=[]
    for i,aid in enumerate(mapping):
        joint=int(model.actuator_trnid[aid,0]);qsensor=int(aid);vsensor=qsensor+18
        assert int(model.sensor_type[qsensor])==int(mujoco.mjtSensor.mjSENS_JOINTPOS)
        assert int(model.sensor_type[vsensor])==int(mujoco.mjtSensor.mjSENS_JOINTVEL)
        assert int(model.sensor_objid[qsensor])==int(model.sensor_objid[vsensor])==joint
        axes.append(dict(SDK_PD_index=i,actuator_id=int(aid),actuator_name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,int(aid)),
            joint_name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,joint),qpos_address=int(model.jnt_qposadr[joint]),
            qvel_address=int(model.jnt_dofadr[joint]),joint_position_sensor_id=qsensor,joint_velocity_sensor_id=vsensor,
            callback_ctrl_retained=int(aid)<17))
    raw=case/'native-01';trace=raw/'init.trace';rows=tr.read_trace(trace)
    summary=json.loads((raw/'init.trace.summary').read_bytes())
    assert summary['dropped']==0 and summary['written']==summary['events']==len(rows)
    originals={k:sha(raw/k)for k in('init.trace','init.trace.summary','state.bin.journal')}
    # Full physical packets prove a full20-vector was retained elsewhere. They
    # are NOT blindly attached to a preceding PD callback's truncated vector.
    physical={p['step']:p for p in packets(raw/'state.bin.journal')}
    assert len(physical)==result['actual_native_integrations']
    measured=None;target=None;errors=[];bounds=[];wrong=[];raw_state_errors=[];omitted=Counter();clock_joins=0;callback=0
    examples=[];applied_ctrl_deltas=[];applied_full_errors=[];applied_full_bounds=[];max_sensor_position_delta=np.zeros(18)
    before=None;pending=None;last_physics_tick=0
    counts=Counter()
    for row in rows:
        kind=row['kind'];counts[tr.KINDS[kind]]+=1
        if kind==1:measured=row
        elif kind==9:target=row
        elif kind==10:
            callback+=1
            if measured is None or target is None:omitted['MISSING_PRECEDING_OBS_OR_TARGET']+=1;continue
            if not(measured['ticket']<target['ticket']<row['ticket']):omitted['ORDER_NOT_PROVEN']+=1;continue
            if not(measured['sim_time_s']==target['sim_time_s']==row['sim_time_s']):omitted['SIM_CLOCK_MISMATCH']+=1;continue
            if not(measured['observation_version']==target['observation_version']==row['observation_version']):omitted['SENSOR_VERSION_MISMATCH']+=1;continue
            assert measured['n']==36 and target['n']==90 and row['n']==96
            sensor=np.asarray(measured['values'],np.float64).reshape(2,18)
            cmd=np.asarray(target['values'],np.float64).reshape(5,18);q,dq,kp,kd,tau=cmd
            expected=tau+kp*(q-sensor[0])+kd*(dq-sensor[1])
            # Sensor trace is float32 promoted to double; the actual PD uses
            # the original f64 sensor. Bound that recording quantization using
            # one full neighboring float32 ULP, derived before task outcomes.
            ulp=np.abs(np.spacing(sensor.astype(np.float32)).astype(np.float64))
            bound=np.abs(kp)*ulp[0]+np.abs(kd)*ulp[1]+1e-10
            values=np.asarray(row['values']);actual_ctrl=values[79:96]
            keep=mapping<17;actual=actual_ctrl[mapping[keep]]
            error=np.abs(expected[keep]-actual);errors.append(error);bounds.append(bound[keep])
            # Explicit negative control: treating actuator slots as SDK order.
            wrong.append(np.abs(expected[:17]-actual_ctrl))
            qpos=values[:41];qvel=values[41:79]
            rawq=np.asarray([qpos[a['qpos_address']]for a in axes]);rawv=np.asarray([qvel[a['qvel_address']]for a in axes])
            raw_expected=tau+kp*(q-rawq)+kd*(dq-rawv)
            raw_state_errors.append(np.abs(raw_expected[keep]-actual))
            max_sensor_position_delta=np.maximum(max_sensor_position_delta,np.abs(rawq-sensor[0]))
            if len(examples)<4:examples.append(dict(PD_ticket=row['ticket'],OBS_ticket=measured['ticket'],target_ticket=target['ticket'],
                sim_time_s=row['sim_time_s'],observation_version=row['observation_version'],max_error_Nm=float(error.max()),max_recording_bound_Nm=float(bound[keep].max())))
            pending=row;pending_expected=expected;pending_bound=bound
        elif kind==11:before=row
        elif kind==12:
            assert before is not None and before['token']==row['token']
            tick=row['token'];packet=physical[tick];assert abs(packet['time_s']-row['sim_time_s'])<1e-8
            # Direct actual step token, not an approximate reference timestamp.
            assert np.array_equal(np.asarray(packet['ctrl'][:17]),np.asarray(row['values'][79:96]))
            clock_joins+=1;last_physics_tick=tick
            if pending is not None and pending['ticket']<before['ticket'] and pending['sim_time_s']==before['sim_time_s']:
                applied_ctrl_deltas.append(float(np.max(np.abs(np.asarray(packet['ctrl'][:17])-np.asarray(pending['values'][79:96])))))
                # A separate actual physics-use output, NOT filling the three
                # missing callback cells. Join by native step token, exact
                # before-time, write-before-step order and first17 ctrl bytes.
                assert applied_ctrl_deltas[-1]==0.
                applied_full_errors.append(np.abs(np.asarray(packet['ctrl'])[mapping]-pending_expected))
                applied_full_bounds.append(pending_bound)
    assert clock_joins==len(physical)
    e=np.stack(errors);b=np.stack(bounds);bad=e>b
    output=dict(schema='V91_ACTUAL_PD_USE_AUDIT',episode=case.name,case=str(case),
        original_RESULT_sha256=sha(case/'RESULT.private.json'),original_spec_sha256=sha(case/'EXECUTION_SPEC.json'),
        model_sha256=sha(model_path),MuJoCo_version=mujoco.__version__,configs=configs,axes=axes,
        trace_reader_sha256=sha(Path(tr.__file__)),input_files=originals,trace_records=len(rows),trace_counts=dict(counts),
        PD_callbacks=callback,exact_same_OBS_version_clock_pairs=len(e),omitted=dict(omitted),
        PD_callback_actual_ctrl_channels_retained=17,total_main_PD_channels=18,
        missing_callback_actuators=['x5_joint6','task_left_motor','task_right_motor'],
        missing_callback_values_not_filled_from_nearby_packets=True,
        recording_quantization_bound='abs(kp)*float32_ULP(q_sensor)+abs(kd)*float32_ULP(dq_sensor)+1e-10 Nm',
        actual_PD_math_exceeds_bound=int(bad.sum()),max_excess_Nm=float(np.maximum(e-b,0).max()),
        per_axis_max_abs_error_Nm=e.max(0).tolist(),per_axis_max_bound_Nm=b.max(0).tolist(),
        wrong_identity_mapping_exceeds_same_bound=int((np.stack(wrong)>b).sum()),
        raw_qpos_substitution_exceeds_same_bound=int((np.stack(raw_state_errors)>b).sum()),
        max_instantaneous_qpos_vs_consumed_sensor_position_rad=max_sensor_position_delta.tolist(),
        full20_actual_physics_packet_CTRL_retained=True,exact_after_step_trace_token_packet_joins=clock_joins,
        last_PD_first17_to_next_physics_boundary_matches=len(applied_ctrl_deltas),
        max_first17_PD_to_next_physics_CTRL_difference_Nm=max(applied_ctrl_deltas,default=None),
        full18_PD_to_actual_physics_torque_comparisons=len(applied_full_errors),
        full18_applied_math_exceeds_recording_bound=int((np.stack(applied_full_errors)>np.stack(applied_full_bounds)).sum()),
        full18_applied_max_abs_error_Nm=np.max(applied_full_errors,axis=0).tolist(),
        direct_controller_selected_reference_in_original_archive=False,examples=examples,
        original_task_result=dict(unsafe=result['unsafe'],technical_failure=result['technical_failure'],detail=result['detail']),
        model_calls=0,optimizer_updates=0,physics_ticks=0,new_native_attempts=0)
    write(out/(case.name+'_ACTUAL.json'),output)
    return output

def run(root,attempt='01'):
    out=root/('A0_PD_USE'if attempt=='01'else'A0_PD_USE_R2');out.mkdir(mode=0o700);start=time.monotonic()
    results=[analyze(WORK/a/b,out)for a,b in CASES]
    value=dict(status='ARCHIVED_DIRECT_PD_AXIS_CLOCK_AND_ALGEBRA_AUDIT_COMPLETE',
        cases=[dict(episode=r['episode'],PD_pairs=r['exact_same_OBS_version_clock_pairs'],math_exceeds_bound=r['actual_PD_math_exceeds_bound'],
            wrong_mapping_exceeds_bound=r['wrong_identity_mapping_exceeds_same_bound'],raw_qpos_substitution_exceeds_bound=r['raw_qpos_substitution_exceeds_same_bound'],
            exact_physical_packet_joins=r['exact_after_step_trace_token_packet_joins'],
            PD_first17_to_next_physics_matches=r['last_PD_first17_to_next_physics_boundary_matches'],
            full18_actual_physics_comparisons=r['full18_PD_to_actual_physics_torque_comparisons'],
            full18_math_exceeds_bound=r['full18_applied_math_exceeds_recording_bound'],
            max_PD_to_next_physics_delta_Nm=r['max_first17_PD_to_next_physics_CTRL_difference_Nm'])for r in results],
        all_recorded_PD_math_within_quantization_bound=all(r['actual_PD_math_exceeds_bound']==0 for r in results),
        all_full18_actual_physics_PD_math_within_quantization_bound=all(r['full18_applied_math_exceeds_recording_bound']==0 for r in results),
        original_complete_task_denominators_unchanged=True,
        original_controller_selected_reference_still_missing=True,missing_callback_last3_not_imputed=True,
        code_sha256=sha(Path(__file__)),model_calls=0,optimizer_updates=0,physics_ticks=0,new_native_attempts=0,
        wall_seconds=time.monotonic()-start)
    write(out/'ACTUAL.json',value);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--attempt',choices=('01','02'),default='01');run(**vars(p.parse_args()))
