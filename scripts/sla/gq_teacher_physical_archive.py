"""Stream the six closed Teacher per-tick journals; no new integration."""
import argparse,json,math,struct,time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def run(root):
    import mujoco
    out=root/'GQ/GQ_TEACHER_ARCHIVED_PHYSICAL_ACTUAL.json';assert not out.exists()
    cases=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases')
    records=[];start=time.monotonic()
    for case in sorted(cases.iterdir()):
        if not case.is_dir():continue
        spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes())
        result=json.loads((case/'RESULT.private.json').read_bytes());assert result['detail']['task_success']
        scene=Path(spec['model_path']);model=mujoco.MjModel.from_binary_path(str(scene))
        joint=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'task_'+side+'_slide')for side in ('left','right')]
        qa=[int(model.jnt_qposadr[j])for j in joint];va=[int(model.jnt_dofadr[j])for j in joint]
        pads=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'task_'+side+'_pad')for side in ('left','right')]
        names={i:mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i)for i in range(model.ngeom)}
        journal=case/'native-01/state.bin.journal'
        finger=[dict(side=side,q_min_m=math.inf,q_max_m=-math.inf,abs_velocity_max_m_s=0.,
            abs_acceleration_between_samples_max_m_s2=0.,motor_abs_ctrl_max_N=0.,motor_saturated_ticks=0,
            contact_ticks=0,contact_normal_sum_peak_N=0.,contact_force_norm_sum_peak_N=0.,
            contact_normal_discrete_integral_Ns=0.,contact_force_norm_discrete_integral_Ns=0.,
            maximum_pad_penetration_m=0.)for side in ('left','right')]
        count=0;previous_step=0;previous_time=0.;previous_velocity=None;clock_errors=0;nonfinite=0;min_dt=math.inf;max_dt=0.;pairs=set()
        with journal.open('rb')as f:
            while True:
                header=f.read(4)
                if not header:break
                assert len(header)==4;length=struct.unpack('<I',header)[0]
                assert 832<=length<=10_000_000
                payload=f.read(length);assert len(payload)==length and payload[:8]==b'GRTSTATE'
                step,clock,nq,nv,nu=struct.unpack_from('<QdIII',payload,8)
                assert (nq,nv,nu)==(model.nq,model.nv,model.nu)
                q=np.frombuffer(payload,dtype='<f8',count=nq,offset=36)
                velocity=np.frombuffer(payload,dtype='<f8',count=nv,offset=36+8*nq)
                ctrl=np.frombuffer(payload,dtype='<f8',count=nu,offset=36+8*(nq+nv))
                offset=36+8*(nq+nv+nu);ncon=struct.unpack_from('<I',payload,offset)[0];offset+=4
                assert offset+160*ncon==length
                dt=clock-previous_time
                clock_errors+=int(step!=previous_step+1 or abs(dt-.002)>1e-8)
                min_dt=min(min_dt,dt);max_dt=max(max_dt,dt)
                nonfinite+=int(not(math.isfinite(clock)and np.isfinite(q).all()and np.isfinite(velocity).all()and np.isfinite(ctrl).all()))
                normal=[0.,0.];norm=[0.,0.];penetration=[0.,0.];touching=[False,False]
                for i in range(ncon):
                    a,b,dist=struct.unpack_from('<IId',payload,offset+160*i)
                    force=np.frombuffer(payload,dtype='<f8',count=6,offset=offset+160*i+16)
                    assert np.isfinite(force).all()and math.isfinite(dist)
                    for k,pad in enumerate(pads):
                        if pad not in (a,b):continue
                        touching[k]=True;normal[k]+=max(0.,float(force[0]));norm[k]+=float(np.linalg.norm(force[:3]))
                        penetration[k]=max(penetration[k],max(0.,-dist));pairs.add((names[a],names[b]))
                for k,rec in enumerate(finger):
                    rec['q_min_m']=min(rec['q_min_m'],float(q[qa[k]]));rec['q_max_m']=max(rec['q_max_m'],float(q[qa[k]]))
                    rec['abs_velocity_max_m_s']=max(rec['abs_velocity_max_m_s'],abs(float(velocity[va[k]])))
                    if previous_velocity is not None:
                        rec['abs_acceleration_between_samples_max_m_s2']=max(rec['abs_acceleration_between_samples_max_m_s2'],abs(float(velocity[va[k]])-previous_velocity[k])/dt)
                    rec['motor_abs_ctrl_max_N']=max(rec['motor_abs_ctrl_max_N'],abs(float(ctrl[18+k])))
                    rec['motor_saturated_ticks']+=int(abs(float(ctrl[18+k]))>=8-1e-9)
                    rec['contact_ticks']+=int(touching[k]);rec['contact_normal_sum_peak_N']=max(rec['contact_normal_sum_peak_N'],normal[k])
                    rec['contact_force_norm_sum_peak_N']=max(rec['contact_force_norm_sum_peak_N'],norm[k])
                    rec['contact_normal_discrete_integral_Ns']+=normal[k]*dt;rec['contact_force_norm_discrete_integral_Ns']+=norm[k]*dt
                    rec['maximum_pad_penetration_m']=max(rec['maximum_pad_penetration_m'],penetration[k])
                previous_velocity=[float(velocity[v])for v in va];previous_step=step;previous_time=clock;count+=1
        expected=result['actual_native_integrations']
        for rec in finger:rec['motor_saturated_fraction']=rec['motor_saturated_ticks']/count
        records.append(dict(case=case.name,original_result_SHA256=sha(case/'RESULT.private.json'),journal_SHA256=sha(journal),
            journal_bytes=journal.stat().st_size,scene_SHA256=sha(scene),samples=count,expected_actual_integrations=expected,
            all_actual_ticks_present=count==expected,dt_min_s=min_dt,dt_max_s=max_dt,clock_errors=clock_errors,
            finite_state_failures=nonfinite,fingers=finger,pad_contact_pairs=sorted(pairs)))
    assert len(records)==6
    write(out,dict(status='SIX_EXISTING_TEACHER_NATIVE_PER_TICK_FINGER_AND_CONTACT_AUDIT_NOT_NEW_QUALIFICATION',
        cases=records,total_archived_actual_ticks=sum(x['samples']for x in records),
        all_recorded_ticks_complete=all(x['all_actual_ticks_present']and x['clock_errors']==0 for x in records),
        per_finger_units='SLIDE_METRES_MOTOR_NEWTONS; NOT_FULL_GAP',
        force_definition='PER_PAD_SUM_OF_CONTACT_NORMAL_AND_FORCE_NORMS; NOT_NET_WORLD_FORCE',
        impulse_definition='RECTANGULAR_2MS_DISCRETE_FORCE_INTEGRAL; NOT_RESOLVED_CONTINUOUS_IMPACT_PEAK',
        missing=['DRIVER_INTERNAL_SLEW_TARGET','NEW_GQ_PROFILE_FORCE_LIMIT_DERIVATION','NATIVE_NEW_CONTRACT_STOP_QUALIFICATION'],
        no_threshold_selected_from_new_candidate_outcomes=True,new_acceptance_thresholds_not_assigned=True,
        no_new_native_qualification=True,new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        wall_seconds=time.monotonic()-start,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(cases=len(records),archived_ticks=sum(x['samples']for x in records),
        all_recorded_ticks_complete=all(x['all_actual_ticks_present']and not x['clock_errors']for x in records),
        maximum_per_pad_contact_normal_N=max(f['contact_normal_sum_peak_N']for r in records for f in r['fingers']),
        maximum_actual_finger_speed_m_s=max(f['abs_velocity_max_m_s']for r in records for f in r['fingers']))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
