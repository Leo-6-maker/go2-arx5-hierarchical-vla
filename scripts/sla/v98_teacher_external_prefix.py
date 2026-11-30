"""Future CPU candidate after native SciPy import failure: synchronize upper Teacher to actual externally consumed P10.

This observes real ACK knots; it never calls Teacher.commit for an unexecuted
Teacher proposal, resets a simulator, or claims controller-selected policy ID.
"""
import numpy as np
from go2arx5_vla.trajectory.so3 import quat_to_matrix
from go2arx5_vla.world_model.mobile_continuous_teacher_v2 import rotation_vector
from v97_d9_boundary import complete_boundary


def synchronize(teacher,metadata,consumed):
    complete_boundary(metadata,consumed)
    start=consumed['native_start_step'];end=consumed['terminal_native_step']
    if teacher.last_committed_step is None:return dict(first_external_prefix_before_Teacher_commit=True)
    if teacher.last_committed_step!=start or teacher.pending is not None:
        raise ValueError('EXTERNAL_PREFIX_REQUIRES_PRIOR_EXACT_TEACHER_COMMIT_NO_INFLIGHT_PREVIEW')
    old_stage=teacher.stage;old_handoff=teacher.handoff_step;old_close=teacher.close_start
    rows=consumed['confirmed_intervals'][-3:]
    matrices=[]
    for r in rows:
        p=np.asarray(r['accepted_boundary']['accepted_pose7'],np.float64)
        if not np.isfinite(p).all()or np.linalg.norm(p[3:])<1e-14:
            raise ValueError('FINITE_NONZERO_EXTERNAL_QUATERNION_REQUIRED')
        T=np.eye(4);T[:3,3]=p[:3];T[:3,:3]=quat_to_matrix(p[3:]);matrices.append(T)
    assert len(matrices)==3 and [r['native_end_step']for r in rows]==[end-50,end-25,end]
    velocities=[(matrices[i+1][:3,3]-matrices[i][:3,3])/.050 for i in [0,1]]
    angular=[rotation_vector(matrices[i+1][:3,:3]@matrices[i][:3,:3].T)/.050 for i in [0,1]]
    velocity=velocities[1];acceleration=(velocities[1]-velocities[0])/.050
    omega=angular[1];alpha=(angular[1]-angular[0])/.050
    from go2arx5_vla.world_model.mobile_continuous_teacher_v2 import TRANSLATION_TAU,ANGULAR_TAU
    inner_velocity=velocity+TRANSLATION_TAU*acceleration;inner_angular_velocity=omega+ANGULAR_TAU*alpha
    if not all(np.isfinite(x).all()for x in [velocity,inner_velocity,omega,inner_angular_velocity]):
        raise ValueError('FINITE_EXTERNAL_CONSUMPTION_KINEMATICS_REQUIRED')
    teacher.velocity=velocity.copy();teacher.inner_velocity=inner_velocity
    teacher.angular_velocity=omega.copy();teacher.inner_angular_velocity=inner_angular_velocity
    teacher.last_committed_step=end
    assert teacher.stage==old_stage and teacher.handoff_step==old_handoff and teacher.close_start==old_close
    return dict(external_source='ACTUAL_STUDENT_P10_ACK_KNOTS_NOT_UNCONSUMED_TEACHER',native_start_step=start,native_end_step=end,
        estimated_velocity_m_s=velocity.tolist(),estimated_acceleration_m_s2=acceleration.tolist(),
        estimated_angular_velocity_rad_s=omega.tolist(),estimated_angular_acceleration_rad_s2=alpha.tolist(),
        Teacher_phase_and_grip_clock_preserved=True,Teacher_commit_not_called=True,
        true_internal_filter_during_Student_not_observed=True,filter_state_is_new_explicit_endpoint_estimate=True,
        no_velocity_clamp_or_physical_guard_change=True,not_native_qualification=True)
