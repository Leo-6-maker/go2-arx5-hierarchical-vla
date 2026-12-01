"""Explicit T0/T1 estimates; preserve observed reference velocity, never claim hidden truth."""
import numpy as np
from go2arx5_vla.trajectory.so3 import quat_to_matrix
from go2arx5_vla.world_model.mobile_continuous_teacher_v2 import rotation_vector
from v97_d9_boundary import complete_boundary


class Infeasible(ValueError):
    def __init__(self,detail):super().__init__('DISJOINT_FILTER_STATE_CONSTRAINT_BALLS');self.detail=detail


def state(consumed):
    poses=np.asarray([r['accepted_boundary']['accepted_pose7']for r in consumed['confirmed_intervals']],float)
    if poses.shape!=(10,7)or not np.isfinite(poses).all()or np.any(np.linalg.norm(poses[:,3:],axis=1)<1e-14):
        raise ValueError('FINITE_TEN_REAL_ACK_POSES_REQUIRED')
    matrices=[quat_to_matrix(p[3:])for p in poses]
    v=np.diff(poses[:,:3],axis=0)/.05
    w=np.asarray([rotation_vector(b@a.T)/.05 for a,b in zip(matrices,matrices[1:])])
    return v,w


def ball(value,center,radius):
    d=value-center;n=np.linalg.norm(d)
    return value.copy()if n<=radius else center+d*(radius/n)


def estimate_inner(z0,velocity,radius,acceleration,tau,channel):
    n=float(np.linalg.norm(velocity));reach=radius+tau*acceleration
    if n>reach+1e-12:
        raise Infeasible(dict(channel=channel,observed_velocity_norm=n,
            inner_state_radius=radius,acceleration_radius=tau*acceleration,
            necessary_upper_bound=reach,proof='distance between ball centers exceeds sum of radii',
            scope='THIS_T1_ESTIMATOR_NOT_ALL_POSSIBLE_TEACHERS_OR_PHYSICAL_SYSTEMS'))
    x=z0.copy();p=np.zeros(3);q=np.zeros(3)
    for _ in range(512):
        y=ball(x+p,np.zeros(3),radius);p=x+p-y
        z=ball(y+q,velocity,tau*acceleration);q=y+q-z;x=z
    if np.linalg.norm(x)>radius+1e-12 or np.linalg.norm(x-velocity)>tau*acceleration+1e-12:
        raise ValueError('CONSTRAINED_ESTIMATE_NUMERICAL_NONCONVERGENCE_NOT_PROVEN_INFEASIBLE')
    return x,dict(unconstrained_inner_state=z0.tolist(),constrained_inner_state=x.tolist(),
        projection_distance=float(np.linalg.norm(x-z0)),inner_norm=float(np.linalg.norm(x)),
        implied_acceleration_norm=float(np.linalg.norm(x-velocity)/tau),incoming_velocity_not_modified=True)


def apply(teacher,meta,consumed,method):
    complete_boundary(meta,consumed)
    if teacher.pending is not None:raise ValueError('NO_INFLIGHT_TEACHER_PREVIEW')
    if teacher.last_committed_step not in (None,consumed['native_start_step']):
        raise ValueError('ONLY_ACTUAL_PRIOR_TEACHER_COMMIT_OR_EXPLICIT_FRESH_TAKEOVER')
    phase=(teacher.stage,teacher.handoff_step,teacher.close_start)
    v,w=state(consumed);velocity=v[-1].copy();omega=w[-1].copy()
    a=(v[-1]-v[-2])/.05;alpha=(w[-1]-w[-2])/.05
    if method=='T0':z=velocity+.15*a;az=omega+.3*alpha;detail={}
    elif method=='T1':
        lag=np.arange(1,5)*.05
        a_ls=np.sum(lag[:,None]*(velocity-v[-2:-6:-1]),axis=0)/np.sum(lag**2)
        alpha_ls=np.sum(lag[:,None]*(omega-w[-2:-6:-1]),axis=0)/np.sum(lag**2)
        z,zd=estimate_inner(velocity+.15*a_ls,velocity,.0075,.25,.15,'translation')
        az,ad=estimate_inner(omega+.3*alpha_ls,omega,.02,1.,.3,'rotation')
        detail=dict(acceleration_LS=a_ls.tolist(),angular_acceleration_LS=alpha_ls.tolist(),translation_constraint=zd,rotation_constraint=ad)
    else:raise ValueError(method)
    teacher.velocity=velocity.copy();teacher.inner_velocity=z.copy()
    teacher.angular_velocity=omega.copy();teacher.inner_angular_velocity=az.copy()
    if teacher.last_committed_step is not None:teacher.last_committed_step=consumed['terminal_native_step']
    assert (teacher.stage,teacher.handoff_step,teacher.close_start)==phase
    assert np.array_equal(teacher.velocity,velocity)and np.array_equal(teacher.angular_velocity,omega)
    return dict(method=method,actual_velocity_m_s=velocity.tolist(),actual_acceleration_finite_difference_m_s2=a.tolist(),
        actual_angular_velocity_rad_s=omega.tolist(),actual_angular_acceleration_finite_difference_rad_s2=alpha.tolist(),
        estimated_inner_velocity=z.tolist(),estimated_inner_angular_velocity=az.tolist(),
        phase_and_jaw_clock_preserved=True,Teacher_commit_not_called=True,
        actual_internal_Teacher_state_during_Student_not_observed=True,explicit_new_filter_estimate_not_historical_fact=True,**detail)
