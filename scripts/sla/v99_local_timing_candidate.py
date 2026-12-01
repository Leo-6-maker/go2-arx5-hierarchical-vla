"""CPU-only A2: bounded per-segment timing; geometry and original gates frozen."""
import numpy as np

FACTORS = (1, 2, 4, 8)


def local_candidate(command, previous_pose, previous_width, consumed_pose, consumed_width):
    from scripts.sla import m38_command_continuity_v1 as c
    from go2arx5_vla.trajectory.so3 import matrix_to_quat,quat_slerp,quat_to_matrix,geodesic_angle
    c.require(command.shape==(40,10),'EXPECTED_ORIGINAL_FULL_H40_COMMAND')
    poses=c.matrix10(command);widths=command[:,9]*c.native.MECHANICAL_TRAVEL_M
    displacement=np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)
    angle=geodesic_angle(poses[:-1,:3,:3],poses[1:,:3,:3])
    jaw=np.abs(np.diff(widths))
    # Two neighbouring segment velocities each within half a*dt imply their
    # finite difference remains within a. This is an algorithmic sufficient
    # condition; the real original full-window checker still decides admission.
    max_step=c.native.MAX_TRANSLATION_ACCELERATION_M_S2*c.DT**2/2
    max_angle=c.native.MAX_ANGULAR_ACCELERATION_RAD_S2*c.DT**2/2
    factors=[]
    for d,a,w in zip(displacement,angle,jaw):
        legal=[f for f in FACTORS if d/f<=max_step and a/f<=max_angle
               and w/(f*c.DT)<=c.native.MAX_FINGER_SPEED_M_S]
        if not legal:raise ValueError('A2_FINITE_LOCAL_TIMING_FACTOR_CAP_EXHAUSTED')
        factors.append(min(legal))
    sampled=[];sampled_widths=[];quats=matrix_to_quat(poses[:,:3,:3])
    for k,f in enumerate(factors):
        u=np.arange(f,dtype=float)/f
        p=np.repeat(np.eye(4)[None],f,axis=0)
        p[:,:3,3]=(1-u[:,None])*poses[k,:3,3]+u[:,None]*poses[k+1,:3,3]
        p[:,:3,:3]=quat_to_matrix(quat_slerp(np.broadcast_to(quats[k],(f,4)),
                                            np.broadcast_to(quats[k+1],(f,4)),u))
        sampled.append(p);sampled_widths.append((1-u)*widths[k]+u*widths[k+1])
    spose=np.concatenate(sampled+[poses[-1:]])
    swidth=np.r_[np.concatenate(sampled_widths),widths[-1]]
    source_indices=np.r_[0,np.cumsum(factors)]
    trials=[]
    for n in range(1,c.MAX_BRIDGE_ATOMS+1):
        phase=float(np.interp(c.P10-n,source_indices,np.arange(c.H40)))
        if c.P10-phase>c.MAX_P10_PHASE_LAG_ATOMS:continue
        bpose,bwidth=c.bridge(previous_pose,consumed_pose,poses[0],consumed_width,widths[0],n)
        full_widths=np.r_[bwidth[:-1],swidth]
        rows=c.pose10(np.concatenate((bpose[:-1],spose)),full_widths/c.native.MECHANICAL_TRAVEL_M)
        try:windows,jaw_peak=c.check_candidate(rows,full_widths,previous_width,previous_pose,consumed_pose)
        except ValueError as exc:
            trials.append(dict(bridge_atoms=n,status='REJECTED',reason=str(exc)));continue
        indices=n+source_indices
        c.require(np.allclose(rows[indices],command,atol=2e-7,rtol=0.),
                  'RETIME_MUST_PRESERVE_ALL_40_COMMAND_WAYPOINTS')
        trials.append(dict(bridge_atoms=n,status='PASS'))
        return c.Candidate(rows,indices,n,None,windows,jaw_peak),dict(
            segment_factors=factors,source_indices=source_indices.tolist(),
            source_progress_P10_original_intervals=phase,bridge_trials=trials,
            first_original_source_interval_end_s=(n+factors[0])*c.DT,
            source_schedule_end_s=(len(rows)-1)*c.DT,
            complete_schedule_atoms=len(rows),
            conservative_translation_step_m=max_step,conservative_rotation_step_rad=max_angle)
    raise ValueError('A2_BOUNDED_LOCAL_TIMING_EXHAUSTED: '+str(trials))


def compile_link_candidate(adapter,prepared,sample,reference,response):
    from scripts.sla import m38_native_link_v1 as link
    try:return link.compile_link(adapter,prepared,sample,reference,response)
    except link.StudentProposalRejected as error:
        refusal=str(error)
        if (not refusal.startswith('L1_BOUNDED_TRANSPORT_REJECTED: ')
                or 'ORIGINAL_FULL_PREVIEW_RATE_AND_ACCELERATION_LIMITS'not in refusal
                or not refusal.endswith('BOUNDED_CONTINUITY_EXHAUSTED: MOBILE_ORIGINAL_FULL40_EEF_GATE')):raise
    original=link.compile_rejected_reference;metadata={}
    def replacement(*args,**kwargs):
        if kwargs:raise ValueError('A2_DOES_NOT_CHANGE_JAW_BRIDGE')
        candidate,detail=local_candidate(*args);metadata.update(detail);return candidate
    link.compile_rejected_reference=replacement
    try:program,evidence,speed=link.compile_link(adapter,prepared,sample,reference,response)
    finally:link.compile_rejected_reference=original
    # A nonuniform clock has no scalar stretch: expose exact per-knot timing.
    evidence.pop('source_time_stretch',None)
    evidence.update(A2_candidate=True,A2_local_timing=metadata,original_L1_refusal=refusal,
                    A2_changes_no_gate_or_source_waypoint=True)
    return program,evidence,speed
