"""CPU-only target-to-feasible jaw reference proposal, not a deployed codec.

No object, task phase, Teacher, desired closure, state compensation or model
input. The caller MUST provide actual causal internal references for native
use. Archived demonstrations do not contain those fields: offline hypotheses
must remain labeled synthetic and cannot authorize physical execution.
"""
import numpy as np

VERSION='GQ_TARGET_TO_REFERENCE_CAUSAL_JAW_CPU_V1_NOT_DEPLOYED'
CLOSED=.002
OPEN=.044-.002
DT=.05


def generate(raw_H40,previous_consumed_width_m,internal_left_right_m,*,speed_m_s):
    raw=np.asarray(raw_H40,dtype=np.float64)
    state=np.asarray(internal_left_right_m,dtype=np.float64).copy()
    previous=float(previous_consumed_width_m);speed=float(speed_m_s)
    if raw.shape!=(40,10)or state.shape!=(2,)or not np.isfinite(raw).all()or not np.isfinite(state).all():
        raise ValueError('FINITE_FULL_H40_AND_TWO_CAUSAL_INTERNAL_REFERENCES_REQUIRED')
    if not np.isfinite(previous)or speed not in(.04,.06):raise ValueError('FIXED_G40_OR_G60_CPU_CONTRACT')
    if not CLOSED<=previous<=OPEN or np.any(state<CLOSED)or np.any(state>OPEN):
        raise ValueError('CAUSAL_REFERENCE_OUTSIDE_FIXED_WORKING_STROKE')
    # Original raw width convention is retained; out-of-range targets are not
    # converted into legal inputs by hidden clipping.
    requested=CLOSED+.040*raw[:,9]
    if np.any(raw[:,9]<0)or np.any(raw[:,9]>1)or np.any(requested<CLOSED)or np.any(requested>OPEN+1e-16):
        raise ValueError('RAW_TARGET_OUTSIDE_FIXED_WORKING_STROKE')
    emitted=[];limited=[];delta=speed*DT;first_interval=None
    for target in requested:
        low=max(CLOSED,previous-delta,float(np.max(state-delta)))
        high=min(OPEN,previous+delta,float(np.min(state+delta)))
        if low>high+1e-15:raise ValueError('NO_REFERENCE_SATISFIES_EXTERNAL_SEAM_AND_BOTH_INTERNAL_REACHABILITY')
        if low>high:raise ValueError('NUMERIC_INTERVAL_EMPTY_NO_SILENT_RELAXATION')
        if first_interval is None:first_interval=[low,high]
        value=min(high,max(low,float(target)))
        limited.append(value!=float(target));emitted.append(value)
        # Internal targets, not measured joints: verify the existing driver
        # reference law over exactly25 actual2ms ticks for a held command.
        for _ in range(25):state+=np.clip(value-state,-speed*.002,speed*.002)
        if np.max(abs(state-value))>1e-12:raise ValueError('INTERNAL_REFERENCE_NOT_REACHABLE_ON50MS_CLOCK')
        previous=value
    emitted=np.asarray(emitted);action=raw.copy();mask=np.asarray(limited,dtype=bool)
    action[mask,9]=(emitted[mask]-CLOSED)/.040
    if not np.array_equal(action[:,:9],raw[:,:9]):raise AssertionError('NONJAW_OUTPUT_CHANGED')
    rates=abs(np.diff(np.r_[previous_consumed_width_m,emitted]))/DT
    if rates.max()>speed+1e-12:raise AssertionError('EMITTED_FULL_H40_OR_FIRST_SEAM_RATE')
    return dict(version=VERSION,emitted_H40=action,raw_width_m=requested,emitted_width_m=emitted,
        rate_limited_knots=np.flatnonzero(limited),first_feasible_interval_m=first_interval,
        original_raw_unchanged=True,nonjaw_bitwise_unchanged=True,
        causal_initial_reference_input=internal_left_right_m,
        actual_measured_joint_state_is_not_used_as_internal_reference=True,
        native_admitted=False)


def cpu_tests():
    action=np.zeros((40,10),dtype=np.float64);action[:,9]=.5
    out=generate(action,.022,[.022,.022],speed_m_s=.04)
    assert np.array_equal(out['emitted_H40'],action)
    ramp=action.copy();ramp[:,9]=np.linspace(.5,0.,40)
    got=generate(ramp,.022,[.022,.022],speed_m_s=.04)
    assert np.max(abs(got['emitted_width_m']-(CLOSED+.040*ramp[:,9])))<1e-15
    jump=action.copy();jump[:,9]=0
    got=generate(jump,.042-1e-17,[.042-1e-17,.042-1e-17],speed_m_s=.04)
    assert abs(got['emitted_width_m'][0]-.040)<1e-14
    # Prefix causality: changing later target knots cannot change earlier refs.
    alternate=jump.copy();alternate[10:,9]=1.
    changed=generate(alternate,.042-1e-17,[.042-1e-17,.042-1e-17],speed_m_s=.04)
    assert np.array_equal(changed['emitted_H40'][:10],got['emitted_H40'][:10])
    rejected=0
    bad=action.copy();bad[1,9]=1.01
    for args in [(bad,.022,[.022,.022]),(action,.002,[.042-1e-17,.042-1e-17]),
                 (action,.022,[float('nan'),.022]),(action,.022,[.022]),(action,.044,[.022,.022])]:
        try:generate(*args,speed_m_s=.04)
        except ValueError:rejected+=1
    assert rejected==5
    return dict(identity_on_feasible_targets=True,causal_prefix=True,fullH40_and_first_seam=True,
        ideal_driver25_by2ms_reachability=True,all5_invalid_or_infeasible_inputs_rejected=True,
        no_phase_or_teacher_arguments=True,model_or_physics_calls=0)
