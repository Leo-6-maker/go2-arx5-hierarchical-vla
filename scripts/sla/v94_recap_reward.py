"""Registered HOLD cost/terminal/advantage math; no simulator or model dependency."""
import math

TMAX=120
NORMALIZER=3*TMAX


def cost(actual_dt_s,terminal=None):
    if not math.isfinite(actual_dt_s)or actual_dt_s<=0:raise ValueError('REAL_POSITIVE_CONSUMED_TIME_REQUIRED')
    if terminal not in [None,'SUCCESS','FAILURE']:raise ValueError('CENSORED_OR_UNKNOWN_IS_NOT_A_TRUE_TERMINAL')
    return -actual_dt_s/.5-(2*TMAX if terminal=='FAILURE'else 0)


def mc_return(start_tick,terminal_tick,outcome):
    if outcome not in ['SUCCESS','FAILURE']:return None
    if terminal_tick<start_tick:raise ValueError('BACKWARDS_NATIVE_CLOCK')
    raw=-(terminal_tick-start_tick)*.002/.5-(2*TMAX if outcome=='FAILURE'else 0)
    normalized=raw/NORMALIZER
    if not -1<=normalized<=0:raise ValueError('RETURN_OUTSIDE_REGISTERED_BINS_NO_SILENT_CLIPPING')
    return normalized


def one_step_advantage(reward_raw,value_pre,value_post,*,true_terminal=False,contiguous=True,intervention=False):
    if not contiguous or intervention:raise ValueError('NO_ADVANTAGE_ACROSS_GAPS_OR_TEACHER_INTERVENTION')
    values=[reward_raw,value_pre]+([]if true_terminal else[value_post])
    if not all(math.isfinite(x)for x in values):raise ValueError('FINITE_REAL_VALUE_PREDICTIONS_REQUIRED')
    return reward_raw/NORMALIZER+(0. if true_terminal else value_post)-value_pre


def cpu_fixtures():
    assert cost(.5)==-1 and cost(.1)==-.2 and cost(.5,'FAILURE')==-241
    assert mc_return(100,350,'SUCCESS')==-1/360
    assert mc_return(100,350,'FAILURE')==-241/360
    assert mc_return(100,350,'CENSORED')is None
    assert abs(one_step_advantage(-1,-.2,-.19)-(-1/360+.01))<1e-15
    assert abs(one_step_advantage(-1,-.2,float('nan'),true_terminal=True)-(-1/360+.2))<1e-15
    for kwargs in [dict(contiguous=False),dict(intervention=True)]:
        try:one_step_advantage(-1,-.2,-.19,**kwargs)
        except ValueError:pass
        else:raise AssertionError('INVALID_CREDIT_JOIN_ALLOWED')
    try:mc_return(0,30250,'FAILURE')
    except ValueError:pass
    else:raise AssertionError('OUT_OF_REGISTERED_RETURN_SILENTLY_CLIPPED')
    return dict(actual_dt_cost=True,true_failure_penalty_240=True,unknown_censored_not_terminal=True,
        normalized_value_and_reward_units_match=True,terminal_bootstrap_zero=True,no_gap_or_intervention_credit=True,
        out_of_range_target_rejected_not_clipped=True)
