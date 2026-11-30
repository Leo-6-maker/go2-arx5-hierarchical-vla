"""Separate a known unconsumed policy rejection from a real consumed transition."""
import math
from v94_recap_reward import TMAX, NORMALIZER, mc_return


def rejection_event(result, *, last_consumed_tick, lease_closed):
    """A failure event can affect earlier returns, never create an executed action."""
    detail = result['detail']
    rejection = detail.get('valid_policy_rejection', {})
    if detail.get('terminal_reason') != 'ORIGINAL_FULL_H40_POLICY_REJECTED':
        return None
    if (not lease_closed or not result.get('completed') or not result.get('shutdown_clean')
            or result.get('technical_failure') or result.get('unsafe')
            or not rejection.get('full_H40_checked') or rejection.get('installed') is not False
            or detail['terminal_native_step'] != last_consumed_tick
            or result['actual_native_integrations'] != last_consumed_tick):
        raise ValueError('CANNOT_PROVE_ZERO_EFFECT_POLICY_REJECTION_TERMINAL')
    return dict(outcome='FAILURE', actual_dt_s=0., native_tick=last_consumed_tick,
                event_reward_raw=-2*TMAX, event_reward_normalized=-2*TMAX/NORMALIZER,
                consumed_transition=False, rejected_action_is_Actor_label=False,
                fabricated_post_observation=False, earlier_real_frame_returns_eligible=True,
                main_critic_does_not_observe_rejection_or_future=True)


def return_before_rejection(observed_tick, event):
    if event['outcome'] != 'FAILURE' or event['consumed_transition']:
        raise ValueError('KNOWN_ZERO_EFFECT_FAILURE_EVENT_REQUIRED')
    return mc_return(observed_tick, event['native_tick'], 'FAILURE')


def cpu_fixtures():
    result = dict(completed=True, shutdown_clean=True, technical_failure=False, unsafe=False,
                  actual_native_integrations=1000,
                  detail=dict(terminal_reason='ORIGINAL_FULL_H40_POLICY_REJECTED', terminal_native_step=1000,
                              valid_policy_rejection=dict(full_H40_checked=True, installed=False)))
    event = rejection_event(result, last_consumed_tick=1000, lease_closed=True)
    assert event['actual_dt_s'] == 0 and not event['consumed_transition']
    assert not event['rejected_action_is_Actor_label'] and not event['fabricated_post_observation']
    assert return_before_rejection(750, event) == -241/360
    assert return_before_rejection(1000, event) == -240/360
    for change in ['technical', 'unclosed', 'new_ticks', 'installed']:
        import copy
        r = copy.deepcopy(result)
        if change == 'technical':
            r['technical_failure'] = True
        elif change == 'new_ticks':
            r['actual_native_integrations'] = 1001
        elif change == 'installed':
            r['detail']['valid_policy_rejection']['installed'] = True
        try:
            rejection_event(r, last_consumed_tick=1000, lease_closed=change != 'unclosed')
        except ValueError:
            pass
        else:
            raise AssertionError('UNPROVEN_FAILURE_ACCEPTED:'+change)
    result['detail']['terminal_reason'] = 'ADMINISTRATIVE_SAVE_EXIT'
    assert rejection_event(result, last_consumed_tick=1000, lease_closed=True) is None
    return dict(zero_time_failure_event_distinct_from_consumed_action=True,
                previous_real_return_includes_once_only_failure_penalty=True,
                immediate_failure_return_negative_two_thirds=True,
                unknown_technical_installed_or_unclosed_never_invented_terminal=True,
                no_rejected_action_or_fabricated_RGB_label=True, no_model_or_optimizer_calls=True)
