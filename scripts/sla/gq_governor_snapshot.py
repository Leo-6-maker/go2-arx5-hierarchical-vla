"""CPU preparation: causal read-API packet to Governor, never a native admission."""
import math
import numpy as np
from gq_reference_governor import generate, CLOSED, OPEN


def from_snapshot(raw, values, counters, flags, *, native_time, boundary_step,
                  consumed_sequence, expected_previous_command_m, speed_m_s):
    """Caller must capture the proposed API on its owning mj_step boundary.

    These checks detect stale/mismatched metadata, not concurrent snapshot
    atomicity or the provenance of arbitrary caller-supplied numbers.
    """
    value = np.asarray(values, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError('FINITE_READ_API_VALUES4_REQUIRED')
    if len(counters) != 2 or any(type(x) is not int or not 0 <= x < 2**64 for x in counters):
        raise ValueError('EXACT_UINT64_SEQUENCE_AND_STEP_REQUIRED')
    if type(flags) is not int or flags != 3:
        raise ValueError('INITIALIZED_COMMAND_PRESENT_NO_LATCHED_FAULT_REQUIRED')
    if type(boundary_step) is not int or counters[1] != boundary_step:
        raise ValueError('SNAPSHOT_NOT_AT_EXPECTED_STEP')
    if type(consumed_sequence) is not int or counters[0] != consumed_sequence:
        raise ValueError('SNAPSHOT_NOT_FOR_LAST_CONSUMED_COMMAND')
    if not math.isfinite(native_time) or native_time < 0 or value[3] <= native_time:
        raise ValueError('CURRENT_COMMAND_EXPIRED_OR_CLOCK_INVALID')
    # Source driver records opening as a mechanical-travel fraction. It is not
    # the EEF action's 2mm+40mm*f convention or an actual finger measurement.
    previous = .044 * value[2]
    if not math.isfinite(expected_previous_command_m) or not CLOSED <= previous <= OPEN:
        raise ValueError('PREVIOUS_CONSUMED_COMMAND_OUTSIDE_COMMAND_STROKE')
    if abs(previous - expected_previous_command_m) > 1e-12:
        raise ValueError('READ_API_COMMAND_DOES_NOT_MATCH_CONSUMPTION_ACK')
    result = generate(raw, previous, value[:2], speed_m_s=speed_m_s)
    result.update(snapshot_step=boundary_step, snapshot_sequence=consumed_sequence,
        source_command_fraction=float(value[2]), source_expiry_native_s=float(value[3]),
        read_API_variant_requires_new_native_qualification=True,
        physical_STOP_qualification_transferred=False, native_admitted=False)
    return result


def cpu_tests():
    raw = np.zeros((40, 10), dtype=np.float64); raw[:, 9] = .5
    base = dict(values=[.022, .022, .5, 12.4], counters=[19, 6000], flags=3,
        native_time=12., boundary_step=6000, consumed_sequence=19,
        expected_previous_command_m=.022, speed_m_s=.04)
    original = raw.copy()
    result = from_snapshot(raw, **base)
    assert np.array_equal(result['emitted_H40'], original)
    # Stale sequence/step, absent command, fault, unknown flags, expiry, wrong
    # codec/ACK and invalid internal reference must all fail before generation.
    negative = [dict(counters=[18, 6000]), dict(counters=[19, 5999]),
        dict(flags=1), dict(flags=7), dict(flags=11), dict(flags=True),
        dict(values=[.022, .022, .5, 12.]), dict(native_time=float('nan')),
        dict(expected_previous_command_m=.023), dict(values=[.022, .022, 1., 12.4]),
        dict(values=[float('nan'), .022, .5, 12.4]), dict(counters=[19., 6000]),
        dict(values=[.002, .042, .5, 12.4]), dict(boundary_step=6001)]
    for changed in negative:
        try:
            from_snapshot(raw, **(base | changed))
        except ValueError:
            pass
        else:
            raise AssertionError(('INVALID_SNAPSHOT_ACCEPTED', changed))
    assert np.array_equal(raw, original)
    return dict(positive_snapshot_identity=True, invalid_snapshots_rejected=len(negative),
        original_governor_unchanged=True, no_measurement_or_teacher_input=True,
        actual_read_API_capture_not_exercised=True, native_deployed=False,
        model_calls=0, optimizer_updates=0, physics_ticks=0)


if __name__ == '__main__':
    import json
    print(json.dumps(cpu_tests()))
