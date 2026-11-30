"""Existing1419-row CPU reference-type counterfactual; no driver deployment."""
import argparse, json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write
from gq_reference_governor import CLOSED, OPEN, DT


def run(root):
    source = root / 'F4_PREVIOUS_COMMAND_INVENTORY_01/CAUSAL_CONTEXT.private.json'
    records = json.loads(source.read_bytes())['rows']
    assert len(records) == 1419
    proof = json.loads((root / 'F5_PROGRESS_DATA/ACTUAL.json').read_bytes())
    assert sha(source) == proof['prior_real_consumption_context_SHA256']
    previous = np.asarray([x['width_m'] for x in records], np.float64)
    measured = np.asarray([x['measured_width_m'] for x in records], np.float64)
    assert np.isfinite([previous, measured]).all()
    assert np.all((previous >= CLOSED) & (previous <= OPEN))
    results = {}
    for speed in [.04, .06]:
        delta = speed * DT
        # The first knot must satisfy previous-command seam and BOTH internal
        # reference reachability. Here both are assigned the same value only
        # to diagnose the proposed substitution; they are not runtime telemetry.
        low = np.maximum.reduce([np.full(1419, CLOSED), previous - delta, measured - delta])
        high = np.minimum.reduce([np.full(1419, OPEN), previous + delta, measured + delta])
        outside = (measured < CLOSED) | (measured > OPEN)
        empty = low > high
        previous_low = np.maximum(CLOSED, previous - delta)
        previous_high = np.minimum(OPEN, previous + delta)
        assert np.all(previous_low <= previous_high)
        groups = {}
        for group in ['APPROACH_DESCEND', 'CLOSE', 'LIFT', 'HOLD']:
            take = np.asarray([x['group'] == group for x in records])
            groups[group] = dict(n=int(take.sum()),
                                 measured_as_internal_outside_reference_stroke=int((outside & take).sum()),
                                 measured_as_internal_empty_first_interval=int((empty & take).sum()),
                                 measured_substitution_reject_union=int(((outside | empty) & take).sum()),
                                 previous_equal_internal_hypothesis_first_interval_nonempty=int(take.sum()))
        results[f'G{int(speed * 1000)}'] = dict(speed_m_s=speed, max_first_reference_displacement_m=delta,
                                              groups=groups,
                                              measured_substitution_reject_union=int((outside | empty).sum()))
    out = root / 'GQ/GQ_MEASURED_STATE_SUBSTITUTION_CPU_ACTUAL.json'
    assert not out.exists()
    write(out, dict(status='ACTUAL1419_SCALAR_CONTEXT_REFERENCE_TYPE_COUNTERFACTUAL_CPU_COMPLETE',
                    results=results, source_context_SHA256=sha(source),
                    governor_source_SHA256=sha(Path(__import__('gq_reference_governor').__file__)),
                    source_SHA256=sha(Path(__file__)),
                    actual_commands_and_measured_state_from_real_archive=True,
                    internal_reference_assignments_both_hypothetical_not_direct_runtime_telemetry=True,
                    previous_equal_internal_not_proven_for_all1419=True,
                    measured_outside_command_stroke_not_declared_physical_safety_failure=True,
                    no_new_driver_or_native_permission_and_no_safety_threshold_change=True,
                    mathematical_first_interval_not_physics_or_task_success=True,
                    new_model_calls=0, optimizer_updates=0, native_starts=0, physics_ticks=0))
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
