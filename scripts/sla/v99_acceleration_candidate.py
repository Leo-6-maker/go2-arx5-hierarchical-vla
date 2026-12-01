"""CPU candidate only: widen bounded L1 timing search after its EEF refusal.

No controller, simulator, model or role-selection API is present. The original
compiler and all of its gates remain the authority. Deployment is separate.
"""
import numpy as np

EXTRA_STRETCH_FACTORS = (4, 8)


def extended_candidate(command, previous_pose, previous_width, consumed_pose, consumed_width):
    from scripts.sla import m38_command_continuity_v1 as c
    c.require(command.shape == (c.H40, 10), 'EXPECTED_ORIGINAL_FULL_H40_COMMAND')
    poses = c.matrix10(command)
    widths = command[:, 9] * c.native.MECHANICAL_TRAVEL_M
    trials = []
    order = sorted((n + (factor - 1) * (c.H40 - 1), factor, n)
                   for factor in EXTRA_STRETCH_FACTORS for n in range(1, c.MAX_BRIDGE_ATOMS + 1)
                   if c.P10 - (c.P10 - n) / factor <= c.MAX_P10_PHASE_LAG_ATOMS)
    for _, factor, n in order:
        bpose, bwidth = c.bridge(previous_pose, consumed_pose, poses[0], consumed_width, widths[0], n)
        spose, swidth = c.source_grid(poses, widths, factor)
        full_widths = np.r_[bwidth[:-1], swidth]
        rows = c.pose10(np.concatenate((bpose[:-1], spose)), full_widths / c.native.MECHANICAL_TRAVEL_M)
        try:
            windows, jaw = c.check_candidate(rows, full_widths, previous_width, previous_pose, consumed_pose)
        except ValueError as exc:
            trials.append(dict(stretch=factor, bridge_atoms=n, status='REJECTED', reason=str(exc)))
            continue
        indices = n + np.arange(c.H40) * factor
        c.require(np.allclose(rows[indices], command, atol=2e-7, rtol=0.),
                  'RETIME_MUST_PRESERVE_ALL_40_COMMAND_WAYPOINTS')
        trials.append(dict(stretch=factor, bridge_atoms=n, status='PASS'))
        return c.Candidate(rows, indices, n, factor, windows, jaw), trials
    raise ValueError('A1_BOUNDED_EXTRA_TIMING_EXHAUSTED: ' + str(trials))


def compile_link_candidate(adapter, prepared, sample, reference, response):
    """Use the original full compiler first; never alter an already legal result."""
    from scripts.sla import m38_native_link_v1 as link
    try:
        return link.compile_link(adapter, prepared, sample, reference, response)
    except link.StudentProposalRejected as error:
        refusal = str(error)
        if (not refusal.startswith('L1_BOUNDED_TRANSPORT_REJECTED: ')
                or 'ORIGINAL_FULL_PREVIEW_RATE_AND_ACCELERATION_LIMITS' not in refusal
                or not refusal.endswith('BOUNDED_CONTINUITY_EXHAUSTED: MOBILE_ORIGINAL_FULL40_EEF_GATE')):
            raise
    # This substitution changes only the timing-candidate generator. All input
    # checks, frame/reanchor semantics, decoder, full gates and wire code below
    # are the original function. It must run in an isolated CPU replay process.
    original = link.compile_rejected_reference
    metadata = {}
    def replacement(*args, **kwargs):
        if kwargs:
            raise ValueError('A1_DOES_NOT_CHANGE_JAW_BRIDGE')
        candidate, trials = extended_candidate(*args)
        metadata.update(trials=trials, original_L1_refusal=refusal)
        return candidate
    link.compile_rejected_reference = replacement
    try:
        program, evidence, speed = link.compile_link(adapter, prepared, sample, reference, response)
    finally:
        link.compile_rejected_reference = original
    evidence.update(A1_candidate=True, A1_extra_timing=metadata,
                    A1_changes_no_gate_or_source_waypoint=True)
    return program, evidence, speed
