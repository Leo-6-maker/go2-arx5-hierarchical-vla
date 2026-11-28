"""Synthetic CPU checks of C2 quota feasibility; not actual data qualification."""

from collections import Counter
import json

from v71_c2_matched_sampling import PHASES, TIERS, QuotaInfeasible, resample_slots


def pools():
    result = {(TIERS[0], PHASES[0]): [1], (TIERS[1], PHASES[0]): [2, 3, 4, 5]}
    for number, phase in enumerate(PHASES):
        result[TIERS[2], phase] = list(range(10+number*10, 20+number*10))
    return result


def run():
    slot_phases = [PHASES[i % 4] for i in range(250)]
    candidate = pools()
    original = {k: list(v) for k, v in candidate.items()}
    rows, tiers, report = resample_slots(slot_phases, candidate, (13, 37, 200), 19)
    assert report["placed"] == 250
    assert Counter(tiers) == {TIERS[0]: 13, TIERS[1]: 37, TIERS[2]: 200}
    assert all(row in candidate[tier, phase] for row, tier, phase in zip(rows, tiers, slot_phases, strict=True))
    assert (rows, tiers, report) == resample_slots(slot_phases, candidate, (13, 37, 200), 19)
    assert candidate == original
    # A greedy early assignment would block the second tier. Exact flow reroutes
    # the handoff tier to DESCEND, leaving PREGRASP for its sole eligible tier.
    rerouting = {(TIERS[0], PHASES[0]): [1], (TIERS[0], PHASES[1]): [2],
                 (TIERS[1], PHASES[0]): [3]}
    rerouted, routed_tiers, _ = resample_slots([PHASES[0], PHASES[1]], rerouting, (1, 1, 0), 19)
    assert rerouted == [3, 2] and routed_tiers == [TIERS[1], TIERS[0]]
    # Only 49 PREGRASP slots cannot hold 50 handoff/early visits. No phase repair.
    limited = [PHASES[0]] * 49 + [PHASES[1]] * 201
    try:
        resample_slots(limited, candidate, (13, 37, 200), 19)
    except QuotaInfeasible as exc:
        assert exc.report["placed"] == 249 and sum(exc.report["unmet_tiers"].values()) == 1
    else:
        raise AssertionError("Infeasible 49-slot early support was accepted")
    # A missing full-support handoff pool must fail, not substitute an early row.
    absent = {k: v for k, v in candidate.items() if k[0] != TIERS[0]}
    try:
        resample_slots(slot_phases, absent, (13, 37, 200), 19)
    except QuotaInfeasible as exc:
        assert exc.report["unmet_tiers"][TIERS[0]] == 13
    else:
        raise AssertionError("Missing handoff support was accepted")
    for quotas in ((13, 37, 199), (-1, 51, 200)):
        try:
            resample_slots(slot_phases, candidate, quotas, 19)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid total or negative quota was accepted")
    print(json.dumps(dict(status="SYNTHETIC_CPU_C2_QUOTA_ALLOCATION_CHECKS_PASS",
        exact_quotas=True, phase_preserved=True, deterministic=True, input_unmodified=True,
        constrained_tier_assignment_rerouting_pass=True,
        insufficient_phase_rejected=True, missing_handoff_rejected=True, invalid_quotas_rejected=True,
        actual_production_bank_created=False, optimizer_updates=0, model_forwards=0, physics_integrations=0)))


if __name__ == "__main__":
    run()
