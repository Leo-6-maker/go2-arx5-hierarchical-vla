# F1 C6/C0 full-task result: safe completion, no grasp, accumulating reference correction

Actual two-card scope: approved F1-G03 technical successor, C6 then C0; same reset 1721046573, policy seed 531914000, frozen Control250+F7-B250, .50 shared compute profile and original executor. Runtime source commit **24028abfc3b7c927a71c41d5e08e6f824d676f17**. All 120 actual noise tensors match across the two cards. Initial TCP differs by 0.1052 mm; accepted reference differs by 0.0666 µm. They are nominally matched separate Worlds, not identical states or independent release trials.

## Complete native result

|Condition|Native ticks|Decisions / confirmed atoms|Base travel|Grasp / lift / hold|Safety / record|
|---|---:|---:|---:|---|---|
|C6: current base6|35,703|120 / 1,200|169.00 mm|No grasp; 0 mm; 0 s|Clean / pass|
|C0: zero base6|35,703|120 / 1,200|184.23 mm|No grasp; 0 mm; 0 s|Clean / pass|

Both terminate at the original full task budget, **0/2 task successes**. First unmet phase is GRASP. No Teacher, takeover, shortened horizon, physical STOP or technical interruption occurred. This establishes complete real execution of both selectors, unlike the earlier intended-C6 technical invalidation whose selector was never reached. It does not establish useful autonomous manipulation or an advantage from base6.

There are 120 actual selector records per arm. C6 chose 5/2.5/0 mm on 33/8/79 queries; C0 on 40/12/68. All nonzero selections pass their additional raw, original compilation, jaw11 and source-progress checks. C0 has three **d=0 fallback** raw-stage diagnostic refusals at queries 74/86/109 despite original L1 compilation passing. These are preserved, not relabeled as raw passes. No qualification or task-success promotion follows from compiled legality.

The raw stage-close record retains the inherited template reason `ALL_EIGHT_D0_COMPLETE_TASK_ARMS_TERMINAL`. Its actual card list, results and budgets contain **two cards**, not eight. Neither raw file nor old results was rewritten.

## Local bounded bumps accumulate across replanning

The registered bump peaks at raw knot10 (500 ms) and returns to zero at knot20 (1 s). Every nonzero selection advances the source by exactly 10 atoms before the next replan: **41/41 C6 and 52/52 C0 returns are never consumed in their own P10**.

The original native interpreter replay compares the selected and baseline L1 endpoints at the same real observed state, accepted reference and two genuine past ACKs. It uses no new model generation or integration. Exact endpoint agreement remains required within 1e-7 m; that threshold was not relaxed.

|Reference decomposition on qualified recorded boundaries|C6|C0|
|---|---:|---:|
|Qualified queries / 120|118|119|
|Exact nonzero replays|39|51|
|Summed same-state baseline vertical increments|−162.506 mm|−190.025 mm|
|Summed local candidate vertical endpoint differences|+175.000 mm|+222.415 mm|
|Summed observed vertical reference increments on those queries|+12.494 mm|+32.390 mm|

Thus a per-query 2.5/5-mm modification is **not an episode-bounded correction**. On the qualified observed boundaries it repeatedly cancels downward baseline reference increments. Source-clock progress alone did not preserve progress toward the object.

These sums decompose reference commands conditional on the actually observed states. They are **not** a simulated alternative B0 trajectory, a physical displacement caused solely by the governor, or a causal success estimate. Query0 lacks the original two past ACKs in both cards. C6 query10 fails exact selected-endpoint replay by 39.6 µm and remains UNKNOWN; no baseline history is fabricated and it is excluded from the decomposition. The first replay stopped at that mismatch; the successor records it explicitly rather than relaxing the threshold.

## Task approach and jaw evidence

|Observed record|Historical B0|C6|C0|
|---|---:|---:|---:|
|Closest TCP to object origin|31.32 mm|111.79 mm|111.18 mm|
|TCP RMS relative to ACK receiver reference, whole record|25.94 mm|43.19 mm|36.75 mm|
|Same 603 clock points: receiver-reference RMS|25.94 mm|46.13 mm|37.91 mm|
|Minimum emitted jaw width|41.813 mm|42.000 mm|42.000 mm|
|Raw H40 queries with close below38mm only after P10|5/61|0/120|0/120|

The two new arms remain far from the object. Absence of the old wrist contact therefore cannot be called a task improvement. The tracking metric is relative to the confirmed **receiver** reference; the actual MRT-selected policy/reference identity remains unobserved. The common clock prefix does not make diverging physical states identical. The historical B0 used the old compute profile; it is not a newly randomized third arm.

The successful F1 Teacher reached 12.97 mm TCP-to-object-origin distance and completed grasp/lift/hold; it remains Teacher evidence, not student success. New C6/C0 P10s stay open throughout. Full raw H40 minima are 39.65/39.93 mm, so these new trajectories do not even reproduce the old B0's five late closing suffixes. Raw action width uses **2mm+40mm×working fraction**; compiled command width uses **44mm×mechanical fraction**. They are not interchangeable codecs.

The original exposed cache already contains closure behavior: among 19 CLOSE rows with usable original prefix masks, 12 B0 outputs and 9 targets go below38mm; all 20 LIFT and 18 HOLD rows do so. One CLOSE row has no usable prefix and stays missing. This is exposed-cache behavior, not new validation. All 54 added D9 corrections are PREGRASP (42 TRAIN, 12 correction-heldout); they add no genuine CLOSE/LIFT/HOLD coverage. Old data does contain those stages, so this is not evidence that the policy has never received closing supervision.

The read-only audit initially assumed source `local_row` equaled array offset and compared inactive suffix padding with labels. Both assumptions were rejected. The successor uses the sealed roster's `dataset_row` and unchanged common-fit mask; data, labels and masks were not edited. The inventory's `head_train` is the legacy `original_head_train` flag, not the new F9 TRAIN membership. All raw state/pose arrays, RGB, replay candidates and full traces remain on site; the public audit contains derived summaries.

## Settlement and next READY work

This stage adds **2 starts, 71,406 ticks, 240 requests and 720 START=COMPLETE task components**. Model-worker residence is 1,332.17 s, not GPU-busy time. Night native totals are **13 starts / 188,789 ticks**; Teacher2/2, original B0 0/1, C6 0/1, C0 0/1, one earlier intended-C6 technical invalidation, and seven probes remain distinct denominators.

Formal updates remain **3,600/9,250**; night formal500/1500 and engineering10 are unchanged. The six resource-diagnostic calls bring fixed totals to **4,557 START /4,553 COMPLETE of10,136**, preserving four historical missing completions. All four current leases are CLOSED, recorded supervisor/model/native processes are terminal, Core has no owner GPU compute process, and the latest Hopper check at05:56 SGT has no owner PBS job. Five discovery-head retention gates remain false; no conditional150, M6, FAST or GATE starts.

The next READY work is a **CPU-only scoring-goal and consumed-reference contract study**. Source review confirms that the decoder schedules translation as physical intent plus consumed-reference minus actual-TCP, while the selector scores predicted actual TCP against the baseline **scheduled control reference**. These target spaces differ. Their quantitative effect must be checked before treating an additional cumulative cap as the solution; source inspection alone does not establish the whole failure's cause.

First isolate the score-target semantics. If still justified, study episode-bounded carry separately, preserving the existing weights, candidate amplitudes, source progress, P10/H40, L1 and all physical protections. Do not change both factors at once. Reject unsupported candidates rather than clip history, preserve unknown initial/replay states, and distinguish shadow reference feasibility from actual behavior. No new World, formal training, seventh head, or reassignment of a closed role is implied. Do not add more SFT to compensate for this newly demonstrated interface mechanism.

[Native terminal](F1_SHARED_PAIR_TERMINAL_ACTUAL.json) · [settlement](F1_SHARED_PAIR_SETTLEMENT_ACTUAL.json) · [matched noise and contract qualifications](PAIR_MATCH_AND_CONTRACT_ACTUAL.json) · [jaw/stage/tracking audit](TASK_JAW_STAGE_PUBLIC_ACTUAL.json) · [native bump replay](BUMP_REPLANNING_AUDIT_ACTUAL.json) · [next CPU scope](REFERENCE_CARRY_CPU_SCOPE.json).
