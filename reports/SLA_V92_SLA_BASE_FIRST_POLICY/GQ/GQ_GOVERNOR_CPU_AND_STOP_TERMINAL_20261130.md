# CPU Governor findings and actual STOP-card terminal

Actual snapshot 2026-11-30 00:04 SGT. Latest owner review [7257914304](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531#issuecomment-7257914304) was read in full. F4 stays CLOSED_NEGATIVE at250/arm; no500, new multi-source qualification/training, unmotivated SFT, RL or new data. Execution stays #531 with the existing N1 owner, registry, launcher and Journal.

## Subsequent actual update 00:20 SGT: movement observed, fault grant rejected, no STOP pass

The allocated technical successor G40 completed all5703initialization+500valid-motion ticks, reaching6203. Both fingers moved from approximately42mm to22.919/23.020mm, with final velocities-14.281/-14.327mm/s; over those500actualticks peak measured speeds32.415/32.389mm/s and peak motor inputs0.187/0.228N. These are actual unloaded G40 observations, not full profile/coupled/G60 qualification.

The invalid packet was written, but `advance_to(6204)` called the original EEF freshness validator with one tick. That validator correctly rejects incomplete25tick atoms before any ENTER/quota grant. Clock history ends6203, no INVALID_GRIPPER_PACKET driver marker exists, and actual physics stays6203. The owner then remained paused until controlled cleanup; expecting spontaneous termination was inappropriate because the fault had not entered the driver. All children exit0, leases close, G60unstarted. This is another technical negative, **not native STOP failure or PASS**. Cumulative GQ is2starts/8706ticks/0actualfaultentries, including prior2503. No sample is silently retried.

The CPU preflight had previously checked the new boundary allowlist but omitted the entire real advance chain. A new14-case test executes the actual `advance_to -> original require_live_window -> resume_clock_once` methods on private CPU fixtures. It reproduces the failure, then verifies the typed registered single-fault grant using the **unchanged complete25tick EEF freshness proof** before the single6204quota/ENTER. It does not grant25physicalticks or relax TTL; the original6204hard cap remains. Normal25tick behavior is unchanged. Expired/future reference, out-of-cap target, changed invalid packet and duplicate ENTER are rejected before publication. No native process or integration is used in this rehearsal.

GQ_STOP_FULL_ENTRY_SUCCESSOR_REGISTRY.json is a concrete new two-card request (ending03IDs), same12408tick total cap, same R2driver/observer/canonicalwaveform/guards and first-pass-before-second. It retains old8706ticks and grants no other fault/capacity/Governor tests. It is currently unallocated. Earlier paragraphs below describe preserved prior snapshots, not current PASS claims.

## Subsequent actual update 00:13 SGT

The user has now explicitly allocated the technical successor two-card scope, with all registered limits and first-pass-before-second retained. GQ_STOP_SUCCESSOR_USER_ALLOCATION_ACTUAL.json binds the new IDs; this does not remove the old2503tick negative or authorize any other fault/capacity/Governor test. New cold entryCPU preflight passed; service wm02-V92-GQ-STOP-NATIVE-03 was accepted through the existing registry/launcher. Results are pending; no STOP PASS is claimed here.

The initially hypothetical equal-command internal reference has additionally been audited by **causal source reconstruction**. Sixteen archived source cases cover377498actual2ms states. Starting from the original first pre-step state and using only previously consumed gripper commands, the exact hash-bound reference/PD law reproduces every recorded motor control with maximum error0N. All24diagnostic anchors' reconstructed internal left/right references equal their previous consumed external command exactly. Re-evaluating the192equal-command Governor outputs (4models x24inputs x2speeds) using these reconstructed initial references yields bitwise identical outputs. This strengthens the offline initialization evidence; it is still inferred state, not direct internal telemetry or native qualification. The asymmetric hypothesis remains synthetic. Original results are not overwritten.

An independent archive analysis also checks5078confirmed50ms Teacher atoms across all six successful DEV cases. It covers all post2503ticks and records arm/base velocities and actualTCP minus requested endpoint. HOLD requested-endpoint TCP RMS spans3.25–10.82mm. Every one of5078atoms lacks direct controller-selected policy-reference identity; receiver/solver target receipt is not relabeled as that identity. These are nominal tracking diagnostics, not qualification against the actual selected reference or full2ms velocity peaks. No fixed-base physical comparator has been run.

## Actual STOP panel: technical failure, no safety qualification

Explicit user allocation for the two cards was recorded. Service01 failed before creating a physical card because Journal was imported from the wrong module; actual0 starts/0ticks, terminal reconciled and its lease closed. That import was repaired, and CPU preflight was extended to test the actual existing Journal's once-only replay, parent imports and native launch argv.

Service02 launched **one G40_STOP_LATCH card**. The actual simulator/controller/solver initialized, and physics reached2503ticks. The first warmup hold was then rejected by the original Python working-range gate. The literal.042/.044 is0x1.e8ba2e8ba2e8dp-1 while the original(.044-.002)/.044 is0x1.e8ba2e8ba2e8bp-1. No threshold was wrong or relaxed; the technical input used a different floating expression. Gripper task motion and the deliberate invalid packet were never reached. All owned children exited0 and both leases closed. G60 was not created or started under the first-failure rule. This counts **1 new native technical request/2503actualticks/0faultinjections**, neither a policy failure nor a native STOP pass.

The new read-only outer observer produced2503complete pre/post pairs. The original inner STEP_BEFORE and STEP_AFTER each have2503contiguous matching tokens, and the driver journal has2503packets. All agree on the actual integrations; no command or model simulation substitutes for that counter. The pinned native signalHandler was actually observed at time0; the registered post5703state was not reached, so full post-initialization STOP disposition remains incomplete.

The repair now imports the original WORKING_OPEN/MECHANICAL_TRAVEL constants for hold and all20normal H40 grids. CPU preflight reproduces the old rejection and checks every fullH40 and first seam against the original endpoint/rate contract. No clipping, tolerance widening or new working margin. The separately named R2 driver also checks both fingers before command acceptance or either motor write; read-only instrumentation had revealed R1 could update left ctrl before detecting a right-speed fault. R2 passes16fault/repaired-input checks, exact normal-path comparisons and24exact-chain read-only CPU scenarios. These stay isolated engineering proposals, not a G60-capacity or native STOP qualification.

The original panel is closed, with no retry or old G60 slot reuse. GQ_STOP_TECHNICAL_SUCCESSOR_REGISTRY.json registers new ending02IDs, proposed2starts/12408ticks total with the same motion/fault/physical guards and first-pass-before-second rule. Prior2503ticks remain separately charged. A new allocation request is pending; no successor physical work, original24capacity panel, other fault panel or Governor native test has been dispatched. The active grant is not described as still missing for the already executed first panel.

## Separate causal Governor CPU prototype

The prototype accepts only raw40x10 action, the real previous consumed command, two causal internal driver references and a fixed40/60mm/s contract. It has no task phase, object/Teacher/desired closure, task timing or image access. It keeps every EEF/rotation field bitwise unchanged and raw predictions immutable. It emits a bounded jaw reference **before a final fullH40/first-seam evaluator**; it is not post-gate clipping or a claim that the original raw dense prediction was legal.

Each emitted50ms target lies in the intersection of the working stroke, preceding external-command rate interval and both internal-reference25x2ms reachable intervals. Empty intervals, nonfinite/wrong shape/out-of-range raw input or reference state are rejected. The ideal internal reference update is checked at25steps of2ms. This checks the source reference law, **not actual finger dynamics or contact safety**. Feasible identity, prefix causality, jump limiting and five invalid/infeasible cases pass CPU checks.

Old archives do not directly record internal slew state. Two explicitly synthetic hypotheses are evaluated: both internal references equal the previous consumed command, or1mm asymmetric internal references around it. Neither is called recovered state, and measured finger aperture is not substituted for internal reference. Results below use the equal-command hypothesis. Actual native deployment remains unadmitted.

All four sets of sealed24raw outputs were read and SHA checked. Two speeds and two hypotheses give384generated references; **every one was re-scored through the actual original evaluator**, including all non-jaw channels/fullH40preview and first seam. Non-jaw evaluator fields match exactly. No new model forward, optimizer update, native start or integration was used by this work.

| Model | Raw original G40 legal /24 | G40 generated counterfactual /24 | G60 generated counterfactual /24 | Raw CLOSE endpoint MAE | G40 generated CLOSE MAE | G60 generated CLOSE MAE |
| --- | --- | --- | --- | --- | --- | --- |
| Original SLA250 | 18 | 24 | 24 | 5.917mm | 6.174mm | 5.917mm |
| F4 Control250 | 17 | 24 | 24 | 5.956mm | 6.218mm | 5.956mm |
| F4 Treatment250 | 15 | 22 | 22 | 7.316mm | 7.316mm | 7.316mm |
| Protected R4 | 20 | 24 | 24 | 1.755mm | 1.755mm | 1.755mm |

Endpoint MAE uses the same six CLOSE observations and physically correct command-width-minus-measured-width changes versus the Teacher endpoint. It is not grasp success. Under G40, maximum full-horizon jaw distortion is12.461mm original,12.362mm Control,5.322mm Treatment and1.071mm R4. Treatment's two non-jaw acceleration failures stay rejected at both speeds. No original40 result is overwritten or used to extend F4.

These results establish a bounded-reference-generation mechanism under synthetic internal references; they **do not establish acceptable distortion or task intent**. No threshold was selected after these outputs to declare native admission. For original DIAG06, raw P10 opens+0.716mm while Teacher closes14.918mm; G40 generated still opens+0.716mm. Original DIAG11 closes3.368mm versus Teacher17.010mm; G40 generation reduces that to2.758mm. The Governor can satisfy a speed constraint while preserving the wrong intent or delaying insufficient closure. It cannot invent the missing close/hold decision.

No first frozen target requires more than400ms in the scalar reachability lower-bound calculation, but a single archived H40 does not establish actual replan latency, object-relative timing, target starvation, reversal behavior across chunks or actual execution synchronization. Direct causal internal references, actual STOP/physical qualification, preregistered distortion/progress acceptance, native role allocation and cold provider qualification remain necessary. A legal-looking generated curve is not an A_FAST or A_GATE pass.

## Next execution decision

1. Complete only an explicitly reallocated STOP technical successor after repaired-entry CPU checks/fresh leases; retain old1/2503negative. G60 remains unqualified.
2. Register achievable contact/setup and numeric physical thresholds before the24capacity panel. The archived known approach needs28–31seconds; do not hide setup in a5-second test or teleport state.
3. Continue Governor observation/causal-state/interface preparation on CPU. Native use is a new explicit system variant, not original G40/G60raw or neural improvement.
4. F5 remains conditional. The current six-window closure-progress evidence supports designing a single-factor progress intervention if the qualified execution interface still cannot recover intent; it does not authorize training or reuse of the F4reserve. No new GPU job is submitted simply because H200 is idle.

Machine evidence: GQ_STOP_NATIVE02_TERMINAL_ACTUAL.json, GQ_STOP_WAVEFORM_R2_CPU_ACTUAL.json, GQ_STOP_LATCH_R2_CPU_ACTUAL.json, GQ_STEP_OBSERVER_CPU_ACTUAL.json, GQ_GOVERNOR_CPU_ACTUAL.json and GQ_GOVERNOR_ORIGINAL_EVALUATOR_ACTUAL.json. Private raw vendor/model assets, state journals and generated arrays remain on Corelab.
