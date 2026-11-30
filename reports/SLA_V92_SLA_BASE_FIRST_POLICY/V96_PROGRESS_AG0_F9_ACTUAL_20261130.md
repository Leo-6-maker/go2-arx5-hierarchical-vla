# V9.6 actual progress: two safe TRAIN successes, AG0 negative safety result, F9 CPU support

Snapshot: 2026-11-30 22:52:28 SGT. This is an intermediate receipt, not final sampling or independent policy evaluation.

## Authority and actual execution

The active user-approved goal pins V9.6 at `1b8072ae8484c16a6801aa449219ae0056f784f8`. The previous V9.5 blocked state has been superseded by that explicit grant, not by a plan document alone. The same PR531 owner, durable registration, WorldLock and neural lock are used. The 16 fixed cards reuse only the approved 7 R4 and 9 SE unused slots; DATA03/14/18 and their F2-G00 scene remain quarantined.

The first cold entry loaded its model but its native subprocess failed on a missing shared Python dependency before any World was created. Independent reconciliation establishes 0 World starts, 0 neural requests and 0 physics ticks; the original failed supervisor receipt remains intact. The 15.446052 seconds of model/noise GPU time are charged once. Exact native-subprocess preflight passed all16 cards after fixing only that environment. ENTRY01/CODE_RUNTIME01 remain unchanged.

The replacement finite unit `wm02-V96-F7B-DATA16-02.service`, InvocationID `92cb87523afe4d8ba72088a79f9dbbcc`, is running from immutable CODE_RUNTIME02. It uses the same frozen Control250+F7-B250 behavior and native executor. This is target-trained F7-B diagnostic behavior, not official zero-target-training SLA-PT. No optimizer runs.

| Fixed card | Scene | Result | Native tick | Queries | Lift | Longest grasp/lift hold | Directional base motion |
|---|---|---|---:|---:|---:|---:|---:|
| DATA01 | F1-G03 | TASK_SUCCESS | 30,703 | 100 | 22.609 mm | 1.076 s | 91.153 mm |
| DATA02 | F1-G02 | TASK_SUCCESS | 28,203 | 90 | 24.736 mm | 1.140 s | 93.649 mm |

Both have correct target grasp, zero unsafe states and missing native intervals, no wrong-object grasp, clean shutdown, and passing actual ACK/trace integrity. Their 58,906 ticks and190 combined queries are real consumption, not Teacher replay. They are TRAIN diagnostic samples and do not pass A_FAST/A_GATE or establish a success rate.

The original first-two qualification now permits the registered F2-G02 pilot next. The queue remains sequential and conditional. Any illegal contact, hard STOP, unknown result or incomplete shutdown pauses every remaining card; no stopped World is resumed. Success on F1 does not certify the F2 trajectory or release G00. Heldout class/capacity gates remain required before all-TRAIN S2.

Machine receipts: `V96_ENTRY02_LAUNCH_ACTUAL.json`, `V96_PROGRESS_01_ACTUAL.json`, plus the previous V96 grant, roster, risk review and zero-World reconciliation.

## AG0: current deployable-input heuristic is not a safety monitor

The numerical configuration was sealed before ENTRY02's native launch. A separate CPU-only reader uses current real RGB/state, the previous actually consumed jaw command and native timestamp, and the already generated raw H40. Future physical samples, final score, Teacher phase and object truth enter only the separate evaluator, after every shadow output has been generated. Raw suffix intent is never represented as consumed action. There is no control writer or new neural pass.

On the old5 episodes/329 queries:

- Outputs:315 CONTINUE,7 ABORT_CANDIDATE,7 REQUEST_REOBSERVE.
- Both known unsafe episodes were missed by ABORT_CANDIDATE. At the registered next500tick horizon: TP0, FP7, TN318, FN4. The7 abort candidates occurred in the3 successful episodes. A false alert here means no recorded STOP in the next1s, not proof a counterfactual abort would be unnecessary.
- The persistent jaw-gap grasp proxy has TP28, FP0, TN294, FN7 at the available query timestamps. It estimates GRASP4/LIFT24/APPROACH_OR_CLOSE301 and no HOLD. Terminal next RGB is absent and is not fabricated.
- The F7-B unsafe case produced5 reobserve suggestions, but that does not prove collision prevention. Seven other reobserve/abort outputs do not authorize an intervention.

This tiny, known-mechanism retrospective cohort is not independent validation. Rules are not tuned against the new results. AG0 remains shadow only; it neither replaces native protection nor clears G00 or qualifies AG1. CPU fixtures check causal history, native rather than walltime staleness, repeated suffix detection and uncertain color visibility. See `V96_AG0_OLD5_ACTUAL.json` and the presealed config. Extra model/optimizer/physics count:0/0/0.

The fixed last available query of each old episode is shown below, using only its original body/wrist RGB256. Outcome captions are evaluation-only; these are not fabricated terminal post-images. In the two unsafe examples, the blue target is outside the central wrist region used by the current heuristic. This helps explain the miss, but does not establish a replacement risk detector.

![Five old episodes, last real body and wrist observations](V96_AG0_LAST_QUERY_OLD5.png)

Image custody: `V96_AG0_LAST_QUERY_OLD5_ACTUAL.json`. No new camera rendering or model inference.

## F9-M: real same-state full-action support, without a training or native grant

The CPU candidate keeps the frozen2336-dimensional feature/base cache. It composes rotation as `R_base @ Exp(local_residual)` using the repository's **row-based** EEF10 rotation convention, translates in the base waypoint's local frame, and adds a smooth bounded jaw residual. Candidate residual amplitudes are20mm/5deg/10mm; these are feasibility parameters, not new physical safety thresholds or an execution contract. There is no target projection, gate bypass or post-gate clipping. Zero residual returns the raw base bits, including an illegal base that the unchanged downstream gate must still reject.

The first CPU prototype had the wrong rotation row/column convention and stopped on its inverse assertion. It produced no accepted labels or model/physics effects; its source and failure receipt are retained. The second comparison incorrectly compared transported interval-start labels with nominal Teacher intent; only20/360 matched that inappropriate test. That negative comparison is also retained. The corrected third reader uses the existing R4 interval-start/reference transport and checks the actual original installed commands and wire ACKs, without repeating the full98/8245 admission.

All360 same-observation windows now reproduce the original supported commands: maximum position2.017e-9m, SO3 3.983e-9rad and jaw4.000e-6m, within the original label replay tolerances. No tolerance was widened. Every cached packet state and transform matches its original Teacher query; the existing source hashes, split and mask remain unchanged.

| Original role | Windows | Supported points | Candidate-representable points | All10 P10 points representable |
|---|---:|---:|---:|---:|
| Original head train | 282 | 10,550 | 10,334 | 279/282 |
| Original other/evaluation | 78 | 2,680 | 2,567 | 75/78 |

Position/rotation candidate-bound violations:0. Jaw violations:216+113=329 points. Unsupported points are excluded explicitly, never clipped into labels. This is finite residual representability only, not full original compiler/native qualification, task improvement, or permission to choose a new jaw bound based on evaluation outcomes.

The actual base pose is absent from the old F6 actor packets, although existing Teacher audit records contain it. A future deployment feature requires a proper nonprivileged reader; object truth from that record must not be copied into Actor input. There are **0 new Teacher corrections at student-visited states**. Existing Teacher success is not natural student success and cannot be relabeled as an autonomous return. Future matched frozen/zero-residual/full-action-BC/jaw-only roles are prepared conceptually; none has a new formal or native allocation. See `V96_F9_CPU03_ACTUAL.json` and both preserved earlier CPU receipts. Extra model/optimizer/physics count:0/0/0.

Further CPU diagnostics preserve the same candidate bounds. On the original282 TRAIN windows, the P10 position residual has median0.442mm, p95 1.813mm and maximum4.540mm; SO3 maximum0.598deg. The corresponding jaw residual reaches17.048mm, and suffix jaw residual reaches36.143mm. These are Teacher-state approximation errors, not student-visited correction coverage or evidence that fitting these small residuals will prevent closed-loop collision. See `V96_F9_RESIDUAL_STATISTICS_01.json`; original other78 rows are reported separately and not used to change bounds.

The mathematical CPU action map has all7 nonzero local directions at zero residual in both identity and tilted frames. Finite-difference Jacobian rank7, maximum absolute errors1.053e-11 and3.620e-11. This catches a dead action-map direction, but is not real neural/autodiff/optimizer qualification. A future JAX implementation still needs its own finite gradient and restore checks. See `V96_F9_ZERO_JACOBIAN_CPU_ACTUAL.json`.

`V96_F9_CPU_DESIGN_CONTRACT.json` fixes a proposed2336→256→256→280 external head (736,024 parameters), row-based SE(3), zero final output and same-data full-action/jaw-only comparisons. It is preparation only: no network apply, formal allocation, new physical role or extra control factor has been introduced.

## Next legal work

Continue the finite natural sequence under its original stop and phase conditions. Seal new real observations, exact feature archives and complete consumed P10s after closure; missing terminal RGB and partial/unconfirmed intervals remain missing. Reconcile all old/new GPU seconds without double-counting the noise bank. Value fitting still requires actual6+6 TRAIN/2+2 whole-scene-heldout support plus the original crossfit/value gates; Actor admission additionally needs original compile_link equivalence, inverse/support and CLOSE advantage coverage. The two new successes alone do not satisfy them.

Formal training remains2500/7000; fixed accounting remains2364 START/2362 COMPLETE of5700, preserving the historical unknown and prevalidation records. The authorized original value/RECAP roles remain conditional. No new F9 formal training, actual Agent control, multisource training, new Teacher correction, bottom-controller optimization or physics scope has been started.
