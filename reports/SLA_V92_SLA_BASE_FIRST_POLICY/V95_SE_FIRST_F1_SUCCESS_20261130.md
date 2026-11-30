# First F7-B natural TRAIN mobile HOLD success

The first included qualification card `V95_F7B_SE_R2_01` produced a real natural task success under the explicitly approved V9.5 TRAIN-only Safe Exploration role. This is an already-seen TRAIN scene, not an independent evaluation or A_FAST/A_GATE pass. The original F7-B offline negative result and publication gates remain unchanged.

## Actual episode

| Evidence | Actual value |
|---|---:|
| Task / scene |blue mobile HOLD / CHV1-TRAIN-F1-G02|
| Fixed policy seed |531950000|
| Native integrations, including initialization |26,703 ticks|
| Actual model combinations |84|
| Base/prefix/head component calls |252 completed|
| Real task atoms |840 ×25ticks|
| Directional base motion |108.898mm|
| Maximum blue-object lift |25.141mm|
| Continuous grasp/lift hold |1.144s|
| Wrong-object grasp/contact |false/false|
| Missing native intervals / unsafe states |0/0|
| Physical STOP / mobile safety STOP |none/none|
| Technical failure |false|
| Clean shutdown / case lease |true/CLOSED|

The original native trace readout passed with no dropped/missing/mixed-version records. All840 task atoms have exact solver-target, arm-request and base-command receipts. The original fixed contact, motion, H40/P10, G40,50ms/2ms and whole-step STOP protections were unchanged. Actual controller-selected policy identity remains the original unexported/derived observation, not a newly claimed direct internal-controller qualification.

The composed actor is **frozen Control250 + frozen F7-B250 head + original F7 decoder**, with causal previous consumed command. It is not the original official frozen SLA-PT zero-target-training checkpoint. Both RGB streams/state come from real MuJoCo execution; task/object truth and Teacher phase are absent from model inputs. Each query's actual CUDA noise and combined component identity are checked by the original IPC pool. The same-request first nine EEF channels remain identical to the frozen Control output.

## Interpretation and denominator

This is evidence that the previously offline-negative F7-B can complete a real autonomous mobile HOLD on this particular TRAIN condition. It does not establish a new success rate, unseen-scene generalization, a head-vs-zero causal improvement, or release qualification. No matched native raw-Control/zero-head arm was added. No threshold, model parameter or decoder was altered in response to this result.

At this snapshot, the first card is terminal and the second fixed F2 qualification card is genuinely running after the first safe-consumption qualification passed. **Two starts are in the first-two stage, one terminal result; second outcome pending.** Both starts count within the approved twelve. Remaining10 are not dispatched by the qualification runner. Any actual hardSTOP/unsafe/unknown state blocks the remainder. Success is not required for TRAIN-only qualification, but safe nonzero consumption and actual integrity evidence are.

The value data gate is still unmet. Existing R4 TRAIN2success/1failure plus this F7 success do not satisfy6+6TRAIN/2+2heldout; no value or RECAP optimizer has run. Even completion of the currently sealed6TRAIN+6heldout SE cohort can provide at most9TRAIN episodes together with the three R4 episodes. The capacity shortfall is reported before outcomes, not repaired by relabeling Teacher/DEV or inventing unstarted episodes.

Current first-two worker does not persist frozen neural prefix intermediates. Real RGB/state/consumption and final actions are retained; no missing prefix feature is claimed cached. A future cold-boundary archive-only change is CPU prepared to preserve already-computed arrays without new neural calls, and is **not hotpatched into this running stage**.

[Full native result](V95_SE_FIRST_F1_RESULT_ACTUAL.json) · [actual safe-consumption qualification](V95_SE_FIRST_F1_QUALIFICATION_ACTUAL.json) · [actual service dispatch](V95_SE_QUAL2_LAUNCH_ACTUAL.json) · [fixed two-card contract](V95_SE_FIRST_TWO_EXECUTION_REGISTRY.json) · [value support upper-bound audit](V95_VALUE_SUPPORT_CAPACITY_ACTUAL.json).
