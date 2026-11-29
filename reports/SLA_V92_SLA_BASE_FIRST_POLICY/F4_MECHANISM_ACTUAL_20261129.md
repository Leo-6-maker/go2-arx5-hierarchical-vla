# Actual failure mechanisms after the sealed250 endpoint

V9.2 `3af4c69f74f1e907bc520fc32655918d72cfdd48`, execution PR #531. All results below are read-only model/CPU diagnostics, not new training or native task success. Official SLA-base remains the only new parent; R4 is protected comparison. Original geometry/G740mm/s, WBC/L1 and all old failures remain.

## Padding is not the dominant CLOSE gradient in this measured batch

Core wave01 was terminated by systemd-oomd after1 complete gradient and1 started-without-completion call. It was not retried under the same identity, no limits were disabled and its negative remains. Hopper's necessary training-gradient job **740303.hopper-m-02** completed F/Exit0:20/20 registered forward/backward calls,120 repeated sample visits,0 optimizer updates, frozen bytes unchanged. Conservative start-to-obit426s; PBS reported7m03s wall,5m32s CPU and38065024KiB peak host memory. No training endpoint was created.

For each phase, use six original bank250 slots with their locked row/noise/tau/augmentation/dropout identity. The original all32 FM objective is decomposed into P10/suffix x effective7/padded25, preserving the original per-sample supported-time and32-channel denominator. Losses add to within1.03e-9; the gradient sum relative L2 discrepancy is0.32–0.45%, recorded as ordinary numerical diagnostics rather than an elementwise-equality gate.

| Phase | P10 effective7 share of FM loss | Suffix effective7 share | All padded25 share | Padded/effective gradient norm | Effective/padded gradient cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Approach/descend | 4.60% | 95.05% | 0.35% | 3.83% | 0.0049 |
| CLOSE | **9.91%** | **89.21%** | **0.88%** | **6.04%** | 0.0137 |
| LIFT | 5.95% | 92.95% | 1.11% | 2.27% | -0.0573 |
| HOLD | 28.67% | 66.10% | 5.22% | 19.38% | 0.0380 |

In CLOSE, normalized gripper-channel MSE is0.126317 and accounts for about41.49% of total all32 FM error. These are one fixed six-row batch per phase at250, not an audit of every training step. They do not support making removal of padded channels the primary repair for this observed closure failure. The small negative LIFT cosine does not establish a major overall gradient-conflict cause. Low prefix loss share alone is not proof that prefix weighting will fix generated trajectories.

## Previous command matters physically, but is not a demonstrated CLOSE cause

All1419 existing query contexts were recovered from20 hash-bound original episodes. No RGB decode, action-label rewrite or second inverse transport. The actual preceding50ms command was validated per row. More-than2mm command/measured aperture differences occur in all180 LIFT and40 HOLD rows, but **0/60 CLOSE**. CLOSE absolute difference median0.04969mm, p95 0.40296mm; maximum0.96823mm. There were no retained-state-token aliases spanning more than2mm of command aperture; RGB was not compared, so this is not full-observation identifiability evidence.

The current network receives state/RGB/instruction/noise; previous reference is used for validation and external G7, not its neural argument list. The inventory confirms an interface distinction. It does not show that adding this scalar would resolve DIAG08's internal overspeed or DIAG11's about8mm first-command mismatch. Existing CLOSE/LIFT teacher width labels remain below40mm/s, maximum37.43755mm/s, using the actual preceding command. Observed model closure failures are not explained by illegal width labels in those fixed windows.

## Highest matrix precision did not rescue the two closure cases

Actual training uses matrix precision highest; deployment's actual JAX0.5.3 precision/cache defaults were both null. The eight-call registered probe held model250, two actor packets, actual noise, processor, masks, codec and previous command fixed. It compared default/highest in two fresh processes each. All8 calls completed and the service closed cleanly. Both precision settings repeated exactly across their two processes for both packets (normalized and decoded max difference0).

| New diagnostic | DIAG08 maximum width speed | DIAG11 maximum width speed |
| --- | ---: | ---: |
| Default, each cold process | 39.3163mm/s, legal | 165.1368mm/s, rejected |
| Highest, each cold process | 40.0855mm/s, rejected | 169.4320mm/s, rejected |

Highest did not rescue either case. The older sealed24 result remains unchanged: DIAG08 previously40.2278mm/s and DIAG11 previously167.1911mm/s. New default's DIAG08 pass does not replace its old rejection. This exposes some between-run numeric variation near the hard boundary, while this new paired cold cohort itself repeated exactly. It does not explain or close the earlier initial-base cross-process negative, prove a compiler cause, or qualify full candidate deployment. Keep the original provider/math contract for any matched training comparison; do not select the precision that makes one case pass.

## One prospective objective, still requiring real qualification

The remaining supported problem is inaccurate **generated physical closure trajectories**, including seam and interior deltas, rather than padded-channel dominance or a demonstrated lack of previous-command information at CLOSE. Prepare a single additional physical command-delta matching term using the existing D5 implementation: mean square of predicted-minus-teacher50ms width increments, divided by2mm. It operates on differentiable10-step generatedH40; the original FM32 remains. Width MSE and G7 can be logged but are not extra weighted terms. This is a prospective matched intervention, not a proven cause or claimed fix.

CPU candidate preparation passed on real labels: four full40-supported rows per original FM64 batch (CLOSE F1/F2, LIFT F1/F2), independent existing slot stream4 for auxiliary noise, original selected FM observation/augmentation/dropout, no privileged actor input. It derived only a sidecar from existing data. An analytical1mm single-point perturbation produces delta loss0.0125 and gradient25 per metre; identical real label trajectories give0. The shared previous width cancels algebraically in matching predicted/teacher deltas: this term does **not** add command feedback to the actor. Unsupported label suffixes are not admitted.

Actual cached-sampler equivalence, full neural auxiliary gradients, finite combined updates and cold recovery are **NOT_RUN** at this snapshot. The CPU data proof was produced with the earlier prospective sampler-context source; only its data/unit path was exercised. The selected prospective auxiliary uses deployment-default matrix precision while leaving FM-highest unchanged; real qualification must bind its final source. No candidate coefficient/course is admitted merely by this CPU proof. Any paired F4 training must be preregistered, start both arms from official SLA-base with new Adam/EMA, keep the same bank/exposure/optimizer/runtime, fit the original<=1000 reserve and pass qualification first. No formal500 or new native request has been submitted.

Actual totals after these diagnostics:250 formal updates,12 engineering updates;90 sampler inferences,21 completed FM forward/backward diagnostic calls plus1 earlier started-without-completion. Conservatively charge112 attempts to the fixed-offline1800 allowance (111 confirmed completions); report types separately, not112 sampler calls. Teacher6 complete successes/141968ticks unchanged; student/R4 native0. Hopper and Core diagnostic processes are terminal. Preserve all negative and near-threshold records.

See machine receipts `F4_FM_COMPONENTS_R2_ACTUAL.json`, `F4_FM_COMPONENTS_R2_TERMINAL_ACTUAL.json`, `F4_FM_COMPONENTS_CORE_OOM_ACTUAL.json`, `F4_PREVIOUS_COMMAND_INVENTORY_ACTUAL.json`, `F3_PRECISION8_ACTUAL.json`, and `F4_PHYSICAL_DELTA_CANDIDATE_CPU_ACTUAL.json`.
