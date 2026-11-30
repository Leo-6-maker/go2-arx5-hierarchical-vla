# F7-A250: bounded references qualified, manipulation intent gate failed

## Actual execution

The V9.4 bundled user allocation governs resources; F7 retains the fixed V9.3 science contract `00e59ac565d75b79f5e74899619540e61a30ee5f`. PR531 and its existing owner/admission/Journal remain the only training dispatcher. No WBC, MPC, L1, PD, driver, G40, or physical safety changes were made.

Hopper **742151.hopper-m-02** finished F/Exit0 on one H200, four CPUs, 16GB request, 30-minute reservation. Four real engineering updates passed full state restoration and the identical next update (loss difference zero; next-state fingerprint exact). Formal training then started a fresh zero-output 320,808-parameter head and fresh Adam, completed 250 updates/16,000 head examples, and sealed 0/25/50/100/250. Frozen Control model arrays and its optimizer were not loaded into the head optimizer. The head training loop took 11.23s; PBS used 48s. These are cached small-head timings, not full SLA training throughput.

All 22 state/provenance members (19,426,673 bytes) were transferred to Corelab and verified by SHA256. Core independently restored the full states and completed the prelocked **156/156 head predictions** at 100/250. Outputs were saved before scoring. The deterministic zero decoder uses no network calls. The two ordinary-SLA cold end-to-end processes (eight requests, at most 24 components) are a separate in-progress qualification; their results are not assumed here.

## Locked 250-step comparison

P10 teacher command-width absolute error, mm; same cached observations, noise, actual previous command and masks:

| Panel/group | Raw Control | Zero bounded decoder | F7-A250 |
|---|---:|---:|---:|
| Fixed CLOSE (6) | 5.97518 | 6.25355 | **2.64864** |
| Extra CLOSE (6) | 2.68221 | 2.84711 | **4.12746** |
| Head holdout CLOSE (8) | 4.08518 | 4.01573 | **2.39950** |
| Fixed LIFT (6) | 0.00047 | 0.00047 | 0.24726 |
| Extra LIFT (6) | 0.07101 | 0.07101 | 0.40011 |
| Head holdout LIFT (8) | 0.00010 | 0.00010 | 0.08225 |

All 78 learned outputs at both endpoints satisfy the original working stroke and G40 full-H40/first-seam command bound; the original 48 packets also pass the original geometry/jaw evaluator. Nonjaw channels are bitwise identical to each request's cached base. This establishes a bounded interface, not successful grasp behavior.

At 250, fixed CLOSE improves 55.67% and head-holdout CLOSE improves, but extra CLOSE degrades 53.88%; six CLOSE windows make zero P10 closure despite a teacher closure of 3.157mm. LIFT/HOLD teacher-width nonworsening fails. At 100, the fixed and extra CLOSE improvement gates also fail. **Neither endpoint passes all original necessary tests; neither is admitted to native student tasks.** No criterion was relaxed, and these TRAIN mechanism/head-holdout windows are not independent system tests.

## Conditional F7-B decision made before B outputs

The bounded decoder and its gradients are technically viable, but CLOSE magnitude/direction and LIFT/HOLD errors remain. Across the 360 cached windows, the actual prior command differs from measured mechanical width by mean **16.552mm in LIFT** and **17.078mm in HOLD**; all 196 such windows differ by more than 0.1mm. A's reserved Actor input slot is neutral zero, although the decoder already uses the actual prior command. These are distinct quantities during contact. This supports testing the information hypothesis; it does not establish that missing command state caused A's failures.

The already approved conditional B allocation is activated by the sealed `F7_A_DECISION_BEFORE_B_ACTUAL.json`. B changes only the Actor's last feature to `(previous_actual_command_width_m-.022)/.020`. It retains the same frozen Control, 360-cache/282-train split, 250 exact F6 actual sample batches, architecture, decoder, masks, Huber loss, LR, Adam and seed. B starts a fresh zero-output head and new Adam, not A parameters. Its separate job must first pass the same four real engineering updates/full recovery. Formal250/offline180 come from the last original A_FAST250; there is no continuation beyond B250.

## Accounting and remaining work

After A: new formal **1750**, new engineering **44** plus historical26. Fixed offline **1563 attempts/1562 complete** before the in-progress 24-component cold qualification; the old missing completion remains. No new physics, Teacher/Student native starts, or experience/value optimizer updates occurred. Existing GQ remains six starts/33,518 ticks.

The expired project login prevented an initial submit before creating a job or update; login was restored under the user's existing authorization. One Core evaluation invocation missed an import path before any output directory/model call, and one metadata report JSON serialization failed before writing a receipt. Both were repaired without consuming or repeating scientific calls. No failure or old output was deleted.

D8 outcome-blind roster/exposure preparation and REC0 terminal/reward/transition work can proceed on Core CPU. Experience collection still requires a qualified upper policy, exact native role and real safety admission. Value training additionally requires the registered autonomous success/failure and heldout episode support. Neither is bypassed by legal reference output. A_GATE and the first usable autonomous mobile skill remain unachieved; multi-source training and lower-controller research remain locked.
