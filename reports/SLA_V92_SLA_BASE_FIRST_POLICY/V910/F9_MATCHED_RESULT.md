# V9.10 / F9 matched result — scientific negative

2026-12-01 SGT. Governing plan `c74b489d9057ae519a71d0b4231a2fd3b0894cbc`; execution remains PR #531. This is target-domain adaptation, not zero-target-domain transfer.

## Actual learning and independent restoration

Three fresh collection episodes passed the original native/data reader: F1-G03 TRAIN 21 genuine P10s, F2-G02 TRAIN 21, F2-G01 CORRECTION_HELDOUT 12. All 540 new executed points have original residual support. No Teacher continuation or unexecuted suffix entered fitting. The old 360 rows, 282 TRAIN and protected 78 retain their roles. The combined reader has 414 rows; each step samples the original 48 old TRAIN plus 16 new genuine TRAIN, with identical J/M visits.

PBS **743887.hopper-m-02**, H200, F/Exit0: J2/M2 engineering updates with full cold restoration, then fresh J250/M250. Both use 736,024 new head parameters, the same initialization, data, random quantities, masks, optimizer and loss. Only J disables motion. Control/SLA weights and their Adam were not loaded into training. All 504 updates completed and were finite; 32,000 formal sample visits = 24,000 old + 8,000 new. Each arm sealed 0/100/250 full head/Adam states. PBS wall time was 109 s; J formal250 took 14.696 s. Neither number includes all upstream data production or establishes task performance.

Core verified all 32 transferred member hashes and independently restored 0/100/250. The locked 78 old plus 12 correction-heldout rows were evaluated at 100/250 for both arms: **360 START / 360 COMPLETE**. Evaluation uses all original valid P10 points, including points outside the common fitting mask.

| Endpoint | Heldout position RMS, mm | Heldout jaw MAE, mm | Stroke-valid /90 | Raw G40 speed pass /90 | Original raw full-H40 pass /48 |
|---|---:|---:|---:|---:|---:|
| J100 | 1.133154 | 0.085949 | 11 | 0 | 0 |
| M100 | 1.128810 | 0.104457 | 9 | 1 | 0 |
| J250 | 1.133154 | 0.093531 | 13 | 5 | 3 |
| M250 | 1.035191 | 0.186665 | 20 | 13 | 0 |

Position RMS is `sqrt(mean(||p_prediction-p_executed_Teacher_interval_start||²))`, not axiswise RMS. M250 improves 8.645%, below the fixed 25% requirement. The original F1 raw joint-envelope pass vector also regresses. That envelope includes jaw validity; its legacy JSON field `F1_necessary_motion_regression_ids` must **not** be interpreted as pure motion or physical tracking regression: J's first nine raw channels are unchanged. F1 CLOSE direction on the old applicable windows is retained. These are correlated windows from one training seed and one correction-heldout episode, not independent task trials.

## Actual original-L1 CPU checks and partition diagnosis

Real native interpreter, original L1, exact two past consumed ACK intervals, no A2, no integration:

| Endpoint | Correction-heldout /12 | Four prior G02 TRAIN anchors /4 |
|---|---:|---:|
| J100 | 0 | 1 |
| J250 | 2 | 0 |
| M100 | 0 | 0 |
| M250 | 0 | 0 |

M250 has 15/16 original finite/workspace proposal rejections and one original full EEF continuity/acceleration exhaustion. G02 inputs reuse the four previously fixed V9.9 anchors and saved Control/prefix features; only the allocated 16 head calls were added. Padded normalized channels for D9 CPU checks were not retained in the feature cache: the exact active seven channels were recovered from frozen features and unused padding was identified explicitly. This check is not a new end-to-end GPU/native qualification.

Reusing predictions without new head calls gives:

| Same-input counterfactual | Heldout L1 pass /12 | G02 L1 pass /4 |
|---|---:|---:|
| M250 motion + frozen F7-B jaw | 8 | 1 |
| Control motion + M250 jaw | 1 | 0 |
| Frozen F7-B | 12 | 4 |

Thus learned jaw output breaks much of the previously executable function, while learned motion introduces additional refusals. Fixing jaw alone does not restore all cases. Frozen F7-B's 54 new-correction baseline calls give zero P10 jaw MAE on these **PREGRASP/open-jaw** labels; this does not establish closure, lifting or recovery ability.

**Decision: SCIENTIFIC_NEGATIVE.** M250 is not promoted. Four natural cards, A_FAST and A_GATE remain NOT_STARTED. No new end-to-end forward or physical task is spent to bypass failed necessary gates. The pose-only Oracle probes remain unexecuted geometric diagnostics; rejected references do not acquire a safety certificate.

## Accounting and deviations

The F9 fixed role uses 541 START / 540 COMPLETE so far: 108 frozen cache, 2 qualification zero probes, 360 paired predictions, 54 F7-B baselines, 16 G02 predictions, and one technical evaluation invocation. It remains within 900; the original two missing completions are retained. Formal cumulative is 3,000/7,500, not a reset.

The first head evaluation completed its computation but failed an assertion before saving/COMPLETE: the old CPU decoder redundantly normalized disabled J motion by at most 2.22e-16. A new evaluation identity copies the original nine disabled channels exactly; weights/Adam/training are unchanged. The old START and missing output remain recorded and charged. A later scoring-only exit on an out-of-stroke prediction was repaired without regenerating predictions. Zero-effect dependency/path and prelaunch metadata failures are retained separately.

The original 78-row baseline metrics existed and were sealed before V9.10 training. However, the V9.10-specific index was written after PBS acceptance/training, rather than before as requested. This indexing timing deviation is explicit; no baseline values, thresholds or evaluation inputs were selected from trained outputs. The independent 25% primary gate fails regardless of the retention-index interpretation. A strict fully preregistered-retention claim is not made.

Evidence: [formal endpoint](F9_FORMAL_TERMINAL_ACTUAL.json), [paired scores](F9_MATCHED_ACTUAL.json), [original L1 checks](F9_NATIVE_CPU_SHADOW_ACTUAL.json), [partitions](F9_PARTITION_COUNTERFACTUAL_ACTUAL.json), [baseline/G02 calls](F9_BASELINE_AND_G02_ACTUAL.json), [technical invocation](F9_EVALUATION_TECHNICAL_FAILURE_ACTUAL.json), [data admission](DATA_ADMISSION_ACTUAL.json).
