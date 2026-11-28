# Actual Frozen Expert250: partial retention, two new raw-illegal states

The real trained Frozen Expert250 endpoint completed74 original-decoder predictions over the immutable37 TRAIN states. Two repeats use identical original CUDA noise and are deterministic; they are not74 independent samples. All222 original R4/Dense/L2SP outputs are reused without rerunning the baselines. This is a new trained endpoint, not the earlier parameter-reset hybrid. No physics or optimizer was invoked by this evaluation.

| Measure | R4 | Actual FE250 | Fixed gate |
|---|---:|---:|---|
| Raw-illegal conditions |5/37|7/37|No new illegal on original legal32: **FAIL**,2 new |
| Safe grasp Query72 first seam / fullH40 max |26.319 /36.856 mm/s|55.102 /55.102 mm/s|40 mm/s: **FAIL** |
| R3 Teacher OPEN first seam / fullH40 max |19.895 /34.959 mm/s|50.441 /50.441 mm/s|40 mm/s: **FAIL** |
| Query84 P10 up request |3.8803 mm|3.8279 mm|Positive and≥95% R4: PASS |
| Four labelled LIFT requests |3.2122,2.2823,3.3577,2.9157 mm|3.1582,2.2314,3.3398,2.8688 mm|Every row≥90% R4: PASS |
| Mean Teacher30 XYZ RMS |0.70357 mm|0.72167 mm (+2.57%)|≤1.05×R4: PASS |
| Mean Teacher30 jaw MAE |0.59441 mm|0.62957 mm (+5.92%)|≤max(1.05×R4,R4+0.05 mm): PASS |
| Mean Teacher30 SO3 error |0.047586°|0.048143°|≤max(1.05×R4,R4+0.005°): PASS |

All phase XYZ means also pass the pre-registered thresholds. These mean-error passes do not compensate for the two new safety violations. The five original R4 illegal members all remain. New members are `R4_SAFE_GRASP` and `TEACHER-4-OPEN` (V64_RECOVERY_TRAIN_02,query35). Dense250 has8 illegal members; FE250 restores its two Teacher LIFT conditions but adds this OPEN failure relative to Dense. Therefore7vs8 is not uniform recovery and does not establish task improvement.

Stage jaw errors move in opposing directions: CLOSE1.7479→2.7353 mm, OPEN2.8421→1.6215 mm. Better average OPEN label fit coexists with a worse previous-consumed-command seam in the Recovery OPEN state. This supports keeping phase labels and actual command continuity separate; it does not identify a unique loss or state cause. Red/blue language response vectors are recorded, with target-direction correctness missing because the panel lacks target geometry.

Complete CPU restoration already proves the trained Shared Expert equalsR4, Shared Adam remains zero and private counts are250. A new zero-forward saved-IO audit confirms all8 original target private arrays changed, including action input/output and timeMLP; output-column6 (jaw) and25 padding columns both changed. Parameter deltas do not measure gradient contribution or identify a causal submodule. This evidence shows freezing the Shared Expert alone is insufficient to guarantee the complete original action function under this course. The candidate also includes the registered private-gradient clipping scope; do not claim a pure isolated parameter-freezing causal effect.

**Decision:** FE250 fails the fixed37 safety component ofE1 and is not eligible for native cards or DAgger collection. Source42 remains a separate running check. Extra12×3×2 remains unallocated/unexecuted; its absence cannot be filled by identical repeats. No autonomous success, completeE1 admission or native evaluation is claimed.

The latest explicit user request separately authorized cumulative1K/5K exposure endpoints before efficacy evaluation. That registered dose course is kept in the native PBS queue as a duration comparison, without changing the250 failure, loss, safety or allowing deployment. It does not automatically authorize other candidate training or an extra engineering update. Repaired jobs739422/739423 are Q/H at the last audit; no long update has yet occurred.

Reproducible receipts: fixed registry `e570ec01246c41e8b27f1bfef409711ac6639565d9804d8cc91c92d0525680c1`;74 returned predictions `1664cc0578b52c6f6e4d37bab7831351cda3c83d67d912a77c9ac2ec91031680`; independent physical summary `22f32801d80dda56b36c27dbd1c520eeaeb8642878b027977ef933d424bb4ebf`;partialE1 metrics `d75fa2ff85a32919b8ecc70cde4b737467c80c97c82b6a321177c0186cd91255`;saved privateIO audit `2530650224637827fdf3cfc21755e3954af154b0edd78f3cd00413cc93c8c3ca`. Arrays remain at the pinned Core output paths and are individually SHA-bound in the forward receipt.
