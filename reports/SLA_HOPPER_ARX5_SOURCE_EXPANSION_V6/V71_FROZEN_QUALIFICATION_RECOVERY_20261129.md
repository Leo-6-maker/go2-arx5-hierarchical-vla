# Frozen Expert qualification: original numerical rejection and independent recovery

The original two-update job **739325.hopper-m-02** ended F/1 after 11m34s. Exactly two real updates occurred, with zero uncertain updates and a complete step2 checkpoint. Engineering usage is **26/26**, formal stays 5,100. This failed execution and its exact receipts are retained.

The second step was stopped by an implementation-added AdamW equation check (4 ULP for parameters). The exception failed to retain its individual equation results. Therefore the exact rejected subcomponent and the numerical root cause are missing; neither an optimizer defect nor a specific rounding cause is proven.

## What the actual state proves

Core copied the complete closed checkpoint and verified all 13 members by SHA-256. Independent CPU restoration recovered all model parameters, Adam states, RNG and step. The shared 427,932,672-parameter Expert is identical to initial R4, the shared moments are exactly zero and its count is zero. All three private IO groups changed in each real step; their counts are two, all recorded full/private gradients and saved values are finite. The inherited neutral projection remains zero. The source step0 FM, deployment H40 and auxiliary H40 outputs were exactly unchanged.

The original combined terminal flags such as `shared_parameters_and_adam_exactly_frozen=false` were consequences of the combined validation failure. They were not independent observations of drift or nonfinite gradients. The saved state and structural witnesses establish the individual results above; the raw original flags remain unchanged.

A further **zero-update** H200 restore job **739390.hopper-m-02** ended F/0 after 2m15s. It restored the actual complete step2 snapshot, rechecked its invariants and emitted the next-row real input/noise/tau/aux/LR/cursor witness. Core independently rebuilt the original target and both public readers: all next-row host/support/sample arrays, actual CUDA randomness and LR match the restored Hopper witness exactly. CPU-regenerated random values do differ from CUDA; the CPU values were retained as diagnostics and were never substituted for CUDA evidence. No optimizer or model forward was invoked by these restore/readback jobs.

## Fixed-plan gate closure

The pinned plan requires actual finite updates, exact frozen weights/moments/count, private updates/clipping, unchanged three model paths, complete independent recovery and identical next inputs. These requirements have now been individually verified. It explicitly treats finite numerical differences as diagnostics. A strict four-ULP equation comparison was added by the worker implementation; it is not a pinned scientific acceptance threshold.

`v71_frozen_qualification_review.py` therefore issues a **new, separately identified fixed-plan qualification review**, using the original failed job plus actual Core and zero-update Hopper recovery evidence. It does not edit the failure, claim the old equation check passed, change a task/safety threshold, add an update, or assert that the rounding explanation has been causally proven. The original equation rejection remains a negative diagnostic. The review and independent Core closure are hash-bound and the formal entry recomputes the evidence checks before accepting them.

Dense Control250 reuse also passed all 250 actual sample/noise/tau/aux/LR checks and contiguous resume lineage. It will not be retrained. Formal Frozen Expert250 can now be prepared from **fresh R4**, with the original500 schedule prefix and bank; the engineering step2 is not its parent.

No new native task success or capability retention is established by these technical results. Frozen WBC, L1 and all original native safety gates remain intact. The user's later request for 1K/5K overnight weights is a new long-training request; its sampling, continuation, budget and endpoints must be registered before its own submission and must preserve the original250 comparison.
