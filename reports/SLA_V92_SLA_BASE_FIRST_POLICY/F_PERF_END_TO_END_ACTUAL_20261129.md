# H200 full-step performance qualification and the separate policy gate

Actual as of 2026-11-29 19:05 SGT. Governing V9.2 plan remains PR #530 `3af4c69f74f1e907bc520fc32655918d72cfdd48`; execution stays in PR #531 and the existing PBS admission/Journal. User F_PERF supplements: comments [7253650992](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531#issuecomment-7253650992) and [7254540121](https://github.com/Leo-6-maker/go2-arx5-hierarchical-vla/pull/531#issuecomment-7254540121).

## Result: full-step JIT and prefetch remove the main observed overhead

Performance PBS **740235.hopper-m-02** completed F/Exit0 on Hopper-15. It used immutable source `4644d50264b737fb5162bad18ce05a28e745e4be`, one H200, 12 CPU, 225 GB host memory and an explicitly readmitted 0.90 JAX pool. Eight real engineering optimizer invocations completed: three matched steps per microbatch arm, one selected-arm next-update witness and one fresh-process cold repeat. No formal update, native request or physical integration was added by this job.

| Configuration | Real updates timed | Compiled end-to-end median | Effective FM samples/s |
| --- | ---: | ---: | ---: |
| Original formal B64/micro8 | 249 after first update | 28.3011 s | 2.2614 |
| B64/micro64, full step JIT and donation | 3 | **2.29917 s** | **27.8361** |
| B64/micro32, full step JIT and donation | 3 | 2.30019 s | 27.8238 |

The new timing includes host-prefetch wait, host-to-device transfer, actual preprocessing, forward/backward, global clip, AdamW, EMA, finite checks, actual RNG hashing and durable update logging. Compilation, restoration and checkpoint saves are separate. Each arm uses the same three real batches and actual slot RNG streams, from independently cloned copies of the same sealed formal250 state. Rows, keys, actual noise, tau and state-token-dropout outcomes matched across arms.

The cross-job observed step-time ratio is **12.309x**, on the same H200 model but different allocated nodes; it is not a controlled attribution to microbatch64 alone. The same-allocation gradient-only reference micro8 median was 2.5854 s, versus 2.2722 s for micro64. Therefore the much larger full-loop gain is consistent with removing host synchronization and unfused optimizer/EMA/finite-check overhead. This is an interpretation, not a measured phase-by-phase causal decomposition. Micro64 and micro32 differ by only 0.00102 s in their three-sample medians, so they are effectively tied in this short experiment; selection of64 is provisional, based on the preregistered median rule.

## Integrity, recovery and actual hardware

Full engineering STEP0253 was saved. A new process restored it and repeated the same next update. Parameter, Adam, EMA, frozen-tree and loss fingerprints matched the reference exactly. Frozen canonical storage was not donated; active/Adam/EMA branches were cloned and checked for pointer aliases before donation. This proves the tested short-run recovery path, not long-run training stability or task success. Engineering weights do not become a formal parent.

Three same-weight gradient comparisons retained ordinary numerical differences as diagnostics: micro64 relative L2 0.01012–0.01455, cosine 0.999895–0.999949 and loss relative difference at most 0.000476. No elementwise-equivalence requirement was used to reject normal batched arithmetic. The effective batch64, full32-channel FM objective, per-sample supported-time normalization, masks, three active parameter partitions, frozen state, global clipping, AdamW, EMA and original 2K LR schedule remained the same.

Real device: H200, UUID `GPU-db3763b6-633e-9f18-6e80-e5cdde2a3e8c`, 143771 MiB reported physical memory, MIG Disabled. Twelve 1 Hz samples fell inside the six real timed updates: GPU utilization median100% (86–100%), memory-controller utilization median46%, power median586.68 W. The 0.90 pool reserved 135100775936 bytes; physical card use peaked129497 MiB. These pool/driver figures are **not live tensor memory**. JAX reported a cumulative live peak50.09 GB at the recorded gradient checks; a separate full-update live-memory peak was not recorded. Tensor Core occupancy and kernel/operator trace were not collected and remain missing.

PBS reported7m22s wall/4m49s CPU/57063840 KiB peak host memory. Conservative start-to-obit charge is446s. Initial restore35.74s; each full-step compile about14s; full engineering checkpoint save166.15s. Consequently 2.299s is steady compiled end-to-end update time, not total wall time amortized over checkpoint/compile/restore.

The first performance job740191 failed at the typed Observation/abstract ArgInfo compilation boundary, before any optimizer invocation. Its257s conservative charge and all failure evidence remain. R2 transports an ordinary array PyTree across the compilation boundary and reconstructs the checked Observation inside tracing; it did not disable shape/type checks. The original performance allowance spent **8/8 updates and703/3600 conservative actual seconds** across the two jobs. No extra update quota was created.

## Remaining optimization candidates are not silently enabled

The pinned model currently computes a masked third camera, dense FP32 attention logits and a per-block `nothing_saveable` rematerialization policy. A new CPU structural check used all24 sealed real diagnostic rows with both state-token-dropout choices. Removing the actual inactive **right_wrist_0_rgb** block gives1008→752 tokens; all retained attention-mask entries and cumulative positions match exactly in48/48 cases. This is only a structural prerequisite, not a full-model action/gradient or throughput qualification. Active-image augmentation RNG must still follow the original path.

Fused attention, selective Remat and optional BF16 compute caching remain independent candidates. No upstream model code, attention backend, Remat policy, master dtype or deployment interface was changed by the passed job. [JAX attention documentation](https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html) describes masks/GQA and warns that cuDNN accepts only a subset of shapes/dtypes; compatibility must be checked against the actual installed0.5.3 runtime and SLA block mask. [JAX checkpointing documentation](https://docs.jax.dev/en/latest/gradient-checkpointing.html) explains the selective save/recompute tradeoff. Documentation is not evidence that these candidates passed on this model.

## Policy250 improved, but has not passed its independent science gate

The original formal job740019 sealed250 full updates/16000 repeated FM visits and exited0. All250 inference members have transferred and passed SHA checks. No formal500 job has been submitted.

The same24 real actor packets and actual noise tensors were used for100,250 and protected R4. Joint original geometry/G7 legality is:

| Phase | SLA100 | SLA250 | R4 |
| --- | ---: | ---: | ---: |
| Approach/descend | 4/6 | 6/6 | 6/6 |
| Close | 1/6 | 1/6 | 3/6 |
| Lift | 3/6 | 5/6 | 5/6 |
| Hold | 6/6 | 6/6 | 6/6 |
| Total | 14/24 | **18/24** | **20/24** |

SLA250 still introduces two illegal CLOSE windows where matched R4 is legal: DIAG08 peaks40.2278 mm/s inside the chunk, against40 mm/s; DIAG11 peaks167.191 mm/s at the first consumption seam. They must remain failures. Other250 violations include late/internal closure and one lift seam shared with the baseline; neither the first seam alone nor longer training explains every failure. There is no student native success result. The6/6 actual DEV Teacher successes establish feasibility of those layouts under the original executor, not learned-policy success.

An earlier derived jaw-change metric mixed measured mechanical-travel fraction with command working-range fraction. Versioned rescoring now uses command_width=.002+.040*action9 and measured_width=.044*state9. All original H40/G7 observed values and decisions stayed **exactly unchanged**; the old derived metrics remain archived. The corrected metrics are used in the new comparison.

Current new usage:250 formal updates,12 engineering updates including initial F1's4,82 fixed offline inference calls,6 Teacher evaluation requests/141968 ticks,0 student/R4 native requests. Performance gradient micro-forwards are separately represented in their performance records; they are not new independent fixed diagnostic samples. Original A-engineering remaining20/32. There is no Track B GPU, new RL, new TRAIN/Recovery collection or automatic500 continuation. Next scientific work is a bounded mechanism check of actual previous-command visibility and intra-chunk closure error, followed by one preregistered matched repair if supported. Faster kernels do not override that gate.

Machine evidence: `F_PERF_R2_TERMINAL_ACTUAL.json`, `F_PERF_R2_QUALIFICATION_ACTUAL.json`, per-arm E2E JSON, raw telemetry/update/stage JSONL, `F_PERF_MASKED_CAMERA_CPU_ACTUAL.json`, `F3_FIXED24_100_250_R4_COMPARISON.json` and the unchanged original negative receipts.
