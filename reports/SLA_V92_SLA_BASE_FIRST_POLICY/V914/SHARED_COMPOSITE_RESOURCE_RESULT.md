# Cold shared-memory qualification of the actual F7-B composite

The original pending F1 task pair could not start under its .75 allocator / 36-GiB host profile while other users' GPU jobs remained active. Two finite engineering probes used the already archived B0 query49 input, original weights, prompt, actual previous command and noise key. Neither probe created a World, installed a command, trained a model or changed a physical guard.

|Cold profile|Completed neural components|JAX live peak|JAX pool peak|Process peak RSS|Historical output|
|---|---:|---:|---:|---:|---|
|.60, preallocate=false|3/3|14,011,418,368 B|17,735,614,464 B|7,484,080,128 B|Bitwise identical|
|.50, preallocate=false|3/3|14,011,418,368 B|16,897,179,648 B|7,472,541,696 B|Bitwise identical|

The three components are frozen Control250 generation, its real prefix and the frozen F7-B jaw head. The actual noise SHA matches the archived .75 execution. TCP, rotation, jaw and normalized action differences are all zero on this one known input; both cold probes produced the same output archive SHA. This is not an all-input numerical-equivalence claim. No old .60 plain-Control failure is relabeled: that separate historical comparison failed repeat/parity thresholds and remains preserved.

The .60 engineering probe initially used the existing measured-live-memory admission policy, with a 15-GiB empirical bound plus the original 2-GiB reserve. Its larger actual pool is reported separately and is not claimed to fit the 15-GiB live-tensor bound. The .50 probe admitted the **entire allocator cap**, 17,175,674,880 B, plus the original 2-GiB reserve, and actually demonstrated a pool below that cap. Both probes ran with a 24-GiB process-group memory ceiling and a 900-second endpoint.

An initial launch failed before any neural START because the deployment path omitted the existing `v913_evaluate` counter module. That unit is terminal, its log and zero-call result are retained, and the original timer was resumed. The dependency was copied byte-for-byte; the exact 16 imports passed before the successful replacement. No unknown call was replayed or refunded.

## Cold task binding

The separately versioned compute profile uses .50/preallocate=false, host admission 32 GiB, the full allocator cap above and the same 2-GiB site reserve. The two admission checks use the same reserve once; the former outer check counted that identical reserve twice. The original .75/36-GiB capsule and its historical results remain intact.

The old finite readiness process, PID3175011, was first verified to have no execution root, World, request or model call. It was closed and its actual terminal state recorded. The **same existing finite dispatcher** is cold-bound to the approved C6→C0 cards, same IDs, scene, reset, policy noise, owner, Journal, WorldLock, selector and budgets. Both real native entry preflights passed, and the original site validator still rejected a genuinely CLOSED historical service owner. This proves resource/entry binding, not physical qualification or autonomous success. The legacy CPU receipt's `original_resource_gate_passed_at_site_check` refers to the unchanged site-validation implementation applied to this explicitly new compute profile; it does not assert that .75/36 GiB passed.

WBC, MPC, leg policy, PD, driver, L1, G40, 2-ms integration, STOP, contacts, force, collision, travel limits and task predicates are unchanged. No extra card is added: at most two starts, 71,406 ticks, 240 requests and 720 task components. First-card technical or safety failure closes the second. All old failures and the failed global D2 gate remain.

## Accounting

These probes consume **6/512 diagnostic components**, not the task pair's component pool or a closed training role's unused calls. New fixed counts are 1,361 START/COMPLETE; cumulative fixed counts are **4,557 START / 4,553 COMPLETE of 10,136**, preserving four historical missing completions. Formal updates remain 3,600. At this qualification endpoint, task starts and ticks remain 11/117,383; the new pair is not yet counted as executed.

[.60 actual](SHARED_COMPOSITE_RESOURCE_ACTUAL.json) · [.50 scope](SHARED_COMPOSITE_DOT50_PRESPEC.json) · [.50 actual](SHARED_COMPOSITE_DOT50_ACTUAL.json) · [versioned compute profile](SHARED_F1_RESOURCE_PROFILE_01.json) · [real cold native preflights](SHARED_F1_COLD_NATIVE_CPU_ACTUAL.json) · [old zero-effect waiter close](WAIT02_ZERO_EFFECT_COMPUTE_REBIND_CLOSE_ACTUAL.json).
