# Actual native invalid-packet STOP qualification

Snapshot: 2026-11-30 00:36 SGT. Existing execution PR #531 and N1 owner/registry/launcher/Journal were reused. The latest user explicitly approved the two full-entry successor cards; source commit `62857e5f3e6d5644d3ba7957ab46f055bd79d7e3`. No second scheduler or baseline hotpatch.

## Actual result

| Card | Startup + valid motion | Fault call | Actual integrations after fault | Changed q/v/ctrl fields | New planner accept/install events | Result |
| --- | --- | --- | --- | --- | --- | --- |
| GQ-STOP-G40_STOP_LATCH-03 | 5703+500=6203 | 6204 | 0 | 0 | 0 | PASS: invalid packet only |
| GQ-STOP-G60_STOP_LATCH-03 | 5703+500=6203 | 6204 | 0 | 0 | 0 | PASS: invalid packet only |

Both cards used independently leased cold native worlds. The fixed fault was an actual fresh sequence148 command with43mm working width, beyond the unchanged42mm working upper bound. Original native driver raised `INVALID_GRIPPER_PACKET`; fault bytes and the error marker were independently checked. The real single fault ENTER occurred, no retry ENTER followed. Normal physical motion precedes each fault; this is not a rejected pre-entry request or CPU stub result.

The read-only outer observer's6203complete integration records agree with original inner STEP_BEFORE/AFTER tokens and the actual driver journal. Fault pre/post snapshots have zero changed qpos/qvel/ctrl fields. Monotonic planner events show no new accept/install after fault. The actual post-initialization SIGINT disposition resolves to the pinned native handler. Actual controller, driver and guard map membership is recorded for both worlds; this is not an independent live dlsym-next measurement.

Simulators exit0 without a cleanup signal; planner/controller/solver cleanup exits0. Both case leases and the parent lease close. `wm02-V92-GQ-STOP-NATIVE-04.service` is terminal success, MainPID0, inactive; no project native process remains. The physical outcome is backed by raw archive hashes, not just service success.

## Scope and preserved denominator

Panel actual2starts/12406ticks, cap2/12408. Prior technical start1 stopped at2503 on the canonical floating-endpoint gate; start2 completed6203 but its incomplete one-tick fault request was refused before ENTER. Neither consumed a bad packet; both remain technical negatives, with their G60cards unstarted. Cumulative GQ is **4starts/21112ticks**, including those8706ticks, with2actualdriverfaultentries and0postfaultintegrations. No failed sample was replaced within its old panel.

The complete-entry repair changes only the registered single-fault dispatch: prove the original full25tick EEF freshness interval, then grant one attempted fault step within the original6204hard cap. Normal25tick admission/TTL remain unchanged; the14-case full-chain CPU rehearsal and exact overlay-source hash were required before launch. DriverR2 validates both fingers before accepting a packet or writing either motor and latches faults. It is separately versioned from the original G40/G60 speed-only drivers. WBC/L1/PD, actual-speed250mm/s STOP, working2–42mm/mechanical0–44mm ranges, motor8N cap, contact/penetration/mobile guards are unchanged. Original G40 stays the default.

This qualification covers **invalid-packet native STOP on these two repaired variants**. It does not qualify stale/reordered packets, deliberate whole-reference expiry, repeated native-step calls after STOP, G60 speed capability, endpoint/contact/arm/base coupling, Teacher regression, frozen-policy task success or native Reference Governor. Post-STOP request refusal by an already closed owner is not a repeated native-step fault test. Raw F4 fixed40 results and its CLOSED_NEGATIVE decision are unchanged.

## Reference expiry is a separate mechanism

The original receiver and complete-atom TTL validator were checked without physics across2510source-age/duration combinations:700accepted/1810rejected,0accepted windows reaching expiry, minimum accepted margin approximately2ms. The original incomplete1tick request remains rejected. In the bounded paused-clock path a normal legal grant ends before TTL; further integration requires another fresh authorized grant.

Receiver expiry sends original `HOLD`; valid jaw-command expiry holds its internal reference. Neither operation is the invalid-packet integrator STOP. This CPU source property does not prove every native route or asynchronous expiry behavior. A deliberate whole-reference-expiry native test needs its own causal clock/fault contract and scope. No TTL, clock or driver was altered by this audit.

## Research consequence and next work

The native bad-packet STOP blocker now has positive evidence. Actual G60 endpoint/reversal/contact and arm/base capacity still require their own fixed profiles, original physical protections and scope. Contact-force/impulse acceptance must not be invented from the8N motor cap; the archived observed6.935N pad normal force is not a new threshold. Historical successful Teacher contact setup takes28–31s after startup and does not fit the proposed5s task profile; no teleport/time compression substitutes for setup.

CPU Governor analysis can continue independently, using source-causal internal-reference reconstruction already validated against377498actual motor-control records. It makes more generated references legal but does not supply missing closure intent: originalDIAG06 still opens, and DIAG11 still lacks most closure progress. Do not resume F4 or open F5/multi-source/RL because STOP passed. Actual usable SLA policy and A_GATE remain unachieved.

No new model forward, optimizer update, TRAIN/Recovery data or Teacher/student trial was added. Existing Teacher6/6/141968ticks and student/R4native0 are unchanged. Main formal750 means three separate250courses; engineering20/A32, fixedoffline162attempts/161confirmed remain unchanged.

## Evidence

- [Actual user allocation](GQ_STOP_FULL_ENTRY_USER_ALLOCATION_ACTUAL.json)
- [Actual launch](GQ_STOP_NATIVE04_LAUNCH_ACTUAL.json) and [cold CPU/hash entry](GQ_STOP_NATIVE_ENTRY04_CPU_ACTUAL.json)
- [Panel terminal](GQ_STOP_NATIVE04_PANEL_ACTUAL.json)
- [Independent raw terminal review](GQ_STOP_NATIVE04_INDEPENDENT_TERMINAL_ACTUAL.json)
- [Original reference-expiry CPU audit](GQ_REFERENCE_EXPIRY_CPU_ACTUAL.json)

Only code and bounded receipts are public. Private raw physics journals, runtime vendor/WBC assets and generated arrays stay on Corelab.
