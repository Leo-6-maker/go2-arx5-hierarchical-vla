# Teacher tail and executor tracking: constrained mechanism result

Existing unsafe A2, safe T1 auxiliary HOLD, and new collection Q archives were aligned by the same real 50 ms ACK/native ticks. No integration, model forward, static-FK re-audit, controller build or physical-model change was performed. The existing V9.8 source/launch/driver identity audit is reused. Accepted receiver/solver evidence is not renamed controller-selected evidence.

## Same-window evidence

| Unsafe A2 window ending tick22053 | Actual TCP Δz mm | Measured mount Δz mm | Arm-relative world vertical Δ mm | Accepted reference Δz mm |
|---|---:|---:|---:|---:|
| Last 0.5s | −11.713 | −11.641 | −0.072 | −3.557 |
| Last 1.0s | −14.284 | −11.676 | −2.609 | −7.125 |
| Last 2.0s | −19.317 | −11.716 | −7.601 | −14.298 |

These are exact same-window algebraic decompositions of TCP vertical position. The arm-relative world term includes mount rotation and arm configuration; it is not a causal intervention estimate or a percentage attributable to WBC. The final complete TCP is 11.772 mm below the accepted reference. Real wrist/blue contact occurs later at tick22077; the complete-ACK geometry is not a measurement at that STOP tick.

At the last full unsafe-A2 boundary, actual wrist gap is 6.892 mm. Rigidly placing the wrist collision geometry at the accepted TCP pose while leaving objects at their current positions gives 21.997 mm. This is a pose counterfactual, not a dynamically reachable state, actual chosen MPC reference or physical safety qualification. It supports clearance erosion from achieved tracking, including orientation, while not uniquely identifying its cause.

The safe T1 auxiliary episode reached CLOSE/LIFT/HOLD under the same frozen stack: minimum complete DESCEND wrist gap 8.501 mm versus accepted-pose counterfactual 19.408 mm. In its final 0.5s, TCP rises 1.797 mm, mount changes −0.015 mm, reference rises 2.506 mm. New Q stops in PREGRASP: minimum actual gap 35.130 mm. Different seeds, role histories and termination rules prevent causal A/B attribution.

## Competing explanations and missing measurements

| Explanation | Evidence and limit | Smallest distinguishing observation |
|---|---|---|
| Teacher/reference geometry increases risk | Reference itself descends; reference-pose wrist gap shrinks. Archived accepted-pose counterfactuals remain positive at complete boundaries. This does not prove the entire moving-body path safe. | Same current scene and exact reference timing, with all relevant wrist/body geometry logged. |
| Tracking/mount motion erodes clearance | Achieved TCP falls faster; simultaneous mount descent and larger actual/reference gap occur in the failed tail. Safe auxiliary run also has tracking residuals. | Actual control-selected policy/reference, mount/arm outputs and physical response at matched ticks. |
| Policy/clock identity is misassigned | ACK/native alignment is verified, but actual selected MPC policy ID is still not exported. Previously compatible candidate policies are not selection witnesses. | Read-only observation at the true MRT selection/Evaluate boundary, with independent output and timing equivalence qualification. |

No unqualified MrtObserver was deployed or silently mixed into collection/F9. Existing public/API and archived exports cannot retroactively identify the selected policy in these runs. Its independent runtime/timing qualification remains a future diagnostic prerequisite for stronger controller attribution/A_GATE, not a passed item.

The 42.32 mm quantity remains height-reference semantics to investigate, not a proven FK error. Historical `height.gain=0` does not establish zero response in all states. The 120 mm capsule extent includes the end cap. No fixed height bias, gain/MPC/RL/PD adjustment or controller RL is introduced.

[Aligned scalar evidence and hashes](TRACKING_MECHANISM_PUBLIC_ACTUAL.json) · [Earlier executor identity contract](../V98/EXECUTOR_CONTRACT_ACTUAL.json).
