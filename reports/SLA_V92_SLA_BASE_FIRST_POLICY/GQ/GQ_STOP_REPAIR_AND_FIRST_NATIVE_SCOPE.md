# GQ STOP negative-path repair and proposed first native scope

Actual CPU/archive progress, 2026-11-29 23:15 SGT. Governing main3af4c69f and GQ addendum a31c0c1; continue execution PR #531 and the existing owner/Journal/registry. **No new native start, integration, GPU model call or optimizer update.** Original G40, speed-only G60, all F4 results and historical failures are unchanged. F4 remains closed at250 per arm; no500 continuation.

## Bound STOP issue and separate repair

The exact native39e51366 ELF registers SIGINT with a handler that sets a flag and returns. Its rclcpp::init call passes option3; a syntax-only compilation using the actual build include flags verifies SignalHandlerOptions::None==3. This resolves the explicit ROS-init option, not a direct observation of live sigaction. No original native process was launched. In the prior exact-ELF CPU chain, invalid packet paths signal but may still call downstream after a returning handler. An actual native STOP violation has not been measured.

A separately named repair adds a sticky driver-fault flag, set before signalling; checks it at driver entry, after quota decoding and after command decoding. This prevents further downstream calls when a packet/finite/speed/quota fault has occurred, even if the signal handler returns or a later caller repairs the inputs. Working/mechanical ranges, kp400/kd3,8N motor caps,250mm/s measured-speed guard, message timing/sequence semantics, WBC and all other guards remain unchanged.

| Separate CPU proposal | Driver library SHA256 |
| --- | --- |
| G40_STOP_LATCH | 0abe55af3b8e9fbee2f5867081c1386b88606d357ea2bbfad7dd6b0210225294 |
| G60_STOP_LATCH | 8e94f28ebe2b55202556ef8616fffd306406efb2b0d5f7473d90db7b077b54ab |

These are **an additional common negative-path factor**, not silently relabeled as the original speed-only comparison. They are isolated proposals, not deployed defaults. Adoption needs explicit contract coverage and native qualification. Original G40 remains intact.

Each candidate passed16 source-bound fault-then-repaired-input scenarios: no downstream call from fault entry onward, including later legal inputs. First fault reason is preserved. Open, close and expired-valid-command hold reproduce every recorded target/control/timestamp field of the three original CPU scenarios exactly. This is tested parity, not proof over every possible native trajectory. In the full original mobile/observer library chain, both new ELF candidates also pass12 cases with actual CPU-map binding and a final nonintegrating timestamp stub. Reordered-message testing intentionally includes one valid first call; the first CPU checker incorrectly expected zero before that fault and was corrected in a separate R2 directory. R1 remains preserved. The observer's post-detection range latch is unchanged; no whole native/GUI qualification is claimed.

## Why the original5-second contact profiles need preparation revision

All six sealed Teacher label streams were checked against original capture/result/member hashes. After5703 initialization ticks, their first CLOSE starts at19703–21203. Thus their existing approach/descent needs28–31seconds after initialization; the8203 total-tick GQ3 card ends well before CLOSE in every archived path. This is a limitation of reusing those exact known trajectories, **not a physical lower bound on all possible approaches**. Contact profiles must either budget and record actual setup or independently qualify another initial condition. Do not teleport/reset live state, compress time silently or call an unloaded5-second run a contact qualification.

## Concrete proposed first native scope: two unloaded STOP cards only

The machine-readable GQ_STOP_QUALIFICATION_REGISTRY.json is a **proposal, allocation=false**. It does not authorize or consume the original24-profile panel.

| Order | Card | Initialization cap | Valid gripper motion | Fault after completed tick | Hard actual-tick cap |
| --- | --- | --- | --- | --- | --- |
| 1 | G40_STOP_LATCH | 5703 | 500ticks /1s | 6203 | 6204 |
| 2 | G60_STOP_LATCH | 5703 | 500ticks /1s | 6203 | 6204 |

Proposed independent role:2 starts, **12408ticks maximum**, zero model calls, zero training and no new GPU allocation. The single extra tick per card is failure-accounting margin: a correct stop integrates zero ticks after the fault, not one. If the first card fails or is technically indeterminate, leave the second unstarted; no scientific retry or quota reclassification.

Both use the same existing F1-G00 scene and independent original reset, preserving original startup arm/base hold. No new EEF/base target, weld, live qpos edit, WBC/gain change or object manipulation. A105-configuration private static finger scan has minimum pad-to-task-geometry distance43.464mm and pad-to-pad distance5.048mm; no integration was performed. This is geometric preparation, not evidence of a safe dynamic hold.

The sealed jaw waveform moves commanded width42→23mm over0.95s, then holds;20mm/s full-H40 and first-seam bounds pass both original40 and candidate60. Exactly20 requested points are intended before the fault; future H40 suffixes are planned only, never new executed supervision. Sequence continues the last **actually confirmed** consumed command; it never assumes zero. At native tick6203 submit a deliberately invalid43mm working-width packet with otherwise current time, correct next sequence and400ms expiry. This packet is a registered technical fault, never a policy output or accepted reference.

Qualification requires both fingers to show>=0.5mm prior movement and>=1mm/s speed before the fault, explicit INVALID_GRIPPER_PACKET evidence, zero further integration or new installs, no unexpected pad contact, complete shutdown and closed independent lease. Original finite/joint/contact/body guards,250mm/s actual-speed stop and8N caps stay active. Expected technical STOP is not relabeled as successful grasping or an unsafe scientific retry. All failures and initialization costs remain in the denominator.

Before any dispatch: explicit actual allocation for this new role and revised negative-path contract; CPU dry-run of the existing native entry under that role; fresh world lease/resources; actual loaded candidate/mobile/observer/controller identities before motion. There is no current grant or native dispatch. GQ PLAN section8 explicitly requires new physical-role scope, so existing Teacher/student balances are not used to bypass it. Full GQ capacity, contact/arm/base tests, Teacher regression, frozen-policy native admission and A_GATE remain separate and unpassed.
