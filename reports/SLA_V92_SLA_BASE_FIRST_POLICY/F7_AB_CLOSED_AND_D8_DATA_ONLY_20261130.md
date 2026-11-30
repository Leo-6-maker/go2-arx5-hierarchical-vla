# F7 A/B closed: control-state information helps, intent and retention still fail

## Matched actual experiment

Both independent heads completed four engineering updates and 250 fresh-head/fresh-Adam formal updates: A job742151.hopper-m-02, B job742166.hopper-m-02, both F/Exit0. Original 360-cache/282-train, exact 250 F6 actual sampling batches, frozen Control250, bounded decoder, parameter initialization, Huber loss, optimizer and LR were retained. B alone changes the reserved Actor feature from zero to normalized previous actual consumed command. No lower control or physical safety changes occurred.

At step250, P10 teacher command-width error in mm:

| Panel/group | Raw Control | F7-A | F7-B |
|---|---:|---:|---:|
| Fixed CLOSE | 5.97518 | 2.64864 | 2.13271 |
| Extra CLOSE | 2.68221 | 4.12746 | 3.35872 |
| Head-holdout CLOSE | 4.08518 | 2.39950 | 2.05424 |
| Fixed LIFT | 0.00047 | 0.24726 | 0.19213 |
| Extra LIFT | 0.07101 | 0.40011 | 0.36082 |
| Head-holdout LIFT | 0.00010 | 0.08225 | 0.06816 |

B reduces several A errors, but extra CLOSE remains worse than raw Control, some CLOSE windows still have no P10 closure, and original LIFT/HOLD nonworsening fails. **Neither100 nor250 in either arm passes the full original intent gate.** All78 outputs per endpoint satisfy stroke/G40 first-seam/full-H40 bounds and original48 geometry/jaw checks; same-call nonjaw arrays are unchanged. These are TRAIN/head-holdout diagnostics, not native grasp success or independent full-system generalization.

## B technical request and full denominator

A completed180/180 components. B's first end-to-end request completed BASE and PREFIX, then failed before HEAD because a JAX-to-NumPy view was read-only. The failure consumed two components and produced no saved features for reuse; both original ledger and failure log remain. The CPU-verified repair makes an explicit host copy before replacing the one reserved feature. It executes only the remaining prelocked three actors in cold process1 and four in process2. **B179/179 components =156 head evaluation +2 technical +21 remaining end-to-end; eight request attempts, seven complete, one technical.** Missing first-process DIAG00 output is not fabricated or repeated outside the cap. B's unused one component is not an automatic new role. Three shared actors provide two-process drift diagnostics; seven same-call nonjaw checks pass.

After A/B: new formal2000, engineering48 plus historical26; fixed offline1766 attempts/1765 completes, historical unknown1 retained. New native/physics/experience/value training remain zero. The bounded I allocation is consumed; there is no automatic A/B500 continuation.

## Saved-output mechanism evidence

No new network or gradient calls were made for this analysis. Existing saved logits/actions show that **all18 HOLD windows at250 in both arms output the exact2.000mm lower boundary for every supported knot**, while the finite-logit teacher command is approximately2.004mm. The resulting roughly4-micrometer error fails the original nonworsening gate against an already extremely accurate raw HOLD baseline. For knots whose saved pre-clip interval fraction is strictly outside[0,1], the clamp's local derivative to that knot logit is zero. This identifies a saturation mechanism after learning; it does not establish that saturation explains every CLOSE failure or justify changing historical gates. Earlier zero-head learnability did not guarantee unsaturated gradients throughout training.

The approved D8 experiment keeps this decoder and loss. No new architecture, loss weighting, gate relaxation, or extra continuation is smuggled into its data factor.

## D8 inputs, batches and bounded technical correction

The output-blind roster uses eight existing TRAIN episodes, six new-head train and two complete F2 head holdouts(03/05). Their scene hashes do not overlap the original Control20; historical exposure in other model lineages remains explicitly unknown. New96 cache rows contain72 train and24 heldout; only12 heldout are scored. Original282 train and78 scoring rows remain unchanged.

All250 new batches were sealed against B's actual visits before D8 training:64 samples, four phases16 each and families8 per phase; replace the last two old slots per supported phase/family bucket with two new rows without replacement. Actual planned exposure is12,000 old +4,000 new, preserving4,000 per phase and8,000 per family. Fresh head and Adam retain the matched architecture/seed/loss/LR; no failed head parameters are inherited.

The initial dataset packet used real canonical224 pixels, while the deployment Provider requires original256 RGB. Its first BASE attempt was rejected by the unchanged guard before infer. Exact CPU replay with a sentinel infer proves zero network forwards; the one START/no-COMPLETE remains as a known prevalidation rejection, not an unknown or deleted attempt. New packets read the actual original256 images from the pinned reader. **All96 deployed Observations are bitwise identical to the intended locked224 preprocessing**, including masks, state and tokens; no image upsampling, synthetic pixels, new normalization fit or Provider change occurred. Real R4 labels and original98 physical replay remain pinned.

Before any D8 neural outputs, its end-to-end roster was reduced from at most8 to7 fixed requests so the conservative total remains **418/420**: one prevalidation attempt +192 cache +180 candidate head calls +24 matched old-head calls +21 live components. New192 cache is an independent approved II role; it does not reuse the old F6 remainder. The repaired cache has not yet produced scientific outputs at this report's snapshot.

## Remaining registered route

D8 is the sole next formal250 data-factor test after cache/inverse/admission checks. It must pass the original F7 gates and additional heldout comparison before native admission. REC0 has140 real Teacher HOLD return rows with verified later terminal/tail clock facts; these provide no autonomous success/failure classes. Experience requires a qualified upper policy and real native safety/role; value requires6+6 TRAIN and2+2 heldout autonomous episodes. No class or permission is inferred from a legal reference. A_GATE and a usable autonomous mobile skill remain unachieved. PR531 remains the single owner; no lower-level research, SAC/RLPD, full-SLA RECAP, or new multi-source training was started.
