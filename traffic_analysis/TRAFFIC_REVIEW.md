# Source-grounded traffic review

## Whole-unit time-window follow-up: rejected

The [follow-up report](traffic_review_runs/whole_front_v3_report.json) tests all
eight previously selected merged groups: four v8 controls, two valid v10 groups
and the two supplemented-reference mixed-unit groups. Selection uses the existing
candidate graph, without filtering by reference correctness. This is post-hoc
development on known data, not new independent validation.

The tool replaces detector-proposal selection with nine native source frames
covering the earliest event minus 0.5 s through the latest event plus 0.5 s.
After the model selects a coarse front-crossing interval, it retrieves four
source frames inside that interval and asks for the time bracket and lane.
Every event anchor is shown, and timeline panels contain no detector boxes.
All six eligible reference brackets are inside the coarse source windows.

The initial v2 joint refinement exceeded JEV's native 16-option limit. Local
startup job `8792249` was stopped before any model request. The Gemma v2 trial
completed and its eight exact-input coarse answers are reused; its eight finer
refinement answers remain recorded but are not used in v3. Four fine frames
limit v3 to at most three intervals × five lanes plus unknown, within 16 choices.
This change addresses the protocol limit, not observed reference scores. The
v3 protocol and scorer are frozen before v3 inference; some original Gemma
results already existed. All three models receive identical first-stage inputs;
refined frames depend on each model's coarse answer.

| Backend | Correct lane /6 | Crossing interval overlaps reference /6 | Mixed-unit crossings withheld /2 |
| --- | ---: | ---: | ---: |
| Qwen | 4 | 1 | 0 |
| JEV | 3 | 3 | 0 |
| Gemma | 2 | 2 | 0 |

The prior Qwen workflow had six correct lanes and four overlapping crossing
intervals on these same six valid groups. The new Qwen method fixes one v10
interval but loses all four previously correct v8 intervals. All three models
still propose a single-unit crossing for both wrong merged groups. The entire
new workflow is rejected; no experimental dashboard is promoted or source
count, class or speed changed. This result also shows that wider evidence alone
does not solve the physical-target and timing task.

The [decision receipt](traffic_review_data/whole_front_v3/decision_receipt.json)
retains all 56 actual HTTP requests: 16 original Gemma v2 requests and 40 new v3
requests. The eight reused coarse answers add no requests or duplicate token
usage. All 56 responses expose usage, totaling 78,393 tokens. There are no
inference errors. Source replay verifies 185 panels, 80 packed images and all
24 adaptive windows. Jobs `8792250`, `8792382` and `8792383` complete, and GPU
resources are released. Gemma's v3 execution latency excludes reused coarse
calls, so it is not directly compared with complete two-stage latency.

A [geometry counterexample](traffic_review_data/whole_front_v3/geometry_veto_counterexample_v1.json)
shows that even a genuine carrier group can span two automatic lane labels.
A simple lane-span veto would reject that valid group and is not adopted.
The next [source-evidence preparation](traffic_review_data/late_joint_evidence_v1/preparation_receipt.json)
retains all ten edges supporting the current v8/v10 groups. It substitutes the
latest shared track observation and the nearest prior shared observation at
least 0.2 s earlier for the previous area-ranked pair of frames, keeping original
anchors and prompts. Five image sets change; five are identical controls. All
40 views reproduce from source PTS and pixels. This is prepared evidence only:
no new identity-model call has run and no count improvement is claimed.

## Completed v10 validation and Gemma control

All scheduled inference and evaluation jobs are complete as of 7 December 2026,
with GPU allocations released. The [task acceptance sidecar](traffic_review_runs/local_policy_holdout_v10/completed_task_acceptance_v1.json)
checks 7,116 retained evidence files, the frozen policy, stage result hashes and
dashboard hash. It does not change the original reports or candidate answers.
The primary count pass does **not** establish robust acceptance: supplementary
references expose two wrong merge groups. Automatic updates remain disabled.

The prospective six-minute acquisition has 485 source events. JEV reviews 349
queued type records. A later matched Gemma control uses the same 1,396 images,
core prompts and options, without new prompt tuning. This control is post-hoc;
Gemma JSON chat and JEV's decision head use different wire formats. The original
Astra reference contains 471 units; a targeted countercheck adds three, including
two uncertain vehicles near the gate endpoint. Both references are retained.

| Supplemented type reference | JEV | Gemma |
| --- | ---: | ---: |
| Passenger car | 268/288 | 210/288 |
| Truck | 31/45 | 36/45 |
| Unknown | 0/14 | 0/14 |
| All eligible event records | 299/347 (86.2%) | 246/347 (70.9%) |
| Already-definite queued records | 246/287 | 202/287 |

These 347 records represent 337 reference units. The original-reference scores
are 299/344 and 246/344. Paired outcomes on the supplemented reference are 237
both correct, nine Gemma-only correct, 62 JEV-only correct and 39 both incorrect.
JEV leads overall but does not solve unknown preservation; Gemma leads on trucks.
A fusion rule has not been independently validated. Original-32 inputs remain
unavailable, and none of these scores establish the historical 26/32 target.

| Supplemented count reference | Counted records | Missed-unit lower bound | Extra-record lower bound | Known wrong merged groups |
| --- | ---: | ---: | ---: | ---: |
| Source | 485 | 0 | 11 | 0 |
| JEV types + Qwen pairs | 463 | 14 | 3 | 14 |
| + JEV synchronized guard | 481 | 1 | 8 | 2 |
| + Qwen whole-unit front review | 481 | 1 | 8 | 2 |

The remaining wrong groups are 726/746 and 860/856. In the original reference,
their children are unresolved; the strict membership audit excludes them from
lane/time scoring. The interior-only reference still lacks their additional
units, so its apparent count improvement does not resolve the boundary concerns.
All count errors above are optimistic lower bounds. They do not imply the source
has no actual misses or permit discarding uncertain references after inspection.

Two of four merged-unit front cases have fully eligible reference identities.
Qwen changes their lanes from two wrong to two correct, but both selected time
intervals miss the reference. Median absolute error increases from 0.042 to
0.650 s. The [source-window diagnostic](traffic_review_runs/local_policy_holdout_v10/front_window_diagnostic_v1.json)
finds both timing inputs lack a complete crossing bracket. Saved proposal views
show selected tracks 1368 and 993 following carried vehicles, and the sampler
centers its window on those selected boxes. This is post-hoc failure diagnosis,
not a fresh blinded annotation or corrected prospective result. Joint-frame
ranking also does not guarantee coverage near both event anchors. Revised
evidence tools require a separately frozen policy and fresh validation.

The [resource ledger](traffic_review_runs/local_policy_holdout_v10/resource_usage.json)
records 1,751 HTTP requests, 2,588,044 prompt tokens and 11,583 completion tokens,
with no missing usage. Pipeline wall time is 15,065.90 s including allocation
handoff, versus 360.00 s of video. The additional Gemma type control records 349
requests and 305,386 tokens. Its observed median response time is 1.01 s versus
6.23 s for JEV; serving hardware differs, and the local weight hash audit also
overlaps inference. These are not isolated model-speed benchmarks or dollar
costs. Astra internal token costs remain unavailable. Qwen chat and JEV's decision
adapter share the local checkpoint; remote Gemma weight identity is unverified.

The [frozen v8 Gemma trial](traffic_review_runs/trajectory_pair_holdout_report_v8.json)
also completes after its 78-pair recovery. Qwen's guard reaches missed/extra
bounds of 3/10, compared with source 3/12. The added Gemma trajectory-pair stage
creates seven wrong merged groups, increasing misses to ten while extras fall
to six. It fails prospective acceptance and is rejected. The [complete ledger](traffic_review_runs/trajectory_pair_holdout_resource_usage_v8.json)
contains 482 HTTP attempts and 597,218 known tokens; four earlier failed attempts
lack token usage, so all-attempt token totals remain null. All 84 previously
successful base pairs and 154 JEV point answers are reused. Source pixels, frame
times, reference panels and original-output preservation pass the integrity audit.

False-event coverage remains zero in v10. All 218 speed estimates remain
provisional, and merged-unit speeds stay null. The separate speed diagnostic
uses the same distance calibration and cannot establish absolute speed accuracy.
The goal remains active with unknown handling, robust count/identity, crossing
time, false-event coverage, absolute speeds and real-time capacity unresolved.
The following sections retain the earlier experiment history.


**Latest reference correction:** [whole-event trajectory audits](#earlier-cohort-trajectory-audit-the-presence-selection-basis-is-withdrawn)
now distinguish pixel occupancy from the vehicle represented by a source event.
They supersede the point-based false-event interpretation used in the v3–v7
presence experiments below. Old reports remain unchanged; the JEV deletion rule
is rejected, and these audits are not new model-performance gains.

The [objective](TRAFFIC_REVIEW_GOAL.md) covers vehicle type, event validity,
identity, crossing/lane geometry, speed/flow and dashboard output. This local
implementation preserves the 675-event automatic baseline and exports model
suggestions as an explicitly unvalidated scenario. Local development comparisons
and the [Astra-reference validation](ASTRA_VALIDATION.md) are complete. The latter
supports a limited duplicate-accounting improvement, but not a fully automatic
replacement or equality to the historical Astra benchmark. On 5 December 2026
the user authorized Astra quota for direct validation without human review.
The completed comparison uses `traffic_review_data/astra_validation_v1`, with blind full-clip model
references and separate source-event identity associations. This supersedes the
earlier human-annotation dependency below, without turning model labels into
human ground truth or replacing the missing original 32-case benchmark.

On 63 evaluable high-risk type records, Gemma matched 54, JEV 53 and Qwen 51;
all three matched zero of three reference-unknown types. The Gemma pair policy
checks proposed merges using new event-bound frames and rejects contradictory
components. It reduced extra-anchor lower bounds from eight to four while the
missed-unit lower bound stayed at five, with no known wrong merged component.
The [selected Gemma scenario](traffic_review_runs/astra_posthoc_selected_gemma_v1/dashboard_review.json)
is an explicitly post-hoc selection from this comparison, retaining the original
baseline. The original predeclared Qwen-type/Gemma-pair scenario is also retained.
The later [reserved-clip confirmation](ASTRA_CONFIRMATION.md) tests that selected
policy without retuning: six extra anchors are removed, the missed-unit lower
bound remains ten, and the graph rejects three wrong verified pair claims.
Type agreement is 49/57 eligible event records, including 0/2 unknown; unique-unit
class agreement improves from 68/86 to 73/86. The separate
[confirmation dashboard](traffic_review_runs/astra_confirmation_combined_v2/dashboard_review.json)
retains the original 675-event baseline and contains its own 669-event scenario.
The [recovery experiment](RECOVERY_EXPERIMENTS.md) does not authorize new count
additions. The [new-acquisition test](LIVE_VALIDATION.md) uses a separate
three-minute capture from the same camera. It confirms two fewer extra records
with no increase in the missed-unit lower bound of five. A frozen shape/context
extension gives the same 16/17 eligible type score as direct Gemma while using
41 rather than 20 type requests, so that extra stage is not adopted. There are
no reference-unknown vehicles in the new sample; its bus exposes a separate
three-choice taxonomy limit. Its 36-event source ledger and 34-event scenario
are kept separate from the archive. Sixty review tests and three client tests
pass, and detector GPU job 8760027 has been released.

The subsequent [whole-unit type experiments](WHOLE_UNIT_TYPES.md) add explicit
bus/motorcycle support without changing the old three-class benchmark. Generic
Gemma region enlargement regresses. Qwen and JEV both classify the ten accepted
candidate groups correctly across reused samples; one bus supplies the gain
from 26/30 to 27/30 distinct units on the new acquisition. The next frozen
candidate uses JEV only for grouped whole-unit type review, with ordinary Gemma
and pair decisions retained. This is development evidence, not a new held-out
pass, and it does not repair unknown preservation or false triggers. The later
prospective test on another 180 seconds rejects automatic count changes: one
accepted car merge increases the missed-unit lower bound from three to four.
JEV changes no class result and fails to flag the mixed identity. The
[audited report](traffic_review_runs/whole_unit_holdout_report_v4.json) records
92 model HTTP requests and seven Astra tasks, with 68 review and three client
tests passing. Both GPU allocations are released. The original and experimental
ledgers remain separate; no failed merge is removed after seeing its reference.

## Identity guard: matched source-view experiment

The next development candidate uses **Qwen to check identity before applying a
proposed merge**. Ordinary Gemma type suggestions and the existing pair/graph
stages remain the baseline. A predeclared JEV check on saved event anchors is the
alternative for the next prospective trial. Neither is accepted for automatic
updates from this reused-data experiment.

The [frozen experiment inputs](traffic_review_data/bridge_identity_v1/inputs.json)
include every final same-unit answer from four earlier comparisons: 26 pairs,
including 18 supporting pairs in actually accepted components and eight controls
from rejected components. Selection uses candidate decisions and source ledgers,
without reference labels. All footage and references have already been used,
so the trial is development work. There are 23 evaluable relations: 18 same-unit,
four different-unit and one containing a nonvehicle anchor. Three relations lack
an eligible reference. Pair observations are correlated within traffic units.

All three backends see the same inputs within each condition, with the same
identity prompt template and choice order across conditions. The saved-anchor
condition reuses the four existing event images. The bridge tool retrieves four
actual frames spanning both event times, or nearby outside context for very short
gaps, then crops the fixed road region [100,140,460,440]. Crosses mark only their
own event-time anchors. It does not invent an object track or image detail. The
source-view metadata changes with the frames; this comparison changes time
sampling and crop together, and does not isolate cropping alone. The
[paired-input audit](traffic_review_data/bridge_identity_v1/paired_input_audit.json)
checks identical image hashes and prompts across backends.

| Backend and view | Exact relation /23 | True same-unit retained /18 | Wrong same-unit claims /5 negative relations | Applied true edges retained /17 |
| --- | ---: | ---: | ---: | ---: |
| Gemma, saved anchors | 19 | 18 | 4 | 17 |
| Gemma, bridge crop | 19 | 17 | 3 | 16 |
| Qwen, saved anchors | 19 | 18 | 4 | 17 |
| **Qwen, bridge crop** | **20** | **17** | **1** | **17** |
| JEV, saved anchors | 20 | 18 | 3 | 17 |
| JEV, bridge crop | 18 | 17 | 3 | 17 |

Qwen's bridge views correct two different-vehicle relations but lose one genuine
same-unit relation in an already rejected component. They also stop calling the
nonvehicle relation same-unit, but incorrectly call it different vehicles; this
is not successful false-trigger classification. The remaining wrong same-unit
answer belongs to a component already rejected by the graph. JEV on saved
anchors preserves all evaluable true pairs and corrects the applied car error,
but retains more wrong same-unit answers among the broader controls. These
tradeoffs justify retaining it as a prospective alternative.

The application rule tests every supporting edge of an original accepted group.
If any answer is not same-unit, the whole original group is rejected. Previously
rejected groups cannot become newly accepted. This matters: a verifier must not
silently revive a conflicting group while removing another edge. Tests and all
24 replay exports check that property. They retain original model-call and
request accounting when adding the extra review stage.

| Reused v4 acquisition, 47 reference vehicles | Before identity guard | Qwen bridge guard | JEV saved-anchor guard |
| --- | ---: | ---: | ---: |
| Counted anchors | 45 | 46 | 46 |
| Missed-unit lower bound | 4 | 3 | 3 |
| Extra-anchor lower bound | 2 | 2 | 2 |
| Known wrong merged groups | 1 | 0 | 0 |

Both candidates restore the lost car while preserving all three legitimate
duplicate removals in this acquisition. They leave counts and missed/extra
bounds unchanged in the other three comparisons. The 17 retained true edges
represent 12 accepted physical-unit groups, not 17 independent vehicles. Gemma's
bridge condition instead restores an additional redundant truck anchor, leaving
three extras. Its total of 47 happens to match the reference while still hiding
three misses and three extras.

Class agreement in the latest acquisition becomes 36/43 unambiguously represented
units instead of 34/41 because the separate cars can be scored again. There were
**no new type-model decisions** in this experiment. This is not a new class
accuracy improvement, an original 32-case result, or absolute-speed validation.
The false pavement anchor and the separate bus-class error remain.

The selected [Qwen replay output](traffic_review_runs/bridge_identity_qwen_bridge_roi_v1_live_v4/combined/dashboard_review.json)
and [JEV alternative](traffic_review_runs/bridge_identity_jev_saved_anchors_v1_live_v4/combined/dashboard_review.json)
remain experimental, with source evidence and immutable prior ledgers. The
[audited comparison](traffic_review_runs/bridge_identity_report_v1.json) records
**156 new HTTP requests**, 52 per backend, and 78 actual bridge retrievals.
No new Astra or human annotation was needed. Each condition uses 18 calls on the
proposed application route and eight additional diagnostic controls. For the
latest acquisition the selected route adds five calls to the 89 saved ordinary
type/pair calls, for 94 selected-stage requests; this is an assembly of saved
stages, not a newly timed complete pipeline.

Median per-pair latencies are 1.05/0.98 seconds for Gemma saved/bridge, 8.80/6.18
for Qwen, and 6.30/3.92 for JEV. Qwen and JEV use the same local four-RTX-A4000
server, while Gemma is the lab endpoint; these are not hardware-normalized
comparisons. JEV uses the decision adapter and Qwen the checkpoint's base-chat
path. Server startup is excluded. GPU job 8760808 was released after 15:06;
all four inference steps completed normally. Seventy-one review tests and three
client tests pass. Original data and earlier dashboards are unchanged.

The [next identity-guard policy](traffic_review_data/identity_guard_policy_v1/frozen_policy.json)
is frozen with code, the selection-report snapshot and the paired-input audit.
It prioritizes fewer wrong merge answers while retaining the measured true
applied groups. A fresh test must compare it with the predeclared JEV alternative
before any automatic count update. That prospective trial is reported below.
Unknown types, missed vehicles, false triggers,
lane errors and the original missing 32-case target remain separate requirements.

## Prospective identity-guard test: no additional benefit

The next acquisition tests the previously frozen Qwen bridge guard and the
predeclared JEV saved-anchor alternative without retuning. Both fail the source
identity requirement. Each preserves two genuine same-unit pairs but also calls
two pavement/vehicle pairs same-unit. Neither changes the original Gemma result;
the extra identity stage is not accepted on this evidence.

The [plan](traffic_review_data/guard_holdout_v5/pre_acquisition_plan.json) predates
capture of the next contiguous 180.0003 seconds from camera 403028. Its segments
do not overlap earlier acquisitions. The pose check passes with 166 inliers and
0.187 px maximum control shift. Astra first enumerates the full clip without
detector proposals, then associates all 32 source event anchors without candidate
answers. Three reused reviewers handle disjoint windows; their previous context
is declared. This is an Astra model reference, not human ground truth. It contains
29 vehicles: 22 cars and seven trucks, with no unresolved crossing or uncertain
type. No human review was requested.

| Condition | Counted anchors | Missed-unit lower bound | Extra-anchor lower bound | Invalid accepted identity groups | Selected-route HTTP requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic source | 32 | 2 | 5 | 0 (no merges) | 0 |
| Gemma types and verified pairs | 28 | 2 | 1 | 2 | 42 |
| Plus Qwen bridge guard | 28 | 2 | 1 | 2 | 46 |
| Plus JEV saved-anchor guard | 28 | 2 | 1 | 2 | 46 |

The two invalid groups join pavement anchors `B:live_v5:56` and
`B:live_v5:202` to physical vehicles. Both false anchors remain canonical records,
with real vehicle records suppressed beneath them. A third pavement anchor,
`B:live_v5:176`, also remains counted. The aggregate count improves partly because
the association scorer can find the real vehicle among each group's members.
That does not validate the canonical source identity. There are no mixed groups
containing two different known real vehicles in this sample; the older mixed-unit
check alone would miss these nonvehicle relations. The new report explicitly
audits them, so an apparently improved total cannot pass identity acceptance.

A separate [Astra countercheck](traffic_review_data/guard_holdout_v5/live_v5/pair_countercheck/astra_identity_check.json)
agrees on both pavement/vehicle relations. That reviewer had inspected the middle
window, not these targets, and saw neither candidate decisions nor their prior
associations. These two cases were selected after disagreement and are diagnostic
checks, not additional independent benchmark observations. The frozen reference
and every model answer are retained.

Gemma's unchanged three-choice type prompt agrees on **17/19** evaluable event
records: 10/12 cars and 7/7 trucks. Three additional requested records are pavement
anchors and remain explicitly unscored for vehicle type. Among seven evaluable
already-definite records, agreement falls from 7/7 to 6/7; among 12 initially
uncertain records it rises from 0/12 to 11/12. On the same 25 unambiguously
represented traffic units, class agreement rises from 16/25 to 22/25, with seven
improvements and one regression. Neither guard adds type calls or changes those
results. This acquisition cannot test unknown preservation or bus coverage.

Lane agreement is 24/25 on the selected scenario's unambiguously matched units;
the median absolute crossing-time difference from Astra is 0.027 s. Two groups
whose canonical anchors are pavement do not receive lane, class or timing credit.
Eight source-derived speed estimates remain provisional, with a median of
64.52 mph; no independent speed reference is available. The experimental flow
is approximately 560 vehicles/hour across all lanes, computed from 28 counted
anchors and the actual duration, not asserted to be the true traffic flow.

The [audited report](traffic_review_runs/guard_holdout_report_v5.json) records
**50 actual new HTTP requests**: 22 Gemma type calls, 20 Gemma pair calls, four
Qwen calls and four JEV calls. Selected-route totals share the same saved base
stages; they are not separately timed full pipelines. Seven Astra tasks cover
three enumeration windows, three associations and one two-pair countercheck.
Median case latency is 1.01 s for Gemma types, 1.89 s for its pair procedure,
6.31 s for Qwen and 6.46 s for JEV. Qwen's first call takes 20.23 s, including
kernel warmup; it is retained in the measurements. Startup is separate and
hardware differs between the remote Gemma endpoint and local Qwen/JEV server.

The source-only wrapper verifies all frozen dependency hashes and four core
function ASTs. Ten prior case/condition checks reproduce identical prompts,
choice orders and image bytes. A failure-injection check confirms that a failed
retrieval is counted, rejects its whole group, and does not omit later cases.
Seventy-one review tests and three client tests pass. Detector job 8761032
completed in 29 seconds; server job 8761051 was deliberately released after
4:29, with both inference steps completed successfully.

The [Qwen dashboard](traffic_review_runs/guard_qwen_combined_v5/dashboard_review.json),
[JEV dashboard](traffic_review_runs/guard_jev_combined_v5/dashboard_review.json)
and [unguarded comparison](traffic_review_runs/guard_holdout_direct_v5/dashboard_review.json)
preserve baseline events, evidence, request accounting and explicit unvalidated
status. This failure is retained, with no runtime-policy promotion or editing of
earlier outputs. The next development problem is verifying that an anchor belongs
to a physical vehicle before treating it as an identity link. Source misses,
unknown types and lane errors remain separate gaps. The missing original 32-case
test is not replaced by this acquisition. All work remains local.

## Anchor grounding: boxes, masks and selective conflicts

The next tool experiment tests whether a source anchor lies on predicted vehicle
pixels, rather than merely near a rectangular detection. Requiring positive
mask support for every group member is rejected: it loses five of six genuine
duplicate groups. A subsequent **selective box/mask conflict** rule is retained
as a development candidate. It identifies three of five reference nonvehicle
anchors, flags none of 110 reference vehicle-body anchors, and preserves all six
genuine groups. This candidate was selected after inspecting reused results.
Its subsequent prospective test, reported below, fails overall identity acceptance.

The [frozen inputs](traffic_review_data/anchor_grounding_v1/inputs.json) contain
all 117 source events from acquisitions v3, v4 and v5. Preparation reads source
ledgers, not reference labels. The later Astra association score contains 110
vehicle-body anchors, five nonvehicle anchors and two unresolved anchors. The
110 records include 91 fronts and 19 later parts; repeated anchors can belong to
the same vehicle. These are not 110 independent vehicles. All three acquisitions
and their references have already been used, including the recently completed
v5 test. No new Astra or human review was requested for this development replay.

The tool uses the official [YOLO11 segmentation model](https://docs.ultralytics.com/models/yolo11/)
with the existing pinned Ultralytics 8.3.200 environment. A segmentation result
contains masks as well as boxes; see the [task documentation](https://docs.ultralytics.com/tasks/segment/).
The exact `yolo11s-seg.pt` asset comes from the upstream v8.3.0 release and has
local SHA-256 `1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3`.
The publisher API supplied no digest, so this hash records the downloaded bytes
rather than claiming independent publisher verification. No dependency upgrade
was needed.

Each event supplies one unannotated nearest actual source frame. The paired views
are the original 640×480 image and a native road crop [100,140,460,440]. Both use
input size 960, confidence 0.10, NMS IoU 0.55, vehicle classes, FP16 on CUDA and
native-resolution masks. Crop-boundary detections are excluded in the crop view.
Boxes and masks from the same inference are compared at the same rounded source
pixel, with predeclared zero- and three-pixel tolerances. All eight conditions
are retained; the primary condition was full-image mask support within three
pixels. Saved mask arrays reproduce every reported distance.

| Support condition | Vehicle-body anchors supported /110 | Nonvehicle anchors supported /5 | True duplicate groups retained /6 |
| --- | ---: | ---: | ---: |
| Full-image box, 0 px | 88 | 3 | 1 |
| Full-image mask, 0 px | 87 | 0 | 1 |
| Full-image mask, 3 px, predeclared primary | 88 | 2 | 1 |
| Road-crop mask, 3 px | 31 | 1 | 0 |

The all-member-support replay only withholds original groups; it never adds a
group or deletes an unsupported event. In the primary condition it raises
extra-anchor lower bounds from 3 to 5 on v3, 2 to 5 on v4, and 1 to 4 on v5.
Missed-unit lower bounds remain 5, 3 and 2. The lower false-anchor support does
not compensate for losing genuine duplicate suppression. This failed rule and
all 24 experimental dashboards remain in the
[matched experiment report](traffic_review_runs/anchor_grounding_report_v1.json).

The later candidate distinguishes three states. A mask within three source
pixels supplies `body_supported`. A box within three pixels with no mask within
three supplies `spatial_conflict`. Otherwise the result is `unresolved`, including
tool errors or absent detections. An unresolved result supplies no new identity
proof and does not exclude a vehicle. This preserves the 22 reference body
anchors missed by segmentation rather than treating those misses as negatives.

For a spatial conflict, the candidate first withholds any whole previously
accepted group containing that anchor, then proposes `false_trigger` only for the
conflicting record. Other members remain separate. Previously rejected groups
cannot become newly accepted. This is still an unvalidated model-derived
proposal: a mask error could reject a real vehicle on different footage.

The rule flags `B:live_v4:101`, `B:live_v5:56` and `B:live_v5:202`, all nonvehicle
anchors in the retained Astra references. The two other nonvehicle anchors lie
within one or two pixels of a mask and are missed. Neither unresolved reference
is flagged. [Source images and predicted contours](traffic_review_runs/anchor_grounding_v1/spatial_conflicts.png)
show the exact marked positions; these display annotations were added after
inference and were never model inputs.

| Acquisition | Prior counted anchors → candidate | Missed-unit lower bound | Extra-anchor lower bound | Invalid retained identity groups → candidate |
| --- | ---: | ---: | ---: | ---: |
| v3 | 34 → 34 | 5 → 5 | 3 → 3 | 0 → 0 |
| v4 | 46 → 45 | 3 → 3 | 2 → 1 | 0 → 0 |
| v5 | 28 → 28 | 2 → 2 | 1 → 1 | 2 → 0 |

These comparisons retain the prior Gemma types/pairs and Qwen bridge guard. On
v5 the count stays at 28, but the canonical records become actual vehicle
anchors rather than pavement. Class agreement becomes 24/27 instead of 22/25
because those two identities can be scored again. On the same 25 units it stays
22/25: **there are no new type-model decisions**. The one remaining v5 extra,
the source misses, uncertain classes and lane errors are not fixed. All proposed
false triggers have their provisional speed removed; no absolute-speed accuracy
is established.

The [post-hoc candidate report](traffic_review_runs/anchor_contradiction_report_v1.json)
and separate [v5 candidate dashboard](traffic_review_runs/anchor_contradiction_v5_v1/combined/dashboard_review.json)
retain evidence and their experimental status. The next
[frozen policy](traffic_review_data/anchor_contradiction_policy_v1/frozen_policy.json)
records the model bytes, dependencies, core function ASTs, selection evidence
and the unchanged upstream identity policy. It specifies a new contiguous
360-second acquisition before any promotion, with task-specific count, identity,
false-trigger and duplicate-retention checks. A test with no eligible nonvehicle
coverage must be reported as inconclusive for false-trigger performance.

The experiment used **234 local image inferences and zero new model HTTP
requests**. The selected full-image route would use 117 local inferences for
these 117 events; the other view is an experimental control. Median measured
case time was 0.078 s for both views combined, excluding startup; this is not
an end-to-end production throughput measurement. GPU job 8761156 completed in
31 seconds and released its allocation. Seventy-seven review tests and three
client tests pass, including source-grid mapping, box/mask differences,
crop-boundary rejection, unresolved-state behavior and whole-group accounting.
Earlier reports, policies and dashboards are preserved. No upload, push or
deployment occurred; the broader objective remains active.

## Prospective anchor test: partial repair, identity acceptance fails

The frozen selective-conflict rule has now been tested on a **new contiguous
360.002-second acquisition** from the same camera. It correctly excludes one
false anchor and retains all four genuine groups accepted upstream, but leaves
another pavement/vehicle identity link in place. The full count/identity/false-trigger
acceptance therefore **fails**. No policy is promoted or source label overwritten.
The [complete report](traffic_review_runs/anchor_holdout_report_v6.json),
[integrity receipt](traffic_review_runs/anchor_holdout_integrity_v6.json) and
[experimental dashboard](traffic_review_runs/anchor_holdout_combined_v6/combined/dashboard_review.json)
retain this result alongside previous failures.

The selection policy and acquisition plan preceded capture. Video SHA-256 is
`b1cd703e771c4dc7b48303ad426c62c35102dca00d9118bfaa9590ecad73b2df`.
Its 72 transport segments do not overlap prior captures. Camera-pose checks pass
with 156 inliers and maximum displacement 0.231 pixels; the stream's true capture
wall clock is not independently verified. Source-only wrappers were checked
against frozen functions and a saved 32-event replay before test inference;
those events are unrelated to the missing original 32-case type benchmark.
No prompt, threshold, selection or runtime function was tuned on this acquisition.

Three Astra reviewers independently enumerate two-minute windows before seeing
detector proposals or candidate answers. They find **54 vehicles: 36 cars,
16 trucks, one bus and one uncertain vehicle**, with no unresolved count segments.
A separate association pass covers all 58 source events: 54 vehicle-body records
and four reflections. Body records include repeated views of the same vehicle;
they are not 54 detected unique units. These are Astra model references, not
human ground truth. Two later outcome-selected diagnostics by reviewers from
other windows confirm the repaired anchor and the remaining invalid pair.
They do not replace the primary scores.

| Condition | Counted records | Missed-unit lower bound | Extra-record lower bound | Invalid retained identity groups |
| --- | ---: | ---: | ---: | ---: |
| Automatic source | 58 | 5 | 9 | 0 |
| Gemma types and verified pairs | 52 | 5 | 3 | 2 |
| Plus Qwen bridge guard | 52 | 5 | 3 | 2 |
| Plus selective mask conflict | 52 | 5 | 3 | 1 |

Gemma accepts four genuine duplicate groups and two pavement/vehicle links.
Qwen accepts all six, adding six requests without an observed improvement.
The mask rule identifies `B:live_v6:104`, withholds its group with truck anchor
`114`, excludes only `104`, and restores the real truck record. Count stays
unchanged because that physical record returns as the false canonical record
is removed. The other invalid group, anchors `211` and `212`, links reflected
headlights with the side of a bus. A separate source-only Astra diagnostic agrees
that these are not two vehicle anchors. Aggregate matching conceals this failure.

Segmentation detects **1/4 reference false anchors**, with **0/54 vehicle-body
records excluded**. One other false anchor has mask support and two are unresolved.
Thirteen genuine body anchors are also unresolved; preserving them avoids
treating missing segmentation as proof of a false event. All four accepted true
groups survive, but the upstream verifier had already rejected one other true
duplicate. This rule creates no additional groups.

Gemma reviews 44 type records, including 27 already-definite source classes.
Forty are eligible for the original three-choice score; three nonvehicle targets
and the bus are unscored. Agreement is **36/40**: 19/22 passenger-car records,
17/17 truck records and **0/1 unknown**. The uncertain vehicle is labeled truck.
Records may repeat a vehicle. Among 23 eligible already-definite records,
agreement falls from 22/23 to 20/23: three correct car labels become truck and
one old error is corrected. This does not justify automatically replacing all
definite source labels.

The final ledger has 48 unambiguous unique-unit matches, with class agreement
43/48 and lane agreement 46/48. On the same 48 units, automatic class agreement
was 35/48. The mask stage adds no type decisions: its same 47 unambiguous units
remain 42/47; restoring the truck's physical identity adds the other scored unit.
Absolute crossing-time differences versus Astra's front-crossing estimates have
median 0.030 s, p95 0.201 s and maximum 0.302 s on these 48 units. Missed units
and the invalid canonical identity receive no timing or class credit.

The scenario's 52 records imply 520 vehicles/hour across all lanes over the
measured duration; this remains an experimental flow estimate. Nine speeds
remain provisional, with median 69.84 mph and no independent speed or distance
reference. The excluded record has no retained speed. Neither absolute-speed
accuracy nor automatic dashboard updates are validated.

There are **100 actual HTTP requests**: 44 Gemma type decisions, 50 Gemma pair
operations and six Qwen guards. All complete without errors or unbound attempts.
Median case times are 0.970 s, 1.629 s and 6.231 s respectively; pair cases may
contain multiple operations. The mask tool performs 58 local image inferences,
median 0.043 s each excluding startup. Eight Astra tasks comprise three window
enumerations, three association passes and two selected diagnostics. Internal
Astra token use and dollar cost are not exposed. JEV is not rerun because the
frozen route selects Qwen; previous comparisons do not imply a new JEV result.

Detector job 8761399 completes in 42 seconds and mask job 8761409 in 14 seconds.
Server job 8761433 is deliberately released after 3:59, with its 45-second
inference step completed successfully. The report checks 516 model-input or
mask evidence files, native mask measurements, frozen hashes and complete HTTP
journals. The original 32-case target remains unevaluated. Unknown preservation,
source misses, false identities and lane errors still prevent closing the
broader objective. All work remains local.

## Exact-anchor crop: JEV presence candidate

The next development experiment isolates spatial attention. Every one of the
58 source events from the completed v6 acquisition is reviewed by Gemma, Qwen
and JEV in two paired conditions: the exact event frame alone, or that identical
frame plus an actual 160×160 crop centered on the source point. The crop condition
is declared primary before inference. Both views retain the same timestamp;
there are no later frames, learned enhancement or generated body pixels. A broken
cross leaves the center 5×5 source pixels uncovered. All prompts and option orders
are identical across paired views and backends.

The seven choices separate passenger car, truck, bus, motorcycle, visible vehicle
of unknown type, nonvehicle, and unresolved physical presence. This separates a
type abstention from a claim that the point is on pavement. JEV's supplied choice
probabilities are not treated as calibrated confidence. The 54 body records
include repeated views of vehicles and are not 54 independent detected units.
This acquisition and its Astra references are explicitly reused for development.

| Backend and view | Type agreement on the same 40 eligible old records | Reference nonvehicles identified /4 | Real-body records called nonvehicle /54 |
| --- | ---: | ---: | ---: |
| Gemma, exact full frame | 15 | 1 | 31 |
| Gemma, full frame + crop | 30 | 1 | 7 |
| Qwen, exact full frame | 14 | 3 | 32 |
| Qwen, full frame + crop | 36 | 3 | 1 |
| JEV, exact full frame | 13 | 2 | 31 |
| JEV, full frame + crop | 33 | 4 | 0 |

The existing four-frame Gemma type baseline is **36/40**. The crop helps each
point-review backend substantially, but no new type route beats that stronger
baseline. Gemma with the crop preserves the single reference-unknown type while
losing other correct classes; Qwen and JEV do not preserve it. Their raw failures
remain in the [matched comparison report](traffic_review_runs/anchor_point_report_v1.json).

JEV with the crop does supply a promising **presence-only** role: it identifies
all four nonvehicle anchors and all 54 physical-body records on this reused
sample. That role is selected after the comparison, not prevalidated. A separate
[candidate replay](traffic_review_runs/anchor_point_candidate_report_v2.json)
retains the existing Gemma types and verified pairs plus Qwen identity guard.
It withholds any entire accepted group containing a JEV `nonvehicle` proposal,
then excludes only that source record. Other JEV type answers are not applied;
unknown, unresolved and errors cannot remove a count.

| v6 replay condition | Counted records | Missed-unit lower bound | Extra-record lower bound | Invalid retained identity groups |
| --- | ---: | ---: | ---: | ---: |
| Gemma + Qwen parent | 52 | 5 | 3 | 2 |
| Earlier mask candidate | 52 | 5 | 3 | 1 |
| New JEV point-presence candidate | 50 | 5 | 1 | 0 |

All four accepted genuine duplicate groups survive. The false anchors `62`,
`104`, `211` and `285` are excluded; the real truck and bus records suppressed
under two false canonical anchors return. Final unique-unit agreement is 43/49
for class and 47/49 for lane. On the same 47 previously unambiguous units, class
agreement stays 42/47: there are no new type decisions in this replay. Nine speeds
remain provisional. Five source misses, one remaining duplicate, the uncertain
type and two lane errors remain. This result does not establish automatic-update
acceptance or replace the failed prospective v6 result.

The [candidate dashboard](traffic_review_runs/anchor_point_jev_candidate_v2/combined/dashboard_review.json)
retains evidence and unvalidated status. An initial replay inherited a mask-guard
description from reused group-withholding code. The corrected v2 attributes it
to point-model decisions; event scenarios and scores are exactly unchanged.
The earlier derived artifact remains available with an explicit supersession
receipt. This correction makes no new model request.

The six matched runs use **348 actual HTTP requests** and 174 actual local-crop
retrievals, with zero case errors or unbound requests. No new Astra or human
review is performed. The selected JEV crop condition has median case time 3.441 s;
Qwen crop takes 5.619 s and Gemma crop 0.698 s on their measured backends. The
candidate's selected prior and new operations total 158 requests for this
six-minute workload; this is a composition of saved runs, not a newly timed
end-to-end service.

A separate source-selected one-case Qwen protocol probe enables the local
model's thinking mode, which prior Qwen comparisons explicitly disabled. It
returns a valid final decision in 109.97 s using 303 completion tokens. Its answer
matches the existing answer on that case. This proves protocol availability,
not a quality gain, and does not change any of the 348 matched results. Including
the probe, this stage makes **349 new HTTP requests**. Raw receipts are preserved
in [the probe run](traffic_review_runs/anchor_reasoning_probe_v1/config.json).

All 58 original frames are independently redecoded and match their stored pixels
and source IDs. The report reconstructs all crop/marker pixels and checks 522
rendered evidence files, identical image bytes across models, frozen code and
request journals. Three focused coordinate/provenance tests pass. GPU job
8761623 is deliberately released after 22:23; the comparison and probe steps
both complete successfully. See the [integrity receipt](traffic_review_runs/anchor_point_integrity_v1.json).

The separate [lane diagnosis](traffic_review_runs/lane_source_diagnostic_v6.json)
finds that both remaining lane errors are unbound motion events marking upper
cab features after the front crossed. They are late by 0.194 s and 0.302 s and
have no nearby existing detector-track candidate. Recovering a physical front
bracket is needed before changing lane or time; reference lane labels are not
copied into runtime outputs. Before selecting a new operational policy, the JEV
presence route still needs regression on earlier complete source cohorts and
then a frozen test on a new acquisition. The original 32-case and independent
speed-reference gaps remain. Nothing is uploaded, pushed or deployed.

## JEV presence regression: real-part exclusion rejects the rule

The selected JEV exact-frame-plus-160-pixel-crop route is now applied unchanged
to **every event in the three earlier acquisitions: 117 records**. The prompt,
option order, native crop rendering and client are the same as the v6 comparison.
The source-only adapter redecodes all 117 original frames and verifies identical
source IDs and PNG hashes. Before inference, its generic accounting wrapper
replays all 58 v6 event scenarios and aggregates exactly. These are complete
reused development cohorts, not another independent test.

The [regression report](traffic_review_runs/point_presence_regression_report_v1.json)
records **4/5 known nonvehicle anchors identified**, **1/110 physical-body
records wrongly called nonvehicle**, and both unresolved-reference records called
vehicles. All six prior genuine duplicate groups survive. The predeclared check
against excluding physical-body records fails, so the direct deletion rule is
rejected despite lower aggregate count error.

| Cohort | Counted records, parent → candidate | Missed-unit lower bound | Extra-record lower bound, parent → candidate | Real-body records excluded |
| --- | ---: | ---: | ---: | ---: |
| v3 | 34 → 33 | 5 → 5 | 3 → 2 | 1 |
| v4 | 46 → 45 | 3 → 3 | 2 → 1 | 0 |
| v5 | 28 → 27 | 2 → 2 | 1 → 0 | 0 |

The v3 error is `B:live_v3:-9`, a later part of the same truck already represented
by `B:live_v3:-7`. Removing it happens to remove a duplicate count; this does not
make its `nonvehicle` label correct. A separate Astra reviewer, viewing this
window for the first time and without candidate or primary-reference answers,
inspects the original frame and temporal evidence. The reviewer associates the
point with the blue trailer's rear wheel/lower edge, with moderate point-boundary
confidence, and identifies one physical truck. The
[diagnostic and archived pixels](traffic_review_runs/point_presence_diagnostic_v3_minus9_astra.json)
support the original association; no primary label or score is replaced.
This one outcome-selected diagnostic is not an independent validation sample.
The same cohort's sole known nonvehicle is missed by JEV.

In v5, both pavement/vehicle groups are withheld and their physical members
return. Unique-unit class agreement changes from 22/25 to 24/27 because those
units become unambiguous; it remains **22/25 on the same old units**. No JEV type
prediction is applied. Across all three cohorts, same-unit class agreement stays
84/98. The candidate dashboards remain unvalidated experimental overlays.

Including the v6 selection data, the four reused cohorts have 8/9 nonvehicle
anchors identified and 1/164 physical-body records wrongly excluded. These
combined figures are development results, not held-out accuracy. Single-frame
point membership cannot by itself authorize deleting a vehicle event. Any
future replacement needs temporal event/part association, with unresolved
evidence retaining the event, and must pass a newly frozen test.

This regression uses **117 HTTP requests, 117 actual crop operations and one
Astra diagnostic task**, with zero case errors or incomplete requests. The report
reconstructs all 234 rendered input images from source pixels. The per-cohort
median JEV case time is 3.47–3.49 seconds. GPU job 8761835 is deliberately released
after 11:55; its inference step completes successfully. See the
[integrity receipt](traffic_review_runs/point_presence_regression_integrity_v1.json).
No human review, new independent acquisition, automatic-update acceptance or
original-32 result is claimed. All artifacts remain local.

## Conditional presence confirmation: single-frame check beats temporal extension

The following is the preserved development selection. Its claims about correct
false-event deletions and invalid groups are superseded by the
[complete event/trajectory audit](#earlier-cohort-trajectory-audit-the-presence-selection-basis-is-withdrawn).

The next experiment routes **all nine error-free JEV deletion proposals from
the complete 175-event v3–v6 source cohorts**. Selection reads saved model
outputs, not Astra labels. Gemma, Qwen and JEV each answer the same three-choice
question: physical vehicle part, nonvehicle, or unresolved. Every backend has
two matched conditions: the existing full anchor and native crop, or those
identical images plus three actual native crops at -0.3, +0.3 and +0.6 seconds.
The extra panels are fixed road regions, not generated tracks. The prompt and
choice order are identical across views and models. This separates the changed
question from the value of retrieving video evidence.

| Confirmer | Correct old nonvehicle proposals retained /8, anchor only | With temporal crops /8 | Real trailer-part record retained |
| --- | ---: | ---: | --- |
| Gemma | 0 | 1 | Both views |
| Qwen | 6 | 6 | Both views |
| JEV | 8 | 7 | Both views |

JEV with the **anchor-only confirmation** corrects the trailer-part mistake and
retains all eight correct deletion proposals. Temporal JEV instead associates
the pavement target `B:live_v6:62` with a physical vehicle, losing a correct
exclusion. Qwen's nine answers are identical across conditions. These results
do not support adopting the extra temporal retrieval in this route. They also
do not make two answers from one model independent evidence.

The selected development candidate keeps ordinary Gemma types and verified
pairs, plus the existing Qwen identity guard. JEV first reviews every source
point; only its `nonvehicle` proposals receive the second JEV question. A record
is proposed for exclusion only when both answers are error-free `nonvehicle`.
Other answers and errors retain the record. Entire accepted groups containing
confirmed false anchors are withheld; no previously rejected group is activated.
Type answers from these presence stages are never applied.

| Cohort | Counted records, parent → selected replay | Missed units, parent → replay | Extra records, parent → replay |
| --- | ---: | ---: | ---: |
| v3 | 34 → 34 | 5 → 5 | 3 → 3 |
| v4 | 46 → 45 | 3 → 3 | 2 → 1 |
| v5 | 28 → 27 | 2 → 2 | 1 → 0 |
| v6 | 52 → 50 | 5 → 5 | 3 → 1 |

All counts of missed/extra units are identity-aware lower bounds. Across the
four reused cohorts, the candidate retains all **10 genuine duplicate groups**,
removes all four known invalid groups, and excludes **0/164 physical-body records**
and **0/2 unresolved-reference records**. It identifies **8/9** source nonvehicles;
the v3 false trigger missed upstream never enters the confirmation route. The
whole-cohort denominator is retained. Class agreement on the same 145 previously
unambiguous units remains 126/145. Thirty-nine speeds remain provisional.

The [full report](traffic_review_runs/negative_confirmation_report_v1.json)
contains all six conditions, raw answers, source provenance and 24 separately
audited candidate dashboards. This is post-hoc selection on reused data, not
independent acceptance. The comparison makes **54 new HTTP requests**, with zero
case errors or incomplete attempts, and 27 actual three-frame retrievals. The
selected confirmation's median case time is 3.253 seconds. Its saved-policy replay
uses 479 operations across all four cohorts, including retained type/pair stages,
175 initial presence calls and nine confirmations; it is not a newly timed
end-to-end service. No new Astra task is needed for this reused-reference stage.

The report independently redecodes 36 distinct original frames and reconstructs
135 rendered model inputs, verifying identical paired anchor pixels and identical
temporal images across backends. An initial reporting attempt named the v6
combined ledger as its type source. The report now resolves that ledger's recorded
raw Gemma source; frozen inference manifests and all raw answers remain unchanged.
The incomplete first replay is retained separately; the complete replay uses v2
artifact names. GPU job 8761962 is deliberately released after 6:32, with its
client step completed. See the [integrity receipt](traffic_review_runs/negative_confirmation_integrity_v1.json).

The [conditional JEV policy](traffic_review_data/presence_confirmation_policy_v1/frozen_policy.json)
is frozen before the next contiguous six-minute acquisition. Its
[prospective plan](traffic_review_data/presence_holdout_v7/pre_acquisition_plan.json)
requires blind Astra enumeration and source-event association, compares initial
JEV against conditional confirmation, and scores counts, false exclusions,
identity groups, class, lane/time and speed eligibility separately. That new
validation is now complete and fails the criteria, as reported below. The capture contains 360.068 seconds, 10,800 frames
at 640×480, with no segment overlap against prior acquisitions. Its background
pose check passes (maximum control-point shift 0.236 pixels). Original-32 acceptance, uncertain classes, missed vehicles
and independent speed evidence remain unresolved; all work stays local.

## Prospective conditional-presence test: confirmed deletion misses a real car

**Event-level scoring correction:** the point-based association scores in this
section are preserved historical results. The [complete trajectory audit below](#event-trajectory-audit-point-occupancy-is-not-event-validity)
supersedes their event-level count and false-trigger interpretation. Candidate
answers and the frozen primary enumeration are unchanged; JEV deletion still fails.

The frozen rule fails on the next six-minute acquisition, **v7**. Three Astra
reviewers enumerate disjoint source-video windows before seeing source proposals
or candidate answers, finding **96 vehicles**: 79 cars, 14 trucks and three
uncertain types. The reviewers have earlier different-clip context; these are
model references, not human ground truth. They refine all wide crossing brackets
using actual frames before separate, cross-window event association. All 96
final brackets span approximately 0.067–0.100 seconds. Initial annotations are
preserved, including one subsequently corrected lane assignment. No candidate
rule changes use this acquisition's labels.

Source processing produces **97 records**. Astra associates 94 with physical
vehicles, two with pavement, and leaves one body/road boundary unresolved.
Multiple records can belong to one vehicle; record and vehicle denominators are
reported separately. The [report](traffic_review_runs/presence_holdout_report_v7.json)
scores all five predeclared conditions:

| Condition | Counted records | Matched vehicles, optimistic | Missed vehicles, lower bound | Extra records, lower bound |
| --- | ---: | ---: | ---: | ---: |
| Automatic source output | 97 | 88 | 8 | 9 |
| Gemma types and verified pairs | 94 | 88 | 8 | 6 |
| Plus Qwen identity guard | 94 | 88 | 8 | 6 |
| Plus initial JEV presence | 91 | 86 | 10 | 5 |
| Plus conditional JEV confirmation | 93 | 87 | 9 | 6 |

All three accepted duplicate groups are genuine under the primary reference.
Qwen accepts all three and adds no observed correction. Initial JEV proposes
three deletions. Its second physical-part question restores `B:live_v7:234`
(primary reference: pavement) and `B:live_v7:537` (physical vehicle), while
confirming deletion of **`B:live_v7:-40`, a separate real car beside a blue
tractor**. The other reference pavement event, `B:live_v7:246`, is never routed
to confirmation. Thus final false-trigger detection is **0/2**, physical-record
exclusions are **1/94**, and misses increase from eight to nine compared with
the Gemma/Qwen parent. No unresolved-reference record is excluded. All three
true groups survive and no invalid group appears, but these successes do not
offset the real-car deletion. The policy is rejected for automatic updates.

A separate Astra reviewer, seeing this acquisition for the first time, checks
all three initial JEV deletion proposals using original frames and nine-frame
local sequences. Candidate answers and primary labels are withheld. This
[diagnostic](traffic_review_runs/presence_holdout_diagnostic_v7.json) agrees that
`-40` is a physical car, supporting the decisive failure. It leaves `234`'s
bumper/shadow boundary uncertain rather than confirming pavement, and agrees
that `537` is physical while leaving its van-like type uncertain instead of
truck. These disagreements remain explicit; primary references and scores are
not replaced. Selection uses candidate proposals, so this is an outcome-selected
diagnostic, not another independent test sample. Even treating `234` as unresolved
would leave the real-car exclusion and the missed pavement event `246`.

Gemma agrees on **45/53 eligible type records**: 31/35 cars, 14/16 trucks and
**0/2 unknown**. One of 54 requests is unscored because its source association is
unresolved. Routing includes 26 already-definite records; among the 25 eligible
ones, agreement falls from 23 to 20, with four regressions and one correction.
Across all 53 eligible records, agreement improves from 24 to 45. These records
can repeat vehicles. On the same 86 unambiguously matched vehicles, automatic
versus final class agreement improves from 61 to 75; adding JEV to the
Gemma/Qwen parent does not improve class agreement. Presence-stage type answers
are never applied. The unknown and already-definite regressions remain failures
to address, not reasons to limit checks to model answers of `unknown`.

The final candidate has lane agreement **85/86** on unambiguously matched
vehicles. Median absolute crossing-time difference from Astra is **0.033 s**
(95th percentile 0.167 s); 63/86 event times lie inside the cited reference
brackets. The export calculates per-lane flow over the actual 360.068-second
duration and retains **26 provisional speeds**. Neither model timing nor the
shared road calibration validates absolute speed. The [dashboard JSON](traffic_review_runs/presence_holdout_combined_v7/combined/dashboard_review.json)
retains the experimental scenario with automatic updates marked unvalidated;
the linked report records the failed acceptance. Official counts are unchanged.

This stage makes **254 actual candidate HTTP requests**: 54 type, 96 pair-stage,
three Qwen guard, 98 initial JEV attempts and three JEV confirmations. The first
point client is cancelled after 71 saved results, leaving one dispatch without
a saved response. The still-running server is checked and the unchanged client
resumes only the remaining 26 cases. Original result and journal prefixes are
preserved; the unanswered dispatch remains visible in the
[recovery receipt](traffic_review_runs/presence_holdout_point_v7/interruption_recovery.json).
There are 253 bound completed attempts, zero final case errors, and one documented
interrupted attempt whose completion and latency are unavailable to the client.
The cancellation cause is not established; accounting does not report an OOM.
Median completed case latency is 1.00 s for Gemma types, 1.64 s for pair review,
6.62 s for Qwen guard, 3.51 s for initial JEV and 3.43 s for confirmation.

Astra uses **10 task submissions**: three full-window annotations, three timing
refinements, three event-association follow-ups and one diagnostic. Internal
Astra token usage is not exposed. No human review is required. Detector job
8762094 completes; server job 8762243 is deliberately released after 14:07 and
its resumed client completes. The [integrity receipt](traffic_review_runs/presence_holdout_integrity_v7.json)
records 97 redecoded source frames, 200 verified point/confirmation input images,
27 reconstructed diagnostic panels, source and reference hashes, request
accounting and unchanged original outputs. A reporting-only fix accepts either
a single diagnostic montage object or a list; no model runtime, answer or
reference is changed. The original 32-case benchmark and independent absolute
speed validation remain unavailable. All artifacts stay local.

## Event trajectory audit: point occupancy is not event validity

The previous reference association conflated the exact marked pixel with the
whole source event. That makes its event-level false-trigger interpretation
incorrect. Two events labelled pavement, `B:live_v7:234` and `B:live_v7:246`,
each have a continuous detector trajectory following a real car. Those cars
were separately present in the frozen primary enumeration but had no assigned
source event. A third event, `B:live_v7:143`, has an uncertain lamp-edge pixel
but a recognizable vehicle trajectory. Pixel occupancy and vehicle-event
identity need separate reference fields.

Three Astra reviewers therefore audit **every one of the 97 events**, without
filtering to disputed or incorrectly predicted records. The source-only packet
adds three actual detector-observation or motion-time frames per event to the
original four-frame evidence. Automatic boxes and fixed road markers remain
explicitly unverified. Reviewers see the frozen primary vehicle enumeration for
association, but not old association answers or candidate outputs. Two reviewers
switch to windows they did not previously associate; the third discloses earlier
inspection of one event in its window. This is retrospective reference auditing
on the same footage, not a new independent acquisition or model-quality gain.

All 97 events can be associated with **90 distinct physical vehicles**. The
exact-point judgments are 86 physical, nine unresolved and two nonvehicle. The
two nonvehicle pixels belong to events whose trajectories represent real cars:
`234 → lv7p2-v005` and `246 → lv7p2-v006`. The lamp-edge event associates
`143 → lv7p1-v022`. These are the only changes to reference-unit associations.
The original 96-vehicle enumeration, types, old point annotations and all
candidate outputs remain byte-for-byte unchanged. One reviewer still finds
the van-like type of `537` unclear; the original truck reference is preserved
with that concern recorded.

| Unchanged candidate condition | Counted records | Matched vehicles | Missed vehicles | Extra records |
| --- | ---: | ---: | ---: | ---: |
| Automatic source output | 97 | 90 | 6 | 7 |
| Gemma types and verified pairs | 94 | 90 | 6 | 4 |
| Plus Qwen identity guard | 94 | 90 | 6 | 4 |
| Plus initial JEV presence | 91 | 87 | 9 | 4 |
| Plus conditional JEV confirmation | 93 | 89 | 7 | 4 |

These remain reference-based error bounds, not human ground truth. The pair
stage removes three duplicate records without losing a represented vehicle.
Qwen adds no observed correction. Initial JEV deletes three real vehicle
events; confirmation restores two and still deletes the car `-40`. Its earlier
deletion of `234` cannot be credited as a correct false-event removal merely
because the marked point is pavement. **There are zero confirmed whole-event
false triggers in this acquisition**, so whole-event false-trigger recall is
unmeasured, replacing the earlier misleading 0/2 claim. JEV automatic deletion
is still rejected because it adds a real-vehicle miss.

Gemma's unchanged answers now score **46/54 eligible type records**: 32/36 cars,
14/16 trucks and 0/2 unknown. The difference from 45/53 comes entirely from
making `143` eligible; there is no model improvement. Among 26 already-definite
records, baseline agreement is 24 and Gemma agreement 21; the same four
regressions and one correction remain. The Gemma/pair scenario has class
agreement 78/90 and lane agreement 89/90 at the distinct-vehicle level. Final
JEV has 78/89 and 88/89 respectively because it omits a real car; the changed
denominator must not be reported as a classification gain. All 26 speed values
remain provisional, and this reference correction does not alter any candidate
event time, flow, lane, speed or count.

The [audit report](traffic_review_runs/event_trajectory_audit_report_v1.json)
includes every old/new metric, association change and reviewer provenance. A
separate [offline reference overlay](traffic_review_runs/event_trajectory_reference_overlay_v1.json)
keeps the Gemma/pair candidate and adds distinct event-identity and pixel-occupancy
fields. These reference fields are evaluation output, not runtime model inputs.
They do not promote the candidate or enable automatic count changes. Future
deletion proposals need event/trajectory evidence; a single-pixel nonvehicle
label is insufficient.

This audit uses **three new Astra task submissions, zero candidate HTTP requests
and no new GPU allocation**. The [integrity receipt](traffic_review_runs/event_trajectory_integrity_v1.json)
checks all 291 trajectory panels and 97 exact-point crops against decoded source
pixels, all archived earlier candidate artifacts, and the unchanged primary
enumeration. A [screening inventory](traffic_review_runs/event_trajectory_scope_inventory_v1.json)
finds analogous association questions in earlier cohorts; temporal/spatial
proximity is only a flag for further audit, not proof of identity. Their old
false-trigger and count claims must not be reused to select a new rule without
checking the same distinction. Original-32 acceptance, unknown handling,
unrepresented vehicles and absolute-speed evidence remain open. No artifacts
are uploaded, pushed or deployed.

## Earlier-cohort trajectory audit: the presence selection basis is withdrawn

The same scope audit now covers **all 175 source events** from v3–v6, not only
JEV's proposed deletions or previously disputed labels. Four Astra task
submissions inspect each original four-frame contact sheet, three additional
detector/motion-time frames, and an unmarked target-frame crop. The reviewers
use the frozen primary vehicle enumeration for IDs, read no old association or
candidate-answer files for this audit, and disclose earlier same-acquisition
context where applicable. The review is retrospective and model-generated.
It does not replace the unchanged primary enumeration or establish human truth.

All 175 events associate with **154 of 166 reference vehicles**. Eleven event
associations change from null to a supported physical unit. Some event evidence
is reflected illumination or a geometrically displaced marker; it still follows
an identifiable vehicle. The old exact-point `nonvehicle` labels cannot be used
as proof of an additional false traffic event. There are **zero confirmed
whole-event false triggers** in these four cohorts under this audit.

The 14 accepted parent duplicate groups all link the same physical unit. Four
were previously called invalid because one member's marked pixel lay outside
the body. That earlier interpretation is withdrawn. The chosen JEV confirmation
replay breaks those four genuine groups and excludes eight vehicle-associated
records. Six excluded records have another counted representation; two do not:
`B:live_v5:176 → lv5p3-v008` and `B:live_v6:62 → lv6p1-v013`.

| Cohort | Parent counted → selected JEV | Misses, parent → JEV | Extras, parent → JEV |
| --- | ---: | ---: | ---: |
| v3 | 34 → 34 | 4 → 4 | 2 → 2 |
| v4 | 46 → 45 | 3 → 3 | 2 → 1 |
| v5 | 28 → 27 | 1 → 2 | 0 → 0 |
| v6 | 52 → 50 | 4 → 5 | 2 → 1 |
| Total | 160 → 156 | **12 → 14** | **6 → 4** |

The selected JEV rule therefore leaves the combined missed-plus-extra error
at 18 while introducing two real-vehicle misses. Its old claimed **8/9
false-trigger success** is withdrawn for whole-event validity. The apparent
aggregate count gain combined removal of redundant records with deletion of
the only record for two real vehicles. The prospective v7 failure is consistent
with this corrected development evidence.

All six saved confirmation conditions are rescored, without new inference:

| Confirmation after the same initial JEV proposals | Misses | Extras | Vehicle-associated records excluded |
| --- | ---: | ---: | ---: |
| Parent, without confirmation-stage deletions | 12 | 6 | 0 |
| Gemma, anchor only | 12 | 6 | 0 |
| Gemma, additional temporal crops | 12 | 5 | 1 |
| Qwen, anchor only | 13 | 4 | 6 |
| Qwen, additional temporal crops | 13 | 4 | 6 |
| JEV, anchor only | 14 | 4 | 8 |
| JEV, additional temporal crops | 13 | 4 | 7 |

Gemma with temporal crops removes one redundant record in this reused sample,
but this is not an independent validation or a reason to promote another
point-based deletion rule. Qwen's two conditions still match each other; both
lose one real unit. JEV's additional temporal views retain the v6 unit that its
anchor-only condition loses. The earlier claim that anchor-only JEV was the
better event policy is consequently unsupported. Pixel-membership scores and
vehicle-event accounting answer different questions.

No type answer changes. On the same 152 unambiguously matched units before and
after the selected JEV replay, class agreement is unchanged at 131/152. The
preserved candidate retains 39 provisional speeds; the audit does not establish
absolute-speed accuracy or modify any event time, lane, flow or model output.
The original 32-case comparison remains unavailable.

The [full audit report](traffic_review_runs/event_cohort_audit_report_v1.json)
contains old/new association details, all six conditions and 32 unchanged
dashboard re-evaluations. The [policy rejection record](traffic_review_runs/presence_policy_rejection_v2.json)
withdraws the earlier selection rationale while retaining the frozen policy and
raw artifacts for reproduction. Future suppression needs a supported whole-event
decision; when evidence refers to an already represented vehicle, it needs a
canonical same-unit link rather than an unsupported false-event label.

The [integrity receipt](traffic_review_runs/event_cohort_integrity_v1.json)
checks all **525 trajectory panels and 175 target crops** against decoded source
pixels, preserved original references and candidate outputs, and the archived
report code. This stage uses **four new Astra task submissions, zero candidate
HTTP requests and no GPU job**. The earlier archive confirmation and original
four-clip source associations have not been fully re-audited under this scope;
their screened unresolved cases remain separate outstanding work. Nothing is
uploaded, pushed, deployed or accepted for automatic updates.

## Whole-event pair routing: development gain from Gemma trajectory evidence

The corrected event references support a different action: link duplicate
records to their physical vehicle. A point on reflected light or pavement is
only a routing signal. The new comparison covers all **272 source events and
262 frozen Astra reference vehicles** in v3–v7, using the unchanged Gemma type,
verified-pair and Qwen-guard parent. It reuses development data; it is not an
independent validation.

Initial successful JEV `nonvehicle` point answers are screened without reference
labels. Records already in an accepted parent group remain there. For other
records, the first six source-provided nearby IDs are restricted to the same
session and three seconds; the nearest member of each parent group represents
that group. Records without a partner remain counted. This produces **12 pairs:
four same-unit and eight different-unit pairs** under the corrected references.

All three backends see identical cases, prompts, choice orders and images. The
anchor view stacks two full native frames per event into one image. The
trajectory view adds three native crops at actual detector/motion times for each
event, for four images total. Automatic boxes are explicitly unverified. The
prompt asks about the whole source event, including supported illumination
proxies, and keeps adjacent independent vehicles separate. The first six-image
presentation exceeded Gemma's four-image limit; its 12 completed anchor answers
and one HTTP 400 remain archived. All models restart the matched four-image
comparison; old and new answers are not pooled.

New same-unit answers are subject to graph checks: preserve accepted parent
groups, prevent old rejected positives from reactivating, and withhold new
edges in contradictory or over-three-second components. No standalone event
deletion or type change is allowed. Newly grouped records lose speed eligibility.

| Candidate | Missed-unit lower bound | Extra-record lower bound | Invalid groups | Selected new pair requests |
| --- | ---: | ---: | ---: | ---: |
| Unchanged parent | 18 | 10 | 0 | 0 |
| Gemma, anchors | 19 | 8 | 1 | 12 |
| Gemma, trajectory | **18** | **7** | **0** | **12** |
| Gemma, both views agree | 18 | 7 | 0 | 21 |
| Qwen, anchors | 19 | 8 | 1 | 12 |
| Qwen, trajectory | 20 | 8 | 2 | 12 |
| Qwen, both views agree | 20 | 8 | 2 | 22 |
| JEV, anchors | 20 | 8 | 2 | 12 |
| JEV, trajectory | 21 | 7 | 3 | 12 |
| JEV, both views agree | 21 | 7 | 3 | 23 |

Raw pair agreement improves from 7/12 to 9/12 for Gemma, 6/12 to 8/12 for Qwen,
and 5/12 to 8/12 for JEV when trajectory evidence is added. Gemma still makes
three wrong raw same-unit decisions; the graph checks are necessary for its
downstream result. Its three accepted new links form two genuine groups in v3
and v4, removing three duplicate records. All 17 parent groups remain intact.
Class agreement on the same 244 matched units stays **211/244**, and 66 speed
values remain provisional. This experiment does not establish better type,
lane, front-time or absolute-speed accuracy.

The predeclared primary development mode was both-view agreement. After viewing
these results, **Gemma with trajectory evidence alone** is selected for a new
test: every event scenario and aggregate is exactly equal to both-view agreement
on all 272 old events, with nine fewer selected pair requests. This is a
post-hoc development selection. The saved-policy request total is 733, including
448 parent requests, 273 earlier point attempts (one interrupted), and 12 new
pair requests; it is not a newly executed end-to-end service or a dollar bill.

The matched experiment actually executes **72 requests**, plus 13 preserved
requests from the failed presentation, for **85 new HTTP attempts**. There are
zero errors in the six matched runs and no new Astra tasks. Median/p95 seconds
for anchors and trajectory respectively are Gemma 1.044/1.113 and 1.285/1.324,
Qwen 6.704/12.325 and 4.144/4.348, and JEV 3.796/4.794 and 1.723/1.905. Cache and
execution order were not randomized. The 24 trajectory bundles are prepared
once and reused, rather than decoded again for every model. The GPU allocation
is released after seven minutes; the client step completes successfully.

The [full report](traffic_review_runs/trajectory_pair_report_v2.json) covers all
nine policies and 45 dashboard replays. The [integrity receipt](traffic_review_runs/trajectory_pair_integrity_v2.json)
verifies 48 full-frame panels, 24 packed images, 72 trajectory panels and 24
strips against 66 redecoded source frames, all request journals, five graph
invariant tests, frozen code and preserved prior results. The [new policy](traffic_review_data/trajectory_pair_policy_v1/frozen_policy.json)
and [six-minute acquisition plan](traffic_review_data/trajectory_pair_holdout_v8/pre_acquisition_plan.json)
are frozen before capture. Acceptance requires fewer combined misses/extras
than the unchanged parent without increasing misses or introducing a false
merge. Astra will enumerate the fresh source independently of candidate answers,
then associate every source event using whole-event evidence. Original-32,
unknown-type and independent-speed acceptance remain open. No upload, push,
deployment or automatic-update acceptance is implied.

## Prospective v8 measurements: complete references, Gemma quota interrupts pair validation

The selected trajectory-pair policy was frozen at **2026-12-06 11:56:43 UTC**,
before the next contiguous **360.002-second** capture. Its 72 transport segments
do not overlap earlier acquisitions; the 10,800 decoded frames have increasing
timestamps and camera-control displacement is 0.256 pixels. Source processing
produces **154 events**, queues 77 type decisions (66 already definite), and
requests 162 base candidate pairs. The new wrapper reproduces all 272 old event
routes and all 12 old pair-accounting records before new inference. A missing
point-engine provenance field is corrected before any new model call; both
compatibility receipts remain archived.

Three reused Astra reviewers separately enumerate the three two-minute windows,
then independently of candidate answers associate every source event using its
initial and trajectory frames. They disclose their earlier camera context and
same-window enumeration context. This is an independent acquisition with a
model-generated reference, not human ground truth. The primary enumeration has
**145 confirmed vehicles** and a terminal **0–1 additional vehicle** interval:
the last image is at 359.969 seconds, leaving no later frame to establish whether
an approaching car crosses during the last 0.033 seconds. Dense source-frame
refinement gives confirmed front-crossing brackets no wider than 0.134 seconds.

The complete event association matches 153 records to 141 distinct reference
vehicles. One event remains unresolved because its motion point and detector
track follow different vehicles. There are no confirmed whole-event false
triggers. A separate type concern is recorded for a primary `car` that later
frames suggest is a pickup; the frozen primary class is retained. These caveats
remain in the scores. The legacy evaluator rejected an uncertainty interval
ending exactly at the clip duration; a separate loader changes only that bound,
preserving the old evaluator and all reference judgments. Reference evidence
readers also accept image-path, sheet and source-video citations without
changing any annotation.

The **77 Gemma type requests finish without errors**. One event is not type
evaluable because its vehicle association is unresolved. The remaining scores
are event-record agreement, including duplicate records, rather than a count
of independent vehicles:

| Reference group | Gemma agreement |
| --- | ---: |
| Passenger car | 36/51 |
| Truck | 20/21 |
| Unknown type | 0/4 |
| All eligible records | **56/76 (73.7%)** |
| Already-definite eligible records | 49/65, versus 48/65 automatically |
| Initially-uncertain eligible records | 7/11, versus 1/11 automatically |

Among already-definite records there are **ten corrections and nine regressions**.
On the same 141 unambiguously matched physical units, the type-only export
improves class agreement from 87 to 90. The automatic and type-only ledgers both
retain 154 records: optimistic identity matching gives at least three misses
and 12 extras, allowing the one unresolved event to match any remaining unit.
That optimistic match does not receive class, lane or timing credit. Lane
agreement is unchanged at 138/141, median absolute front-time difference is
0.0335 seconds, and 50 speeds remain provisional. None of these numbers measures
the unfinished pair policy or independent absolute-speed accuracy.

All **154 JEV point decisions also finish without errors**. Exact-point
occupancy agreement is 124/154: 110/112 physical, 14/21 nonvehicle, and 0/21
unresolved. Its 21 `nonvehicle` answers all belong to source events associated
with actual vehicles. This supports keeping point decisions as routing signals,
not deleting vehicle events from them.

Gemma then reaches its service's **daily request limit** during base pair review.
Of 162 planned pairs, 84 complete, one fails with four recorded HTTP 429 attempts,
and 77 have not been requested. The service reports reset at 00:00 UTC. The
execution prefix contains 85 saved records, of which 84 have evaluable pair
references and 64 agree; it is neither a random sample nor a full-policy score.
No missing answer is imputed, no parent graph is assembled from the incomplete
run, and no Qwen guard or new Gemma trajectory-pair request runs. The frozen
policy's independent count/identity acceptance is **not evaluable**, rather than
passed or rejected for model quality.

This acquisition records **335 actual HTTP attempts**: 77 type calls, 104 base
pair attempts including verification and the quota failure, and 154 JEV point
calls. Median/p95 case seconds are 0.962/1.039 for types, 1.645/2.961 for the
partial base pairs, and 3.439/3.615 for point routing. Six Astra task submissions
complete enumeration and association; internal Astra token usage is unavailable.
The detector job completes in 46 seconds. After all 154 point records and their
request journals are complete, the client waiting for the unavailable parent
graph is deliberately cancelled and the GPU server released after about 12
minutes. Its cancelled client-step status is an intentional dependency stop,
not a failed or missing point inference.

The [partial validation report](traffic_review_runs/trajectory_pair_holdout_partial_report_v8.json)
and [types-only dashboard export](traffic_review_runs/trajectory_holdout_types_only_v8.json)
contain the completed measurements. The [quota interruption receipt](traffic_review_data/trajectory_pair_holdout_v8/gemma_quota_interruption.json)
preserves exact remaining pair IDs and failed-request hashes. The
[integrity receipt](traffic_review_runs/trajectory_pair_holdout_partial_integrity_v8.json)
checks source pixels, request journals, references, prior artifacts and resource
release. Completing the frozen trial requires the failed and remaining Gemma
pairs after quota recovery, then the prescribed Qwen guard and routed Gemma
trajectory pairs. These results do not close original-32 acceptance, unknown
handling, missed vehicles, absolute-speed validation or the wider objective.
All artifacts remain local and automatic updates remain disabled.

## Archive trajectory audit and motion-clock correction

The whole-event audit now also covers **all 203 in-clip source events** in the
two earlier archive comparisons: 102 in the original four clips and 101 in the
reserved four clips, with 195 frozen primary reference vehicles. Eight additional
out-of-clip context records retain their original annotations and are explicitly
outside this audit's coverage. Three reused Astra tasks inspect every initial
contact sheet, trajectory sheet and unmarked target crop. No candidate answers
or old association-answer files are supplied, and earlier same-clip exposure is
disclosed.

This audit exposes a source-time bug in the newer trajectory selector: detector
points already use session time, but motion `up_t_s` and `down_t_s` are relative
to the current clip, including continuous neighbouring-clip context. Treating
those motion values as session time retrieves unrelated early-session frames
for **38 archive events**. The erroneous evidence and initial reviews are
preserved. The [corrected selector](traffic_review/event_observation_times.py)
adds the actual clip offset exactly once and checks clock consistency. Three
additional Astra tasks re-inspect every affected event with corrected evidence.
No erroneous trajectory panel contributes to final scoring. All **426 events
in live v3–v8 have zero clip offsets**; their selected frame times remain exactly
unchanged. Four focused regression tests check archive proximity, a legitimate
previous-clip sample, unchanged live times and rejection of inconsistent clocks.

The final audit associates 201 records with in-window vehicles, leaves one
identity unresolved, and identifies one physical vehicle whose front crossed
before the selected clip. `B:006:1329` has conflicting motion and detector
identities and remains unresolved. `B:022:-524` marks the cab of a tractor whose
front is already downstream at session 809.932 seconds, before clip 022 begins
at 810.065 seconds. A separate window-status rule prevents this known prior
crossing from receiving a hypothetical in-window match. It does not call the
tractor nonphysical. Two focused scoring tests cover this distinction and
preservation of legacy status behavior.

All four old reserved-sample `no_physical_vehicle` records are associated with
real units: `B:019:3471`, `B:022:3878`, `B:022:3887`, and `B:025:4459`. The prior
claim of four confirmed whole-event false triggers is withdrawn. In the first
sample, `B:005:998` follows the car next to a tractor despite its fixed marker
falling on the tractor, and the previously unresolved `B:026:4540` follows the
tractor beside a passing car. All eight accepted duplicate groups across the
two comparisons remain supported same-vehicle groups.

| Unchanged selected Gemma/pair candidate | Old misses / extras | Audited misses / extras | Counted records |
| --- | ---: | ---: | ---: |
| First four archive clips | 5 / 4 | **5 / 4** | 98 |
| Reserved four archive clips | 10 / 9 | **7 / 6** | 95 |

These are reference-association corrections, not new model improvements. Raw
predictions, primary enumerations, timestamps, lanes, speed estimates and
dashboard JSON remain unchanged. The reserved sample still has one unresolved
event; optimistic count bounds give it a possible match without awarding type,
lane or time credit. The original sample has no unresolved in-clip identity.

Changed type eligibility gives Gemma **55/64**, JEV **54/64**, and Qwen **52/64**
on the first comparison, with **0/3 unknown** for all three. On the reserved
sample, Gemma scores **52/59** eligible records: 23/29 passenger-car records,
29/29 truck records and **0/1 unknown**. Two records are unscored for unresolved
identity or a known front crossing outside the window. The change from the old
unknown denominator is not improved abstention. These record-level comparisons
are separate from physical-unit counting and the unavailable original 32 cases.

The [audit report](traffic_review_runs/event_archive_audit_report_v2.json) rescored
eight unchanged dashboard candidates, all three first-sample model runs and the
reserved Gemma run. The [integrity receipt](traffic_review_runs/event_archive_integrity_v2.json)
checks 609 selected trajectory panels and 203 crops against 674 redecoded source
frames, validates their time offsets, and verifies preservation of the earlier
candidate artifacts and v8 partial test. This work uses **six Astra task
submissions, zero candidate HTTP requests and no GPU allocation**. No whole-event
false-positive coverage or automatic-update acceptance is established.

## Corrected inference entry point for multi-clip evidence

The archive audit's clock correction is now available in the actual pair-review
input path through [trajectory_pair_route_v3.py](traffic_review/trajectory_pair_route_v3.py).
The earlier pair engine still uses the frozen legacy selector; applying that
engine to nonzero-offset motion events could retrieve an unrelated clip.
The new entry point converts clip-relative motion times once, retains detector
session times, and packs the corrected evidence into the same four-image format
accepted by Gemma, JEV and Qwen. It preserves source video hashes, PTS, crop
coordinates, event binding, and original motion timestamps. Context may extend
into an adjacent clip only within the same continuous recording session.

Four real-source regression tests pass: nonzero-offset image retrieval, the
021/022 clip boundary, exact image equality with the frozen engine for a live
zero-offset pair, and rejection of changed pair selection before a model call.
The [saved evidence check](traffic_review_runs/trajectory_pair_clock_integrity_v3.json)
retains three example pairs and 96 artifact hashes. This verifies evidence
construction, not a model-quality gain. No model requests, new Astra tasks or
GPU jobs are used. The frozen v8 inputs and recovery still verify unchanged;
v8 continues using its original zero-offset implementation.

For future, separately versioned pair reviews, use a pair manifest containing
`dataset_id`, `source_data`, `source_manifest_sha256` and `pairs` (each with
`pair_id`, `event_a`, `event_b`), then run:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.trajectory_pair_route_v3 prepare \
  --pairs /path/to/pairs.json --output /path/to/new-evidence
.venv-client/bin/python -m traffic_analysis.traffic_review.trajectory_pair_route_v3 run \
  --data /path/to/new-evidence --backend qwen --condition trajectory \
  --output /path/to/new-run
```

The run command requires the corresponding model service. For Gemma, supply
`--backend gemma --access-file /path/to/access.json`; for JEV, use `--backend jev`.
It produces suggestions only and does not alter the event ledger. New evidence
and run destinations preserve previous results. These commands do not replace
the frozen v8 recovery sequence below.

## Frozen v8 quota recovery is prepared

The [recovery plan](traffic_review_data/trajectory_pair_holdout_v8/pair_quota_recovery_v1/plan.json)
selects only **78 pairs**: the one failed pair and the 77 unrequested pairs.
The 84 successful decisions remain unchanged. It binds the original source,
images, prompt code, choice order and selected policy. It does not select by
agreement with Astra or change the policy after seeing the reference.

The [recovery implementation](traffic_review/recover_pair_quota.py) writes a
separate retry run and a complete merged run only after every requested result
is available without errors. The earlier failed execution stays nested verbatim
in its recovered record; request totals include its four failed HTTP attempts.
The original 85-record file and journal are never overwritten. Six focused
tests reject missing answers, changed identities, repeated successful pairs
and lost/duplicated request records, and verify failure-cost preservation.
The [readiness receipt](traffic_review_data/trajectory_pair_holdout_v8/pair_quota_recovery_v1/readiness_check.json)
also confirms that a real invocation before **2026-12-07 00:00 UTC** exits
without creating a retry run or sending a request.

The initial preparation created no schedule and made no new Gemma call. A later
[scheduler receipt](traffic_review_data/trajectory_pair_holdout_v8/pair_quota_recovery_v1/scheduled_job.json)
now queues CPU-only job `8766258` for 6 December 19:00:10 EST, corresponding to
7 December 00:00:10 UTC. Both scheduler eligibility and an executable UTC check
prevent requests before the recorded reset. This job retries exactly the 78
failed/missing pairs, preserves the 84 successful originals, merges their actual
request histories and builds the parent graph. Submission sends zero requests.
The [follow-up schedule](traffic_review_data/trajectory_pair_holdout_v8/pair_quota_recovery_v1/followup_schedule.json)
queues four-GPU Qwen guard job `8766356` after successful recovery and after the
current v10 allocation ends, giving the ongoing local validation priority.
CPU-only job `8766358` depends on successful guard completion and runs the
original routed Gemma trajectory review, assembly, report and integrity audit.
The [execution plan](traffic_review_data/trajectory_pair_holdout_v8/pair_quota_recovery_v1/followup_execution_plan.json)
freezes orchestration and existing code hashes; sampling and model decision
rules are unchanged. All three jobs have now completed successfully. All 154
completed JEV point answers are reused. Final reporting includes interruption
costs and checks response model aliases; an unchanged service alias does not
independently prove identical lab model weights. The added trajectory stage fails:
seven wrong merged groups increase misses from three to ten versus the guarded
parent. The completed report at the top of this document supersedes the earlier
partial status; all work remains local.

## Local Qwen/JEV comparison while Gemma quota is unavailable

At the user's request, the local models review all **77 existing v8 type
cases**, using the same short inputs as Gemma and the existing timeline tool.
The [plan](traffic_review_data/local_type_compare_v8/plan.json) fixes both
backends and conditions before their requests. The designer already knows
the Gemma/Astra results, so this is matched development evidence, not a new
prospective acceptance test. The original frozen v8 policy remains unchanged.
All **308 local type requests complete without errors**. One unresolved event
identity leaves 76 eligible records.

| Type condition | Agreement | Passenger car | Truck | Unknown preserved | Median case time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing Gemma, four frames | 56/76 | 36/51 | 20/21 | 0/4 | 0.96 s |
| Qwen, four frames | 63/76 | 43/51 | 20/21 | 0/4 | 8.52 s |
| JEV, four frames | **66/76** | **46/51** | 20/21 | 0/4 | 6.00 s |
| Qwen, twelve-frame timeline | 60/76 | 40/51 | 20/21 | 0/4 | 8.25 s |
| JEV, twelve-frame timeline | 64/76 | 44/51 | 20/21 | 0/4 | 5.82 s |

Relative to Gemma, short JEV corrects ten eligible errors with no regression;
short Qwen makes nine corrections and two regressions. On the 65 eligible
already-definite high-risk records, JEV agrees on 56, Qwen on 53, and Gemma on
49. This coverage includes confident errors rather than only model unknowns.

Timeline retrieval loses agreement: Qwen has two corrections and five
regressions relative to short input; JEV has one correction and three
regressions. The tool also changes instruction format. Twelve frames share
four image slots under the same 307,200-pixel-per-image server cap, which can
reduce per-frame detail. Qwen chat and JEV's decision adapter share base
weights; their agreement is not independent-model confirmation.

A [conservative agreement rule](traffic_review_data/type_tool_agreement_v8/rule.json)
retains a label only when the same backend's short and timeline answers agree;
otherwise it returns unknown. The rule is fixed after short results are known,
while Qwen's timeline run is partial and JEV's has not started. It adds no
inference to this comparison; deploying it uses both measured calls per case.
Qwen's rule preserves one of four unknown references but abstains on seven
of 72 known-type records and scores 59/76. JEV's rule preserves none of four
unknowns, abstains on four known-type records, and scores 63/76. Neither the
timeline replacement nor this rule is selected as the default type policy.
Derived unknowns are rule outputs, not additional model answers.

The [type report](traffic_review_runs/local_type_compare_report_v8.json),
[77-case CSV](traffic_review_runs/local_type_compare_decisions_v8.csv), and
[agreement-rule report](traffic_review_runs/type_tool_agreement_report_v8.json)
retain all conditions. Their type-only dashboard exports leave counts, lanes,
event times and provisional speeds unchanged. Latency is serial, excludes
startup, and uses warm caches; remote Gemma hardware is not matched. The 77
short JEV cases total about 464 seconds for a 360-second clip, so accuracy
gains do not establish real-time throughput on this local GPU configuration.

The [type integrity receipt](traffic_review_runs/local_type_compare_integrity_v8.json)
redecodes 832 distinct source frames, reconstructs 924 timeline panels, verifies
identical prompts/pixels between local backends and identical short inputs to
Gemma, and checks both derived agreement rules without adding request costs.
The type client step completes successfully. Its receipt explicitly records
that the shared GPU remains allocated to the subsequent pair experiment.

The [local Qwen pair plan](traffic_review_data/local_pair_qwen_v8/plan.json)
completes all **162 base pairs**, including 29 conditional event-bound
verifications: **191 HTTP requests, zero errors**. The timeline proposal,
verification prompt and graph checks are unchanged. Qwen agrees with Astra
on 124/157 eligible pairs; five pairs involve the unresolved event identity.
The median pair latency is 8.36 s and the 95th percentile is 16.87 s.
On the nonrandom successful Gemma prefix, both models agree on 64/83 eligible
pairs. This prefix does not establish equivalence of their full policies.

The [complete pair/count report](traffic_review_runs/local_pair_qwen_report_v8.json)
**rejects this Qwen deduplication policy**. Fourteen accepted groups remove
16 records, but ten groups merge different reference vehicles. Relative to
the 145 confirmed reference units and one unresolved source identity:

| Count condition | Counted records | Missed-unit lower bound | Extra-record lower bound | Sum of error lower bounds |
| --- | ---: | ---: | ---: | ---: |
| Source events | 154 | 3 | 12 | 15 |
| Qwen pair graph | 138 | 13 | 6 | 19 |

Fewer duplicate records do not compensate for the ten additional missed
vehicles. The graph is retained as an experimental dashboard export and is
not approved for automatic count updates. Types and identity remain separate
acceptance tasks.

A [JEV-type overlay](traffic_review_runs/local_jev_qwen_report_v8.json) reuses
the same pair graph and existing JEV short answers without new requests.
On the same 121 unambiguously matched vehicles, class agreement rises from
79 to 82, with three corrections and no regressions. Its count errors are
identical to Qwen's; changing the type backend cannot repair false merges.
The selected combination represents 77 type and 191 pair operations, whose
separately measured case durations sum to 2,066.8 s for 360.0 s of footage.
That sum excludes startup and queueing and is not a deployed throughput test.

The [pair integrity receipt](traffic_review_runs/local_pair_qwen_integrity_v8.json)
redecodes **1,407 unique source frames**, reconstructs all **1,944 timeline
panels and 116 verification frames**, and checks the unchanged hybrid graph,
request journals, source snapshots and original Gemma results. Both local
clients exit successfully and the shared GPU allocation is released. Across
the type and pair experiments there are **499 new local HTTP requests, zero
errors, zero new Gemma requests and zero new Astra tasks**. All exports remain
local. These post hoc development comparisons do not replace the frozen
Gemma policy's pending validation; original-32 and absolute-speed acceptance
also remain open.

## Native trajectory checks of accepted Qwen merges

The [guard plan](traffic_review_data/native_merge_guard_v8/plan.json) tests a
different use of the local models after the complete Qwen graph fails: each
backend reviews all **18 positive edges supporting the 14 accepted groups**.
Selection uses the parent graph, not reference labels. The two packed anchor
images and two native trajectory strips use the corrected source-clock entry
point. The same four images, prompt and answer order go to Qwen and JEV;
candidate requests contain neither Astra labels nor the parent model's answer.

The rule is frozen before 36 planned requests. A merge edge survives only an
error-free `same_unit` guard answer. Other answers withdraw that connection;
previously rejected positives remain suppressed. The graph may split existing
groups but cannot add connections or delete standalone events. Twenty checks
on the actual parent graph verify both endpoint cases and every single-edge
veto before inference. Both scenarios reuse the unchanged JEV short types.

This is post hoc development on the already evaluated v8 footage. Count checks
require fewer combined missed/extra units than the source baseline, no increase
in misses, and no known false-vehicle merges. The
[completed report](traffic_review_runs/native_merge_guard_report_v8.json)
rejects both guard conditions:

| Count condition | Counted records | Missed-unit lower bound | Extra-record lower bound | Known mixed-vehicle groups |
| --- | ---: | ---: | ---: | ---: |
| Source events | 154 | 3 | 12 | 0 |
| Qwen parent graph | 138 | 13 | 6 | 10 |
| Parent plus Qwen native guard | 138 | 13 | 6 | 10 |
| Parent plus JEV native guard | 140 | 11 | 6 | 8 |

Of the 18 selected edges, Astra associates seven with the same vehicle and
eleven with different vehicles. Qwen returns `same_unit` for all 18, so the
extra evidence changes nothing. JEV withdraws two false links and retains the
other 16. Both retain all seven true links and all four genuine duplicate
groups, but JEV still leaves eight mixed-vehicle groups. Its combined error
lower bound is 17, worse than the source baseline's 15. Agreement on this
selected positive-edge subset is 7/18 for Qwen and 9/18 for JEV; those numbers
are not overall pair accuracy. Neither backend uses `unknown` here.

All **36 new local requests complete without errors**. Median guard latency
is 7.31 s for Qwen and 4.76 s for JEV. Each selected replay represents 77
existing type calls, 191 existing parent-pair calls and 18 new guard calls:
286 HTTP requests, without counting reused calls again as new spending.
No new type answers, lane corrections or front-crossing estimates are made.
Both outputs retain 39 provisional speed estimates; absolute speed remains
unvalidated. No new Gemma calls or Astra tasks are used.

The first dashboard assembly stops because its configuration lacks the
required `mode` field. A [reporting compatibility receipt](traffic_review_data/native_merge_guard_v8/reporting_compatibility_v2.json)
preserves its eight partial files. The corrected reporter adds that metadata
and writes fresh scenario directories; inference, selection and the frozen
veto rule are unchanged. To reproduce reporting, use
`python -m traffic_analysis.traffic_review.native_merge_guard_report_v2`,
not the original assembler's `report` action. Existing completed outputs must
be preserved rather than overwritten.

The [integrity receipt](traffic_review_runs/native_merge_guard_integrity_v8.json)
redecodes **122 source frames**, reconstructs **72 full anchor panels and 108
native trajectory panels**, checks both backends' identical inputs and actual
model aliases, and replays both graphs from the saved answers. The client
exits successfully and GPU job 8764295 is released. These results reject
using another native-trajectory model answer as sufficient merge confirmation;
all dashboards remain experimental and local.

## Simultaneous source evidence for pair identity

After the native-trajectory guard fails, the
[synchronized-evidence plan](traffic_review_data/synchronized_merge_guard_v8/plan.json)
tests all 18 accepted parent edges using a different source tool. An eligible
pair needs an automatic track near each event anchor and two shared observation
times at least 0.199 seconds apart. Time selection maximizes the smaller visible
box area. Each request sees two original anchor frames and two native crops in
which both automatic track proposals appear in the **same source frame**.
No image is enhanced, and track IDs remain proposals rather than identity truth.

Eleven pairs have sufficient source support. The other seven abstain without
model calls: two lack a shared observation, two lack a track association and
three lack a track box near the event anchor. Qwen and JEV each receive the
same eleven four-image requests, with reference labels and parent decisions
excluded. The parent graph's rejected positives remain suppressed; the new
rule can only withdraw existing links. A separate
[source-support-only control](traffic_review_data/synchronized_merge_guard_v8/coverage_control_plan.json)
is frozen before any new guard answer, to separate the effect of seven
automatic abstentions from any further model contribution. These remain
development comparisons on v8, not new independent validation.

All **22 new requests complete without errors**. The
[completed synchronized report](traffic_review_runs/synchronized_merge_guard_report_v8.json)
finds that Qwen and JEV both correctly identify the six same-unit and five
different-unit supported pairs. The seven source-only abstentions include six
different-unit pairs and one genuine same-unit pair. Their answers are not
imputed. Both backends produce the same final count graph:

| Condition | Counted records | Missed-unit lower bound | Extra-record lower bound | Known mixed-vehicle groups |
| --- | ---: | ---: | ---: | ---: |
| Original source events | 154 | 3 | 12 | 0 |
| Qwen parent graph | 138 | 13 | 6 | 10 |
| Source-support-only abstention | 145 | 7 | 7 | 4 |
| Synchronized Qwen guard | 149 | 3 | 7 | 0 |
| Synchronized JEV guard | 149 | 3 | 7 | 0 |

The [no-new-model control](traffic_review_runs/synchronized_guard_coverage_report_v8.json)
shows that abstention alone removes six false-vehicle merges but leaves four.
Its total of 145 equals the reference's confirmed total, yet seven misses and
seven extras remain under the identity matching bounds. Model decisions on the
shared frames then remove the remaining four false merges. All four final
groups are associated with single physical vehicles. Relative to the original
source events, the final graph removes five extras without increasing missed
units, passing the **development count checks**. The reported 11/18 full-route
agreement includes seven unsupported abstentions; actual model agreement on
the routed subset is 11/11. This is a selected subset of an already evaluated
sample, not independent accuracy or original-32 acceptance.

This does **not** pass all traffic tasks. Among the same 141 unambiguous
reference units, lane agreement falls from 138 to 137. For truck `lv8p2-v008`,
the earliest-event representative changes from the baseline matching's event
447 to event 490, whose source lane disagrees with the reference. Both events
belong to the same truck, so correct identity does not establish the correct
lane or front-crossing time. The median absolute crossing-time error remains
0.0335 s, but that median does not validate each canonical timestamp. Forty-five
speed estimates remain provisional. The unchanged JEV type suggestions give
100/141 class agreements on these physical-unit matches; this denominator is
different from the 76-case type comparison and includes unreviewed events.

JEV is the candidate for the synchronized guard: its median guard time is
4.09 s, against Qwen's 6.79 s, with identical answers here. Each selected replay
uses 77 existing JEV type operations, 191 existing Qwen base-pair operations and
11 guard operations, **279 HTTP requests**. Only the 22 matched guard requests
are new in this experiment. The JEV replay's separately measured case durations
sum to 2,113.4 s for 360.0 s of footage, excluding startup and queueing; real-time
capacity is not demonstrated. No new Gemma calls or Astra tasks are used.

The [integrity receipt](traffic_review_runs/synchronized_merge_guard_integrity_v8.json)
redecodes **33 source frames**, reconstructs all **22 anchor images and 22
simultaneous native crops**, verifies source-only abstentions and matched model
inputs, and replays both final graphs. The control preserves all original HTTP
attempts without adding requests. GPU job 8764430 is released after its client
completes. Independent validation, the lane regression, original-32 inputs,
unknown type handling and absolute speed remain open; automatic updates remain
disabled.

## Reusable local policy and prospective validation

The [local policy](traffic_review_data/local_policy_v1/frozen_policy.json) fixes
JEV four-frame type suggestions, Qwen verified pair proposals, JEV synchronized
pair confirmation, deterministic count accounting, and Qwen whole-unit front
and crossing review. It snapshots execution/source-preparation code, geometry
and detector weights before the next acquisition. Each stage preserves its
raw answers, source images, actual HTTP journal and elapsed time. The final
dashboard keeps baseline records and experimental scenario values separate.

The [development replay](traffic_review_runs/local_pipeline_replay_v8_v2/replay_report.json)
recreates the source-routed workload, 11 supported guard inputs and four unit
front/timing inputs. It reuses saved answers and reproduces all 154 source
records, 149 counted representatives, every scenario value and all aggregates.
Its 287 historical HTTP requests are explicitly distinguished from **zero new
requests**. Empty type/pair/guard/unit stages and all-unit `unknown` lane/time
results preserve counts and correct call accounting. The initial replay's last
test incorrectly looked for a timestamp inside the baseline subobject; the
corrected test reads the source timestamp. That failed test and its artifacts
remain in `local_pipeline_replay_v8`; the passing repeat is version 2.

The [v9 acquisition plan](traffic_review_data/local_policy_holdout_v9/pre_acquisition_plan.json)
selects the next contiguous six-minute window without vehicle-based replacement.
The candidate policy is frozen before capture. Source transport overlap and
camera pose are checked before detector inference. Astra first enumerates three
disjoint source-only windows, then associates every source event using the full
trajectory. Candidate answers are withheld. Reused reviewer context, ambiguous
references and endpoint cases are retained. This is a new acquisition from the
same camera, not independent camera coverage or verified camera wall-clock time.

Count, known/unknown type, high-risk already-definite type, lane and crossing-time
results are evaluated separately. Timing evaluation reads explicit scenario
overrides and keeps null times in its coverage denominator; it does not silently
reuse source-event timestamps. Counts remain present when lane/time is unknown.
The new evaluator reproduces the existing four interval overlaps and 138 lane
agreements in a regression check. Absolute speeds and original-32 acceptance
remain unavailable; automatic updates are disabled.

Once source inputs and a local server are ready, a complete fresh run is:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.local_review_pipeline run \
  --data traffic_analysis/traffic_review_data/local_policy_holdout_v10 \
  --policy traffic_analysis/traffic_review_data/local_policy_v1/frozen_policy.json \
  --output traffic_analysis/traffic_review_runs/local_policy_holdout_v10
```

The runner rejects existing output directories and preserves failures and
started HTTP attempts. Inspect a stopped run before arranging any recovery;
do not issue the command again merely because a progress file is briefly stale.

The v9 window completes with 10,800 frames but fails the original source-pose
eligibility check: three supported matches, below the unchanged minimum of 20.
Its [failure receipt](traffic_review_data/local_policy_holdout_v9/source_eligibility_failure.json)
records zero candidate calls and no Astra annotation. The acquisition is kept,
not silently replaced or scored as an eligible holdout. Static backgrounds show
the same road view with different illumination. Direct photometric normalization
still yields only 18 matches to the archive; SIFT also lacks support, so neither
qualifies on its own. The already validated v8 morning background provides an
illumination bridge: normalized archive-to-v8 and v8-to-v9 comparisons have
sufficient support. No vehicle labels or candidate answers enter this diagnosis.

The new [source-pose policy](traffic_review_data/pose_illumination_bridge_v1/policy.json)
keeps the original inlier and spatial-coverage limits, requires bidirectional
bridge support and a summed control-point displacement bound no greater than
3 pixels. CLAHE changes pixel intensity only, not geometry. Two real background
checks pass; five injected shifts of 4–5 pixels and a blank image fail. The
source policy is frozen before a new [v10 acquisition](traffic_review_data/local_policy_holdout_v10/pre_acquisition_plan.json).
V9 is development evidence for source eligibility, not the independent test.
The JEV/Qwen decision policy, prompts, graph rules and gate coordinates are
unchanged. V10 passes the frozen source check with 63/62 bidirectional inliers
and a 0.516-pixel summed displacement. Detector job 8764926 completes in 64 s
(54.648 s measured inference), producing 491 detector crossings; source fusion
retains 485 records. The frozen workload includes 349 type cases, 1,313 pairs
and 290 already-definite queued events. The actual first allocation is four
hours: the scheduler denied an extension, as recorded in the
[corrected compute receipt](traffic_review_data/local_policy_holdout_v10/compute_budget_actual.json).
JEV finishes all 349 type cases and 349 HTTP requests with zero errors or
unfinished requests. Median case latency is 6.234 s (p95 6.394 s). The parent
wrapper is held before the next stage while its type worker exits successfully.
An [audited checkpoint](traffic_review_data/local_policy_holdout_v10/type_checkpoint.json)
then permits release of job 8764938. The queued six-hour job 8765110 continues
the nine remaining original stage bodies with unchanged prompts, sampling and
decision helpers. All successful type answers are reused. Allocation wait time
remains in the final pipeline wall time; original and continuation requests are
accounted separately without duplication. The continuation client step
`8765110.0` completes successfully at 22:53 UTC on 6 December. Observer job
`8766203` releases the server allocation and completes both evaluations; the
allocation's CANCELLED status records deliberate server release, not a failed
client. The [completion receipt](traffic_review_data/local_policy_holdout_v10/completion_watcher_exit.json)
retains the evaluator hashes. No successful type request was repeated. The
primary report passes its original count checks, while the supplementary
membership audit exposes the two wrong merges documented above.

Three reused Astra reviewers complete source-only enumeration of all three
windows, yielding 471 vehicles (406 cars, 49 trucks, 16 uncertain). Their later
association pass covers all 485 source events: 480 bind to 469 distinct reference
units and five remain unresolved. All three possible primary omissions receive
a separate source-only short-window countercheck, followed by an additional
event-to-counter-unit association pass. Both stages withhold candidate answers.
These support three additions: one car well inside the gate and two uncertain
vehicles close to its right endpoint, partly occluded by trucks. The initial
471-unit reference and associations remain unchanged. The
[sensitivity sidecar](traffic_review_data/local_policy_holdout_v10/count_reference_countercheck/sensitivity_sidecar.json)
records the supplemented 474-unit reference and an interior-only 472-unit
variant. The boundary pickup at the first short window is already present in
the full-clip reference and adds no global unit. Two disagreements about existing
vehicle classes are reported separately. All six supplemental sheets reproduce
pixel-for-pixel from recorded source PTS and the archived Pillow renderer.
These targeted, detector-triggered reference checks are post-hoc sensitivity
work, not another independent full-clip holdout.

The [type sensitivity report](traffic_review_runs/local_policy_holdout_v10/type_reference_sensitivity_v1/report.json)
keeps the predeclared primary score and the supplemented score together:

| Type reference | Primary 471-unit reference | Supplemented 474-unit reference |
| --- | ---: | ---: |
| Passenger car | 268/287 | 268/288 |
| Truck | 31/45 | 31/45 |
| Unknown | 0/12 | 0/14 |
| All eligible type records | 299/344 (86.9%) | 299/347 (86.2%) |
| Already-definite queued records | 246/284 | 246/287 |
| Initially uncertain queued records | 53/60 | 53/60 |

Five primary-reference cases (two supplemented-reference cases) have unresolved
associations and are excluded from type agreement, with IDs retained in the
report. The 344/347 records represent 334/337 distinct reference units; these
are event-level type scores. The queued source baseline agrees on 188 records;
JEV corrects 135 and regresses 24. Primary-reference unknowns are answered as
nine passenger cars and three trucks; the two new unknowns are also called
trucks. The added car is called a truck. The two existing-reference class flips
do not change the aggregate type score but remain separate in the report.
No new model requests are made for this sensitivity analysis. The original
32-case acceptance, unknown handling and absolute speed remain unresolved.
Final count/lane/time results are complete and fail robust acceptance as described
above; this type result does not authorize automatic updates.

A [matched Gemma control](traffic_review_data/gemma_type_control_v10/plan.json)
is now prepared for all **349 original v10 type cases**. It uses the identical
four image files, core short prompt and ordered options per case, with the
existing Gemma JSON response format; JEV uses its existing decision head, so
full wire prompts are not identical. The cohort was frozen before JEV inference,
but this comparator is added after its results and the Astra references are
known. It is an explicitly post-hoc matched control, with no Gemma prompt or
threshold tuning and no additional Astra calls. All 1,396 input image hashes are
verified. The paired reporter checks reference bindings and aligns case IDs
independently of row order.

CPU-only [job `8767616`](traffic_review_data/gemma_type_control_v10/schedule.json)
completes after successful v8 recovery. The [paired report](traffic_review_runs/gemma_type_control_v10/evaluation/report.json)
retains all four reference variants and records 349 error-free requests, with
no additional Astra calls. Gemma scores 246/344 on the original reference and
246/347 on the supplemented reference, compared with JEV's 299. The control's
median latency is 1.007 s and its inference wall time is 359.22 s. Remote lab
weight identity is not independently verified; different serving hardware
prevents treating this as an isolated model-speed comparison. This control does
not change the original local pipeline.

The [type usage ledger](traffic_review_runs/local_policy_holdout_v10/type_resource_usage_v2.json)
accounts for 349 HTTP requests, **560,394 prompt tokens and 349 completion
tokens**. These include server-reported multimodal input tokens. JEV's normalized
response repeats its raw usage object; the reporter counts each response once.
The type stage takes 2,186.59 s for 360 s of source video, so this serial local
configuration does not demonstrate real-time capacity even before pair review.
Cache-token details are absent, and GPU internal prices and Astra's internal
token ledger are unavailable; the report does not invent dollar costs or assume
that all input was uncached.

The same reporter reconciles the four selected v8 source runs with their existing
287-request total: [424,603 prompt and 1,714 completion tokens](traffic_review_runs/local_policy_resource_usage_v8.json).
These are previously executed requests, with zero new inference for reporting.
Tests cover wrapper duplication, retries with missing token usage, missing cache
details, and rejecting original-plus-replayed artifacts that reuse request IDs.
The fifth test uses the real recovery merger to check retained responses from
earlier failed executions without adding their rolled-up HTTP attempts twice.
Missing responses are distinguished from responses without reported usage.
A [validation receipt](traffic_review_runs/local_policy_holdout_v10/resource_usage_v3_validation.json)
confirms that all previous totals across five completed stages remain unchanged.
All-attempt token totals remain null when an attempt's usage is unavailable.
CPU-only [job `8766448`](traffic_review_data/local_policy_holdout_v10/resource_completion_schedule.json)
has completed after evaluator job `8766203`, reporting all four original stage
directories without new inference. It reconciles 1,751 HTTP requests and
2,599,627 tokens. Its equivalent manual command
(for an absent output only) is:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.resource_usage_report \
  --pipeline traffic_analysis/traffic_review_runs/local_policy_holdout_v10 \
  --output traffic_analysis/traffic_review_runs/local_policy_holdout_v10/resource_usage.json
```

The [source-baseline sensitivity](traffic_review_runs/local_policy_holdout_v10/baseline_reference_sensitivity_v1.json)
retains 485 counted source records. Optimistic extra-record lower bounds are 14
against the primary reference and 11 against the supplemented reference. The
zero missed-unit lower bound permits unresolved anchors to match any unit in
the same clip; it does **not** establish zero actual misses. Only 469 primary
units or 472 supplemented units have unambiguous matched representatives.
The supplementary evaluator additionally reports every accepted merge containing
an unresolved member. Its strict lane/time subset requires all members to bind
to the same known unit, preventing an unresolved suppressed child from inheriting
the root's apparent correctness. Known-root/unknown-child, same-unit and mixed-unit
cases pass the [accounting checks](traffic_review_data/local_policy_holdout_v10/reference_sensitivity_validation.json).
This is a separately versioned diagnostic; the original evaluator and policy
remain unchanged.

## New-window source timing diagnostic

The [speed-timing sample](traffic_review_data/speed_timing_v10/selection.json)
selects twelve detector-backed source events by a fixed SHA-256 ordering:
two estimated and one rejected case in each automatic L3/L4 × car/truck stratum.
These are source labels, not independently confirmed class strata. All selected
events have a complete ±1.6-second source window. The visual review protocol and
selection are fixed before the new timing annotations. Three reused Astra
reviewers see the original proposal context and unscaled native source crops,
without automatic speeds, earlier reference answers or candidate decisions.
They bracket a consistent leading near-road front at y=260, 300 and 330; source
identity and lane uncertainty remain explicit. No human review is used.

The [mechanical speed audit](traffic_review_data/speed_timing_v10/automatic_speed_audit.json)
recalculates all 485 baseline records from source trajectories and the unchanged
calibration, reproducing every stored diagnostic and all 218 mph estimates.
This checks implementation reproducibility, not physical accuracy. The
[timing report](traffic_review_data/speed_timing_v10/report.json) then compares
the sampled estimates with source-frame interval timings over the same 20.859 m
provisional y=260-to-330 distance. All eight estimated cases have supported
identity and matching lane. All eight estimates lie inside the model-reference
timing intervals; their median absolute difference from interval midpoints is
0.448 mph. However, those intervals are **6.50–19.44 mph wide** (median 12.02 mph),
so the midpoint difference does not establish sub-mph precision or independent
absolute accuracy. Of 23 available automatic gate-time checks, 17 lie inside
the reference brackets; six fall outside by 0.002–0.028 s. One estimated case
has no observed automatic y=260 bracket, retaining its robust trajectory fit
but no fixed-two-gate estimate.

All four rejected controls remain excluded. Three physical vehicles can be
timed despite the automatic trajectory-quality rejection. The fourth,
`B:live_v10:1368`, has a box on a car carried by a transporter; its transporter's
front can be timed, but the proposed target is wrong. A successful visual
timing does not promote a rejected source speed or change the frozen dashboard.

The [pixel and uncertainty receipt](traffic_review_data/speed_timing_v10/timing_validation_receipt.json)
covers all 588 initial native panels and 108 supplementary panels. Initial
crop interiors match source pixels; the four supplemental sheets reproduce
all RGB pixels, including titles and markers, from exact recorded PTS. The
first supplemental replay assumed an incorrect row stride and tick width;
the archived renderer resolves that mismatch without changing evidence.

The first attempt to seal the detailed evaluator before any answer existed
correctly rejected because two annotations had already finished during its
implementation. The [evaluation receipt](traffic_review_data/speed_timing_v10/evaluation_freeze.json)
discloses this ordering; no reference timing values were used to choose the
sampling rule or fit an acceptance threshold. This is a post-hoc timing
diagnostic, not an additional prospective acceptance claim. It uses three
Astra source-review tasks and one technical renderer follow-up, zero new
candidate inference requests, and the same provisional distance calibration.
The main Qwen/JEV pair/guard/front validation continues independently.

## Whole-unit front, lane and crossing-time review

The synchronized count graph still inherits an incorrect L2 lane for one
truck because its earliest event uses a box spanning the cab and trailer.
The whole-box bottom center is displaced from the cab's front. The
[front-review plan](traffic_review_data/unit_crossing_v8/plan.json) tests all
four accepted vehicle groups, including those without a known lane error.
Qwen and JEV receive matched source views showing every eligible detector
proposal, its bottom-center dot, and the original one-dimensional counting gate.

The first decision selects a proposal that can localize the physical vehicle
front, or `unknown`. The tool then computes that track's crossing candidate and
retrieves eight dense source frames from 0.2 seconds before to 0.5 seconds after
it, packed as four native two-panel images. A second decision identifies a
visible physical-front crossing interval and verifies the proposed lane.
Unknown decisions leave both unit lane and crossing time unresolved. The
count graph, canonical IDs, type suggestions, source baseline and invalidated
speeds remain unchanged.

This comparison allows at most 16 new local requests. Its output keeps original
source timestamps and explicit scenario-time overrides separate. The frozen
identity evaluator reads only original top-level source times, so the new
report scores crossing proposals directly against Astra's source brackets;
it does not use the old timing metric to claim an improvement. Unknown lanes
are included in a separate lane bucket so totals and flow remain conserved.
The [completed report](traffic_review_runs/unit_crossing_report_v8.json) separates
the two outcomes:

| Condition, four accepted vehicle groups | Resolved units | Correct lane | Crossing interval overlaps Astra bracket | Median absolute error against Astra's point time |
| --- | ---: | ---: | ---: | ---: |
| Parent earliest-event rule | 4 | 3/4 | No interval proposed | 0.0945 s |
| Qwen front selection and dense timing | 4 | 4/4 | 4/4 | 0.0168 s |
| JEV front selection and dense timing | 4 | 4/4 | 0/4 | 0.1335 s |

Both models select the same proposal for every group. For the L2/L3 truck,
they select the cab track 447 instead of whole-truck track 490, restoring L3.
Across the same 141 unambiguously matched vehicles, lane agreement returns
from 137 to **138**, equal to the original source baseline. This fixes the
merge-induced regression; it does not fix the three other baseline lane errors.

Timing decisions differ despite identical dense inputs. Qwen's four intervals
all overlap the existing Astra source brackets; JEV's first three intervals
are early and the fourth is late. The JEV interval gaps range from 0.033 to
0.133 seconds, so this is not a floating-point boundary discrepancy. Qwen
passes both development checks; JEV passes the lane check and fails timing.
The four-group sample is small and reused, so these results select **Qwen for
whole-unit front/crossing review** and require independent validation.
JEV remains the candidate for short type suggestions and synchronized identity
guards, where its earlier matched results were better or equivalent.

Both dashboards preserve all 154 source records and 149 counted representatives,
the count bounds of three misses/seven extras, every type suggestion, and all
45 provisional speed values. The merged vehicles' speeds remain invalidated.
Only the four canonical lane/time proposals change. There are **16 new HTTP
requests**, eight per backend, with zero errors and no new Gemma calls or Astra
tasks. Median per-unit time for both stages is 14.89 s for Qwen and 9.45 s for
JEV. The selected replay represents **287 requests**, including 279 reused
type/pair/guard operations and eight Qwen front-review operations; it is not a
newly measured real-time service.

The [integrity receipt](traffic_review_runs/unit_crossing_integrity_v8.json)
redecodes **36 unique source frames**, reconstructs **80 marked source views
and 32 packed dense images**, verifies all four matched proposal and timing
inputs, and checks each override against the exact selected source frames.
Baseline timestamps, count membership, class values and speed invalidation
remain intact. GPU job 8764655 is released after successful completion. The
new scenario-time scores are reported separately; the frozen legacy timing
evaluator and all earlier reports are preserved.

## Evidence and measurements

The reconstructed bank contains 4,857 detector tracks and 43,916 observations.
All 9,761 previously exported crossing-track observations match the reconstruction.
This recovers observations for the 29 appearance associations that were absent
from the old crossing-track export. A detector association still does not verify
that the box is the intended physical traffic unit; a carried car can have its
own detector box.

Tools retrieve earlier/later source frames, compare nearby crossing events, or
inspect a candidate track with one full-frame anchor and enlarged body views.
They preserve source video hashes, presentation timestamps, original crop
coordinates and candidate identity. Source-time lookup handles boundaries between
continuous clips and refuses to cross recording sessions. Box interpolation is
restricted to short observed brackets; extrapolation is disabled.

Two additional views are implemented: a 12-frame timeline packed into four
three-panel images, and four full-resolution frames explicitly bound to each of
two event times. The latter separates an event's identity from a fixed road
position. It does not manufacture detail or treat the road marker as a tracker.
The local model's image processor still resizes inputs, so more panels can reduce
the visual detail available per frame.

The geometry audit finds 481 automatic crossing candidates, 133 events without
an associated detector track, 28 tracks without a forward crossing bracket,
30 with a bracket gap, and three with multiple forward brackets. Among the
candidates, 45 disagree with the ledger's lane and 16 disagree with its crossing
time by more than 0.31 s. These are review flags, not proven errors.

All 139 original provisional speed estimates are reproduced to their stored
precision using the reconstructed tracks and unchanged calibration. This tests
reproducibility, not absolute-speed accuracy. There are still only three
same-scale manual timing comparisons and no independent speed reference.

## Development comparison

`traffic_review_data/benchmark_v1` contains **36 tasks on 33 events**: 16 vehicle
class tasks (six cars, six trucks, four unresolved) and 20 event-validity tasks
(eight independent vehicles, ten duplicates, two false triggers). It preserves
the original images from the earlier local development pilot and adds four
historically reviewed, automatically definite events. Historical references are
stored separately and are not supplied to inference or evidence tools.

These are **not the user's original 32 vehicle-class cases**. The missing
`paired_results.csv` and four-frame images are still required to test 26/32.
Historical labels are not independent human validation.

The three conditions use the same initial images and task choices:

* `baseline`: direct decision from the initial four images.
* `context`: mandatory source retrieval before one decision; inspect the
  associated track when available, otherwise retrieve earlier frames.
* `agent`: the model can choose up to two evidence retrievals before deciding.

All backends use the same available actions. Gemma and base Qwen return a JSON
option code. JEV chooses among at most 16 options through its decision adapter.
JEV probabilities are not calibrated confidence estimates for this domain.
The earlier short-prompt pilot remains a comparator; merely improving on a
weaker new prompt is not sufficient.

All nine conditions completed without missing/error decisions: 324 task results
and 330 logical model operations. [Full comparison](traffic_review_runs/report_v2.json)
and [per-case decisions](traffic_review_runs/paired_decisions_v2.csv) retain
group results, baseline regressions and actual tool use.

| Backend | Condition | Type /16 | Status /20 | Correct duplicate identity /10 | Independent records proposed for suppression /8 | Model operations | Evidence retrievals | Median end-to-end s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | Direct | 10 | 10 | 6 | 6 | 36 | 0 | 6.69 |
| Gemma | Required context | 10 | 11 | 4 | 5 | 36 | 36 | 6.67 |
| Gemma | Agent chooses tools | 10 | 11 | 6 | 6 | 36 | 0 | 6.74 |
| JEV | Direct | 11 | 10 | 3 | 6 | 36 | 0 | 6.55 |
| JEV | Required context | 10 | 11 | 2 | 4 | 36 | 36 | 6.16 |
| JEV | Agent chooses tools | 11 | 10 | 3 | 5 | 42 | 6 | 8.19 |
| Qwen | Direct | 10 | 10 | 2 | 1 | 36 | 0 | 9.24 |
| Qwen | Required context | 11 | 14 | 3 | 0 | 36 | 36 | 9.13 |
| Qwen | Agent chooses tools | 12 | 12 | 2 | 2 | 36 | 0 | 9.85 |

An independent-record suppression proposal can replace a reference representative
with another record of the same physical unit. This column is a warning about
decisions, not a count of physically missed vehicles; unit accounting is separate.

Gemma and Qwen never used the optional tools. JEV retrieved six track views but
did not improve aggregate type agreement. Changed answers without actual
retrieval are prompt effects, not evidence of a video-tool benefit. Qwen's agent
condition preserved one of four unknown types; every other condition preserved
zero. The strongest retained short-prompt type baseline remains Qwen **13/16**
(12/12 known types, 1/4 unknown), versus Gemma and JEV 12/16 (12/12, 0/4).
None of the new type conditions beats it.

Qwen with mandatory context matched all eight independent controls, five of ten
duplicates and one of two false triggers. Its 14/20 status total is the strongest
new result, but on the 16 event cases shared with the older pilot it ties the
older short-prompt Qwen at 11/16. Duplicate identity is correct for only 3/10.
No condition is accepted for automatic suppression.

Latency and token usage are retained per operation. `model_calls` counts logical
client operations; the original client's internal HTTP retries are not logged
individually. Hardware and the serving-recovery record are in
[environment_v2.json](traffic_review_runs/environment_v2.json). Two visual JEV
smokes timed out with 1,024-token prefill chunks and no CPU offload. Both completed
after switching to full-window prefill and 4 GiB offload per GPU. The two settings
changed together; this is a working recovery, not an isolated causal diagnosis.
The allocated four-GPU server was released after the experiments. Qwen denotes
the base chat path of the downloaded Qwen-based checkpoint; JEV enables its
decision adapter. The checkpoint revision and compatibility patch are recorded
in [QWEN.md](QWEN.md) and the environment receipt.

A later [full-weight check](traffic_review_data/local_model_weight_integrity_v1/report.json)
compares all 18 base-weight shards and the decision adapter (56,014,508,552 bytes)
with public Hugging Face LFS SHA-256 values at revision
`9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a`. All 19 files match; their metadata
is stable during reading. CPU-only job `8766937` completes successfully without
model calls. The [validation receipt](traffic_review_data/local_model_weight_integrity_v1/validation_receipt.json)
also confirms the original configuration hashes remain unchanged. This verifies
on-disk files after inference started; the original pre-run receipt is preserved,
and remote Gemma weights are not established by this check. Its 56 GB CPU/NFS
read overlaps v10 inference, so observed pipeline timings are not an isolated
performance benchmark.

## Temporal evidence and physical-unit pairs

Giving Gemma 12 source frames instead of the initial four did not help the
short single-event status prompt: both conditions scored **8/20**, labeling every
case independent. Each condition used 20 actual HTTP requests. More frames alone
did not solve the identity question.

A separate balanced development set asks whether two event records represent
the same physical traffic unit. Its 20 pairs contain eight same-unit pairs,
eight different-unit pairs and four pairs involving a false trigger. These pairs
overlap the development events and use historical labels. They are not an
independent validation set. The model never receives those labels.

| Condition | Total /20 | Same unit /8 | Different units /8 | False-trigger pairs /4 | Wrong different-unit merges | False-trigger pairs merged | Actual HTTP requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma, 12-frame timeline | 13 | 6 | 7 | 0 | 1 | 1 | 20 |
| JEV, 12-frame timeline | 13 | 6 | 4 | 3 | 4 | 0 | 20 |
| Qwen, 12-frame timeline | 11 | 5 | 6 | 0 | 1 | 2 | 20 |
| Gemma, event-bound frames | 10 | 2 | 8 | 0 | 0 | 0 | 20 |
| Gemma, verify every merge with event-bound frames | 9 | 2 | 7 | 0 | 0 | 0 | 28 |

All three models incorrectly merged the same pair of different trucks,
`pair_8ee30b0f833d`. Offline agreement between models did not remove this error.
Do not treat consensus as independent evidence.

The live conditional policy first uses the timeline, then retrieves event-bound
frames for every definite same-unit proposal, without revealing the first answer
to the verifier. Disagreement becomes unknown. Its first-stage prompts and
answers reproduce the prior Gemma run. Eight proposals triggered verification,
for 28 actual requests and no retries. It blocked both wrong merges, but also
rejected four of the six correct proposals. The two retained correct relations
connect three records of one carrier. Their experimental scenario reduces the
675-record baseline to 673 units, with no known mixed-reference component.
This is only two corrected duplicate records in development data.

Median end-to-end latency was 6.48 s for Gemma timeline, 5.81 s for JEV timeline,
8.01 s for Qwen timeline, 5.81 s for Gemma event-bound frames and 6.54 s for the
conditional policy. The median does not show the full cost of the eight second
requests. [Follow-up report](traffic_review_runs/followup_report.json) and
[pair comparison CSV](traffic_review_runs/pair_comparison.csv) include cumulative
latency, HTTP timings, token usage, graph conflicts and reference-unit accounting.
All 148 follow-up HTTP requests are logged individually; there were no retries
or terminal errors. Tokenizers differ and no dollar savings are inferred.

The event-bound and conditional policies were developed after inspecting errors
on these same pairs. Their zero observed wrong merges are not an independently
measured precision guarantee. JEV's 3/4 false-trigger-pair result is also too small
to justify assigning it that task automatically. Preserve these as candidates
for blinded validation, not production model roles.

## Event accounting and dashboard contract

Each `dashboard_review.json` contains the immutable baseline, model evidence,
geometry diagnostics, proposed canonical identity links and separate experimental
aggregates. Unknown vehicle type retains a counted unit. A duplicate without a
usable identity link is retained. Self links, missing or cross-session parents,
cycles and chains into unresolved parents cannot suppress units in the scenario.
Structurally valid links can still be visually wrong; scenario counts are never
labeled accepted traffic measurements.

The exporter keeps lane/class totals consistent, uses the actual 1,260.064 s
observation duration, and invalidates scenario speed when a proposed identity
merge or unresolved event would make the original measurement unsafe to reuse.
Lane/time candidates are visible for review and do not overwrite the baseline.
The existing `results/dashboard.json` is unchanged.

Pairwise same-unit relations use undirected equivalence components, with the
earliest event as the deterministic representative. A triangle of same-unit
relations is valid equivalence; contradictory different-unit evidence rejects
the component. The emitted canonical links are acyclic. Components spanning
more than three seconds are rejected. A changed representative is not a new
verified front-crossing timestamp. Merged units explicitly require whole-unit
type review, and their old speeds are invalidated.

Historical unit accounting covers 141 physical-unit reference groups, including
parents reached through manual duplicate links. It uses optimistic one-to-one
matching and reports lower bounds on missed units and extra anchors, plus wrong
mixed-unit components. Unknown external anchors can hide additional errors.
The conditional pair scenario reduces the extra-anchor lower bound from 56 to
54; the missed-unit lower bound remains zero. These are not full-video accuracy
figures. A wrong merge can coexist with a correct aggregate count when another
duplicate compensates for it.

## Prepared operational workload

The source-only [workload](traffic_review_data/workloads/queue_v1/preparation.json)
covers all **440 queued events**, including **285 already-definite events** and
155 uncertain events. It contains 440 type tasks, 440 status tasks, 1,055 nearby
candidate pairs, 272 identity/lane/time review items and 96 speed-eligibility
items. Initial frames use actual PTS and continuous-session boundaries.
No historical labels were loaded to construct this workload. Inputs are ready;
the 440-event workload has **not** undergone full inference or independent
validation. Preparing inputs is not reviewed coverage.

## Initial human-reference package (superseded by authorized Astra validation)

[The blinded full-clip package](traffic_review_data/blind_validation_v1/README.md)
freezes clips 005, 010, 020 and 026. It exposes original videos and blank annotation
fields, without detector proposals or model answers. A reviewer must enumerate
all physical vehicle crossings so missed detections can be measured.

The scorer requires completed, independently produced blind annotations before
scoring. It uses one-to-one time/position matches, reports missed and extra units
separately, measures lane/class agreement and crossing-time error, and flags
ambiguous matches for adjudication. These clips share the existing camera/session;
they do not test transfer to a new session or camera. This initial human package
remains blank. The later user-authorized Astra references and their separately
scored results are documented above; human completion is no longer required.

## Reproduce locally

From the repository root:

```bash
.venv-client/bin/pip install -r traffic_analysis/requirements-traffic-review.txt
.venv-client/bin/python -m traffic_analysis.traffic_review.prepare
.venv-client/bin/python -m traffic_analysis.traffic_review.track_bank
.venv-client/bin/python -m traffic_analysis.traffic_review.routing
.venv-client/bin/python -m traffic_analysis.traffic_review.geometry
```

The frozen input manifest already exists; `prepare_cases` deliberately refuses
to overwrite it. Start the local server with `sbatch traffic_analysis/traffic_server.sbatch`.
Run the Qwen/JEV client on that allocated node, because the server binds localhost.
For Gemma, supply the private access file without publishing it.

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.run \
  --backend gemma --mode agent --access-file .runtime/gemma-original/access.json \
  --output traffic_analysis/traffic_review_runs/a_new_run
.venv-client/bin/python -m traffic_analysis.traffic_review.evaluate \
  --run traffic_analysis/traffic_review_runs/a_new_run
.venv-client/bin/python -m traffic_analysis.traffic_review.export \
  --run traffic_analysis/traffic_review_runs/a_new_run \
  --output traffic_analysis/traffic_review_runs/a_new_run/dashboard_review.json
```

Thirty-eight evidence/accounting/validation tests and three client tests pass. They cover actual
PTS boundaries, disabled access to extra evidence, label isolation, interpolation
gaps, duplicate cycles, unchanged baseline counts, speed invalidation/reproduction,
one-to-one matching, pair equivalence and conflicts, definite-answer verification,
operational workload coverage, HTTP retry metering, and rejection of unfilled
validation references:

```bash
.venv-client/bin/python -m unittest discover -s traffic_analysis/traffic_review -t . -p 'test_*.py'
PYTHONPATH=traffic_analysis .venv-client/bin/python -m unittest traffic_analysis.test_qwen_client
```

Frozen comparisons and conditional-pair runs can be summarized without inference:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.report
.venv-client/bin/python -m traffic_analysis.traffic_review.followup_report
```

For a new conditional-pair experiment, choose a fresh output directory:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.verify_pairs \
  --backend gemma --access-file .runtime/gemma-original/access.json \
  --output traffic_analysis/traffic_review_runs/a_new_pair_run
.venv-client/bin/python -m traffic_analysis.traffic_review.pair_review score \
  --output traffic_analysis/traffic_review_runs/a_new_pair_run
.venv-client/bin/python -m traffic_analysis.traffic_review.pair_accounting \
  --run traffic_analysis/traffic_review_runs/a_new_pair_run \
  --output traffic_analysis/traffic_review_runs/a_new_pair_scenario
```

Inference versions are retained in `traffic_review_runs/source_v2`,
`source_archives`, and the conditional run's `source` directory. Earlier pair
sources were reconstructed and required to match the hashes recorded before
inference; [the receipt](traffic_review_runs/source_archives/receipt.json) explains
this provenance. Later reporting/evaluation fixes are recorded separately.
The original runner hashed the entire source directory, including unused helper
files. One intermediate, unused timeline-helper version is not archived; its
recorded hash is retained in the receipt. All sources used by main inference and
all follow-up inference versions were verified against their recorded hashes.

The original 32-case images/CSV remain unavailable. The supplied ZIP contained the Gemma
client and access configuration, not those cases. The remote main branch was
`190c5ed6bf46a40f4809065fe7a171184234a22d` at the initial audit.
The later authorized Astra validation removes the earlier human-annotation
dependency; its remaining model and coverage errors are reported above.
Independent absolute-speed references would support a stronger speed-accuracy
claim; their absence does not prevent reporting the existing calibrated speeds
as provisional.

[The initial-stage audit](traffic_review_runs/completion_audit.json) checks 16 run
source records, 2,421 evidence references (1,109 unique files), and 14 unvalidated
dashboard overlays. Original output files remain unchanged. That receipt
predates the Astra validation and does not summarize the later experiments.
The broader objective remains active: original-32 acceptance is unavailable,
and later experiments retain type, event-identity, coverage and lane errors.

All work is local. No upload, push or deployment has been performed.
