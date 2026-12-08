# Nighttime traffic counts on I-95 at camera 403028

The JEV/Qwen v10 validation and matched Gemma control are **complete**.
On 347 eligible event-level records against the supplemented Astra reference,
JEV agrees on 299 (86.2%) and Gemma on 246 (70.9%). Gemma does better on trucks
(36/45 versus 31/45), while both preserve zero of 14 reference-unknown types.
The original reference scores are 299/344 and 246/344; original-32 inputs remain
unavailable. The Gemma comparator was added after JEV results were known, using
the same images and core prompts without tuning.

The original count report passes its primary checks, but supplementary references
expose **two wrong merges**; robust count acceptance fails. Qwen fixes lanes on
two reference-eligible merged units, but their crossing-time error increases
from a median 0.042 to 0.650 seconds. The frozen v8 Gemma trajectory extension
also fails, adding seven wrong merge groups. Automatic updates remain disabled.
The local v10 workflow uses 1,751 requests and takes 4.19 hours including allocation
handoff for six minutes of video; the separate Gemma control uses 349 requests.
All queued experiments have finished and GPU resources are released. See the
[completed task acceptance](traffic_review_runs/local_policy_holdout_v10/completed_task_acceptance_v1.json)
and [current objective and remaining work](TRAFFIC_REVIEW_GOAL.md).

A subsequent [whole-unit time-window experiment](traffic_review_runs/whole_front_v3_report.json)
also fails: Qwen/JEV/Gemma match only 1/3/2 of six reference crossing intervals,
and none flags either mixed-unit group. Its 56 requests and failed dashboards
are retained, without changing the selected source pipeline. Later simultaneous
identity views are prepared, but have not yet been tested by a model.

The new [same-scale timing diagnostic](traffic_review_data/speed_timing_v10/report.json)
checks eight estimated speeds and four rejected controls without human review.
All eight estimates lie inside Astra source-frame timing intervals, with a
0.45 mph median difference from their midpoints. Those intervals are 6.5–19.4 mph
wide; this is not an absolute-accuracy or sub-mph-precision claim. Rejected
controls remain excluded, including one track following a carried vehicle.

For the local Qwen/JEV alternative to the Gemma review client, see the
[environment setup and reproducible development pilot](QWEN.md).
For adaptive visual tools, evidence audits and the original Astra benchmark
acceptance criteria, see [tool-assisted vehicle review](AGENTIC_REVIEW.md).
The [JEV / Gemma / Qwen traffic-review objective](TRAFFIC_REVIEW_GOAL.md)
also covers event validity, identity, lane/time checks, speed eligibility and
dashboard accounting.
Current source-frame tools, development comparisons, dashboard review exports
and the independent annotation package are documented in
[source-grounded traffic review](TRAFFIC_REVIEW.md).
Development comparisons and the user-authorized
[Astra-reference validation](ASTRA_VALIDATION.md) are complete, without human
review. Gemma matched 54/63 type records, JEV 53/63 and Qwen 51/63; all three
missed the three reference-unknown types. Conditional source-frame verification
removed four duplicate records without increasing the missed-unit lower bound.
The original 32-case inputs remain unavailable, so no historical 26/32 result is
claimed. These are model references, not human ground truth.
The subsequent [body-evidence experiments](BODY_EVIDENCE_EXPERIMENTS.md) were
rejected after regressions. A fresh-context Astra countercheck confirmed 25
crossings in selected windows, including the five unrepresented units, but
disagreed on three uncertain type labels. The original results remain frozen.
The [missed-vehicle recovery experiments](RECOVERY_EXPERIMENTS.md) also remain
experimental: repeated Gemma checks confused many reflections with vehicle
fronts, while the detector veto lost the only previously unrepresented front.
They do not add events to the original counts.
The subsequent [reserved-clip confirmation](ASTRA_CONFIRMATION.md) freezes the
selected Gemma/verified-pair policy before new Astra references. On 96 reference
vehicles it removes six extra records without increasing the ten missed units;
contradiction checks reject three remaining wrong pair claims. Type agreement
is 49/57 eligible records, still 0/2 unknown. These limits remain unresolved.
The [new-acquisition validation](LIVE_VALIDATION.md) then tests a frozen
shape/context extension on three fresh minutes from the same camera. It adds
no type benefit: direct Gemma and the extension both match 16/17 eligible
records, at 20 versus 41 type requests. Verified pairs remove two extra records
without increasing the missed-unit lower bound of five. The sample has no
reference-unknown types and exposes a bus outside the three-choice type policy.
The extra type stage is not adopted; [development results](SHAPE_CONTEXT_EXPERIMENTS.md)
and all raw outputs are retained.
The [expanded-class and whole-unit experiments](WHOLE_UNIT_TYPES.md) identify a
more targeted candidate: retain ordinary Gemma and verified pairs, then let JEV
review all anchors of a merged unit. It fixes the new bus and raises unique-unit
class agreement from 26/30 to 27/30 without changing counts; Qwen gives the same
whole-unit result. Both retain agreement on eight older truck groups. This is
development selection, not acceptance. A subsequent prospective three-minute
test finds one accepted merge of two distinct cars, increasing missed units
from at least three to four. JEV adds no type gain and fails to flag that identity
conflict. Automatic count changes by this candidate are rejected; the
[prospective report](traffic_review_runs/whole_unit_holdout_report_v4.json)
retains all 92 requests, seven Astra tasks and the failed experimental output.
The subsequent [identity-view comparison](TRAFFIC_REVIEW.md#identity-guard-matched-source-view-experiment)
tests an actual source-frame bridge tool against the saved anchors. Qwen with
bridge crops blocks the bad car merge and retains all 17 applied true pair
edges; the latest acquisition returns to at least three misses and two extras.
JEV on saved anchors achieves the same applied count result. Broader controls
retain errors, and all these samples are reused development data. The next
Qwen guard and JEV alternative were frozen before the next acquisition. That
[prospective identity test](TRAFFIC_REVIEW.md#prospective-identity-guard-test-no-additional-benefit)
is now complete and adds no benefit: both keep two correct duplicate links and
accept two incorrect pavement/vehicle links. Gemma's underlying scenario has
two misses and one extra by count bounds, but the false canonical anchors remain;
net count improvement does not pass source-identity acceptance. Each guard adds
four calls without changing the result. Gemma type agreement is 17/19 eligible
records; no reference-unknown vehicle occurs. The local trial records 50 HTTP
requests and seven Astra tasks, with all GPU resources released. All dashboards
remain experimental and earlier results are preserved.
The [anchor-grounding follow-up](TRAFFIC_REVIEW.md#anchor-grounding-boxes-masks-and-selective-conflicts)
tests pixel masks against boxes on all 117 events from three reused acquisitions.
Requiring a mask for every anchor is rejected after losing real duplicates.
A selective box/mask conflict rule instead flags three of five nonvehicle
anchors without flagging any of 110 vehicle-body anchors; it retains six real
duplicate groups and repairs the two v5 false canonical links. This is post-hoc
development selection, with no new type calls or independent acceptance. The
candidate was frozen for a new 360-second test. All 234 local image inferences and
their masks are retained; GPU job 8761156 completed and released its resources.
That [prospective test](TRAFFIC_REVIEW.md#prospective-anchor-test-partial-repair-identity-acceptance-fails)
is complete and fails overall identity acceptance. Against 54 Astra-reference
vehicles, Gemma's verified pairs reduce extra-record bounds from nine to three
while misses stay at five. Qwen adds six calls without changing the result. The
mask rule repairs one of two pavement/vehicle links, detects one of four false
anchors, and excludes no physical-body records; the remaining invalid group
prevents promotion. Gemma type agreement is 36/40 eligible records, including
0/1 unknown and a regression among already-definite labels. The trial records
100 HTTP requests, 58 local mask inferences and eight Astra tasks; GPU resources
are released. The original 32-case and independent-speed targets remain open.
The [exact-anchor crop follow-up](TRAFFIC_REVIEW.md#exact-anchor-crop-jev-presence-candidate)
now finds a separate JEV role on reused footage: judge whether a source point
belongs to a physical vehicle. A full-frame-plus-crop view identifies all four
false anchors without rejecting any of 54 body records. JEV's type score remains
below Gemma, so the candidate keeps Gemma types. Its replay removes both invalid
identity groups, retains four true groups and reduces extras from three to one,
with five misses unchanged. These are development results; the previous failed
prospective result is preserved. This stage makes 349 HTTP requests including one protocol probe,
with no additional Astra review and all GPU resources released.
The [complete earlier-cohort regression](TRAFFIC_REVIEW.md#jev-presence-regression-real-part-exclusion-rejects-the-rule)
then rejects that direct deletion rule: JEV identifies four of five known false
anchors but also labels one of 110 physical-body records nonvehicle. A separate
source-only Astra diagnostic confirms a trailer rear-wheel/underbody association.
All six real duplicate groups survive and missed-unit counts stay unchanged,
but the mistaken deletion cannot be accepted merely because another record of
the same truck remains. The regression records 117 HTTP requests, one Astra
diagnostic and a released GPU job. Original references and failed outputs remain
available; automatic count updates are not enabled.
The [matched confirmation comparison](TRAFFIC_REVIEW.md#conditional-presence-confirmation-single-frame-check-beats-temporal-extension)
then finds a bounded candidate: JEV asks a separate physical-part question only
for its proposed deletions. On all nine routed old records, anchor-only JEV
retains the real trailer part and all eight correct nonvehicle proposals.
Extra temporal crops lose one correct exclusion, so they are not selected.
Across all 175 reused events, this replay preserves ten genuine groups and
removes four invalid groups, with no known physical-record exclusions. Its
54-request comparison is complete. These are development results.
The [new six-minute validation](TRAFFIC_REVIEW.md#prospective-conditional-presence-test-confirmed-deletion-misses-a-real-car)
then rejects the frozen candidate: its only final deletion is a real car, also
confirmed in a separate Astra diagnostic. Compared with Gemma plus verified
pairs, missed-vehicle bounds rise from eight to nine and extras remain six;
Qwen adds no observed correction. The primary references contain 96 vehicles,
and neither of two false source records is detected by the final rule. Diagnostic
disagreement on one pavement boundary and one vehicle type is preserved without
replacing the original scores. Gemma agrees on 45/53 type records, including
0/2 unknown, with four regressions among already-definite eligible records.
The stage records 254 candidate HTTP attempts, including one interrupted attempt
without a saved response, and 10 Astra task submissions. GPU jobs are released.
The JSON export is experimental; its 26 speeds remain provisional and automatic
updates are not enabled. Original-32 acceptance remains unavailable.

**Event-level correction:** the [full trajectory audit](TRAFFIC_REVIEW.md#event-trajectory-audit-point-occupancy-is-not-event-validity)
finds that the two pavement-point records above actually follow real vehicles.
All 97 source events represent 90 vehicles; exact-point occupancy is separate
from whole-event validity. With unchanged model answers and primary vehicle
enumeration, corrected misses/extras are 6/7 automatically, 6/4 with Gemma and
verified pairs, and 7/4 after conditional JEV. Qwen has no added correction.
No whole-event false trigger is confirmed in this acquisition, so the old 0/2
claim cannot measure event-level false-trigger recall. JEV still deletes one
real car and remains rejected. Gemma now scores 46/54 solely because a formerly
unresolved event association becomes eligible; unknown remains 0/2. Three
additional Astra tasks perform this audit with no new candidate HTTP requests.
The old results are preserved, and earlier cohorts are flagged for the same
event-versus-point review before further policy selection.
The [complete earlier-cohort audit](TRAFFIC_REVIEW.md#earlier-cohort-trajectory-audit-the-presence-selection-basis-is-withdrawn)
now covers all 175 events in v3–v6. All represent identifiable vehicles; the
earlier 8/9 false-trigger success claim is withdrawn for event-level validity.
The selected JEV rule deletes six redundant records and the only records for
two real vehicles: misses increase from 12 to 14, extras fall from six to four,
and total error stays 18. All 14 parent groups are genuine, including four
previously judged invalid from point occupancy. Four additional Astra tasks
and source-pixel checks complete the correction without new candidate calls.
The selection rationale is withdrawn; automatic deletion remains disabled.

The [whole-event pair experiment](TRAFFIC_REVIEW.md#whole-event-pair-routing-development-gain-from-gemma-trajectory-evidence)
then tests explicit duplicate links on 272 reused events. Gemma with trajectory
evidence and graph checks removes three more duplicate records, reducing extras
from 10 to seven while misses stay at 18 and no invalid group is added. Qwen and
JEV alternatives increase misses. The selected Gemma condition uses 12 new pair
requests; its output equals the 21-request two-stage condition on every event.
This post-hoc selection is frozen for a new six-minute acquisition, with Astra
whole-event association and separate point-occupancy judgments. It is not yet
independently validated. The matched comparison and preserved API-limit recovery
use 85 actual HTTP requests; the GPU job is released.

The [fresh v8 test](TRAFFIC_REVIEW.md#prospective-v8-measurements-complete-references-gemma-quota-interrupts-pair-validation)
has complete Astra references: 145 confirmed vehicles plus 0–1 terminal
uncertainty, and 154 source-event associations with one identity unresolved.
Gemma finishes all 77 type requests and agrees on 56/76 eligible records,
including 0/4 unknown. Its daily quota then interrupts base pair review after
84 successful pairs and one failed pair, leaving 77 unrequested. The complete
pair policy cannot yet be evaluated; missing answers are not filled in. JEV's
154 point requests finish, all failed attempts remain recorded, and GPU jobs
are released. This acquisition uses 335 HTTP attempts and six Astra tasks.
The [partial report](traffic_review_runs/trajectory_pair_holdout_partial_report_v8.json)
separates completed type/point scores from the pending count/identity test.

The [archive event audit](TRAFFIC_REVIEW.md#archive-trajectory-audit-and-motion-clock-correction)
now covers all 203 in-clip records from both original archive comparisons.
The [corrected pair-review entry point](TRAFFIC_REVIEW.md#corrected-inference-entry-point-for-multi-clip-evidence)
also applies the clip/session clock fix to future inference inputs; four
real-source regression tests pass without new model calls. Frozen v8 inputs
and its quota recovery remain unchanged.
It corrects a clip/session-time mix-up in 38 new trajectory contexts and
re-inspects them. Four previously reported false events represent real vehicles;
the reserved candidate's corrected misses/extras are 7/6, with its model answers
unchanged. Unknown types remain unresolved. This stage uses six Astra tasks
and no candidate requests or GPU allocation. The [v8 recovery plan](TRAFFIC_REVIEW.md#frozen-v8-quota-recovery-is-prepared)
completed after the quota reset. Jobs `8766258`, `8766356` and `8766358`
finish the 78-pair recovery, Qwen guard and routed Gemma trajectory review,
reusing all 154 JEV point answers. The [final v8 report](traffic_review_runs/trajectory_pair_holdout_report_v8.json)
rejects the added trajectory stage: seven wrong merge groups increase missed-unit
lower bounds from three to ten. All 482 attempts, including the four earlier
failed attempts, remain counted. Original results and failure records are preserved.

The archive contains 100 videos from 13 Maryland traffic cameras. This pilot uses 27 nighttime clips totaling 21 minutes from camera 403028, south of the I-95 interchange with I-195. Traffic on the near carriageway moves toward the lower right of the image. L1 is the auxiliary lane outside the double white line and L5 is next to the median. [Full video index](../MDOT_CHART/video_index.csv)

## Local Qwen and JEV comparison

The [local comparison](TRAFFIC_REVIEW.md#local-qwenjev-comparison-while-gemma-quota-is-unavailable)
completes 308 type requests on the same 77 v8 cases. On 76 eligible records,
short JEV agrees with Astra on 66, short Qwen on 63, and existing Gemma on 56.
All three preserve none of four reference-unknown types. The twelve-frame
tool and a conservative cross-view rule do not improve overall agreement.
These are development comparisons on an already evaluated sample, not
original-32 or prospective acceptance. The separate Qwen pair/count comparison
completes 162 pairs with 191 requests, but fails: the missed-unit lower bound
rises from 3 to 13 while extra records fall from 12 to 6. Reusing JEV types
does not fix these false merges. All 499 new local requests finish without
errors, source evidence is verified, and the GPU is released. Gemma quota
recovery has since completed; its added trajectory stage fails the independent
test above. Neither combination is approved for automatic counts.
[Case-level CSV](traffic_review_runs/local_type_compare_decisions_v8.csv)

A [native-trajectory guard comparison](TRAFFIC_REVIEW.md#native-trajectory-checks-of-accepted-qwen-merges)
adds 36 requests on the 18 edges supporting Qwen's accepted groups. Qwen
confirms every edge; JEV removes two false links, but misses remain 11 versus
the source baseline's three, with eight mixed-vehicle groups still accepted.
Both guard conditions fail count checks. Source frames and graph replays are
verified, inference is not repeated for a corrected export-metadata field,
and the GPU is released.

The subsequent [simultaneous-source tool](TRAFFIC_REVIEW.md#simultaneous-source-evidence-for-pair-identity)
does improve development counts: Qwen and JEV each match all eleven pairs
with shared track evidence; seven unsupported pairs abstain. Both final graphs
retain the source missed-unit lower bound of three while reducing extras from
twelve to seven, with no known false merge group. A source-only control confirms
that the models remove four false merge groups beyond abstention alone. This
uses 22 new requests. It reveals one canonical-event lane regression, and no
independent or real-time acceptance is claimed. JEV is the candidate guard
based on identical decisions and lower measured median latency on this sample.

The [whole-unit front review](TRAFFIC_REVIEW.md#whole-unit-front-lane-and-crossing-time-review)
then fixes the merge-induced lane error on the four accepted groups: both
models choose the same front-localizing proposals. Qwen's four dense crossing
intervals overlap Astra's source brackets; JEV's four do not. Qwen is therefore
the development candidate for front/crossing review. Counts and classes remain
unchanged, speeds remain provisional, and the 16 new requests and all source
images are verified. Independent validation is still required.

## Results

- The [pilot report](pilot_detection_report.docx) covers counts, vehicle classes, hourly flow rates and validation for five lanes. The [60-second annotated video](results/403028_001_annotated.mp4) shows the counting line, vehicle boxes and cumulative crossings over the source footage.
- Each lane was observed for 1,260.064 seconds. Flow in vehicles per hour per lane equals the number of crossings in that lane multiplied by 3,600 and divided by the observed seconds. [Lane totals](results/lane_summary.csv) · [Counts by clip and lane](results/clip_lane_counts.csv)
- The automated run recorded 675 crossings, including 370 passenger cars, 149 trucks, one bus and 155 vehicles of uncertain class. All 675 contributed to flow. The event ledger gives the clip, time, lane, class and evidence for each crossing. [Crossing events](results/crossings.csv)
- Of 397 crossings in L3 and L4, 139 tracks qualified for provisional speed estimates. Their combined median was 66.1 mph. Join the speed table to crossings using `track_id`. Each row reports a speed or an exclusion reason. [Speed estimates](results/speeds.csv) · [Calibration notes](camera_403028/calibration_notes.txt)
- The [archive export](results/dashboard.json) contains camera metadata, source clips, crossing events, lane statistics and manual validation metrics. The [live-window export](results/live_fused.json) contains acquisition times, events, lane flow rates and available speeds from one actual HLS capture. A dashboard can read each file independently.

## Review of uncertain vehicle classes

Reviewers inspected all 155 initially uncertain events in the original footage. In the first pass, they identified 65 passenger cars and 19 trucks. Of 16 events initially retained as vehicles of uncertain class, a second review identified five passenger cars and one pickup. Ten remained unclassified. Of 55 suspected duplicate or false events, 52 were linked to another record for the same vehicle, two were false triggers and one remained unresolved. The automated results above retain their original labels. The event-level review records each later decision.

[Replay by event](vehicle_review/review.html) · [Review of 16 vehicle classifications](vehicle_review/review_vehicle_types_16.csv) · [Review of 55 suspected triggers](vehicle_review/review_triggers_55.csv) · [All 155 reviews](vehicle_review/review_all_155.csv) · [Car-carrier event links](vehicle_review/car_carrier_links.csv)

## Detection and limitations

YOLO11s samples about 10 frames per second. A tracker associates vehicle boxes across frames and checks their direction of travel. A separate method follows paired headlights above and below the counting line and uses the vehicle body's occlusion of the road to reject some reflections. The two sets of observations are matched one-to-one using time and lateral position. Confirmed movements with insufficient evidence of vehicle type retain an uncertain label. Tracks continue across file boundaries within each continuous recording session and reset between the two sessions. [Detection and motion methods](DETECTION.md)

Counts cover the near carriageway at this fixed camera position. Two worn lane boundaries were interpolated, which can shift vehicles near a boundary into the adjacent lane. All 27 clips passed a fixed-background alignment check. [Lane geometry](camera_403028/video_reference.jpg) · [Camera alignment checks](results/pose_checks.csv)

Speed estimates use video timestamps and a local lane-marking interval measured from state orthophotography. They apply to tracks that meet the quality criteria in the two central lanes. The median describes only those qualifying tracks. The manual timings use the same aerial scale. Independent radar or surveyed distances are still needed to establish real-world accuracy. [Manual speed comparison](results/speed_manual_comparison.csv)

Clip 001 was the development clip. Manual and automated counts both totaled 38, with 34 matched vehicles, four misses and four unmatched detections. Clip 018 was withheld until the method was locked. Of 21 manual events, 20 matched, one was missed and there were no unmatched detections. All 20 matched events agreed on lane. Of the 19 with a definite manual class, 17 agreed on class. [Manual review protocol](validation/manual_review_notes.md) · [Clip 018 event matches](validation/matches_018.csv)

## Process one video

With the [detector environment and weights](DETECTION.md#reproduce-inference) available, pass a local MP4 from the fixed view of camera 403028 to the pipeline. From the repository root:

```powershell
python traffic_analysis/live_window.py "MDOT_CHART/expanded_samples/I-95_pilot/403028_I-95_2026-12-03_B15.mp4"
```

This runs detection, tracking, motion fusion and speed estimation on the file. It writes `403028_I-95_2026-12-03_B15.traffic.json` beside the video. Use `--output <path>` to choose another destination. The archive index and pilot reference clip from this repository are used to check the camera view.

- **Counts and flow.** `observation_vehicles` is the total number of automated crossings. Each entry in `lanes` gives the lane count and `flow_veh_h_lane`, calculated from that lane's count and the decoded video duration.
- **Vehicle type.** Each crossing in `events` has a `vehicle_class`. Each lane reports passenger cars, trucks, buses, motorcycles and uncertain events separately.
- **Speed.** Qualifying L3 and L4 events have a `provisional_mph` value. A null value and its `speed_status` explain when an estimate is unavailable. Each lane also reports its number of estimates and median speed in mph.

In the [single-video result for clip 018](results/replay_018.json), 45.034 seconds produced 20 crossing events: 17 passenger vehicles, two trucks and one uncertain. L4 had eight crossings (639.51 vehicles per hour per lane). Seven of the 12 L3/L4 crossings qualified for speed estimates. The L4 passenger vehicle at 10.501 seconds was estimated at 69.87 mph. Manual review counted 21 vehicles in this clip. [Validation matches](validation/matches_018.csv)

Check `status` before using any counts. A different camera view needs its own lane boundaries and counting line. Speed estimates also require a road-distance calibration for that view. When the view cannot be matched to the pilot geometry, the file result leaves lane metrics empty. The workflow has been tested on short nighttime freeway clips.

## Reproduce the analysis

Use Python in the environment described in the [detector setup](DETECTION.md). From the repository root, run the following commands. The full run replaces the generated outputs under `traffic_analysis`.

```powershell
cd traffic_analysis
python infer.py
python check_pose.py
python measure.py
python motion.py
python fuse.py
python speed.py
python evaluate.py --manual validation/manual_crossings_001.csv
python evaluate.py --manual validation/manual_crossings_018.csv
python preview.py
python export_dashboard.py
```

For a new observation from the official live feed, run the command below from the same directory. It captures complete HLS segments, checks that the camera still matches the reference view, and releases the temporary video on completion. The output distinguishes host receipt times from video presentation timestamps. Feeding these observations to the lab dashboard requires a platform-side data connection.

```powershell
python live_window.py --seconds 30 --fused --with-speeds --output results/live_new.json
```
