# Reserved-clip confirmation with Astra: 6 December 2026

**Later reference correction:** the [complete event-trajectory audit](TRAFFIC_REVIEW.md#archive-trajectory-audit-and-motion-clock-correction)
supersedes the association-dependent scores below. All four formerly
`no_physical_vehicle` records associate with real vehicles. One other identity
is unresolved, and one physical vehicle's front crossed before its clip.
With unchanged model answers, the selected candidate's missed/extra-record
lower bounds become **7/6**, and Gemma type agreement becomes **52/59** eligible
records, including **0/1 unknown**. These are reference corrections, not model
gains; the original tables remain below as the historical record.

The selected Gemma type suggestions and conditional pair verification were
tested on four previously reserved clips. The complete policy reduces extra
counted records without increasing identity-based missed units on this sample.
It still fails to preserve uncertain vehicle types, and its raw pair answers
are unsafe to apply without the existing contradiction checks. No automatic
updates are enabled.

This confirmation fixes the earlier post-hoc backend-selection limitation: the
[policy and input hashes](traffic_review_data/astra_confirmation_v2/frozen_policy.json)
were saved before new Astra references or candidate inference. It does **not**
establish equivalence to Astra or replace the missing original 32-case test.

## Sample and reference

Clips 006, 019, 022 and 025 contain 180 seconds from the same camera and recording
session. Astra enumerated 96 physical front crossings: 66 cars, 24 trucks and
six uncertain types. No unresolved count interval was recorded, although some
front positions/times remain visually estimated because of occlusion.

Three existing Astra reviewer agents completed four full-clip annotation tasks,
then four source-anchor association tasks. They had previous context from other
clips but never saw current candidate answers or historical labels. Every
full-clip sheet, including the final source frame, was inspected before source
anchors were supplied. This is a model reference, not human ground truth. The
clips share camera/session conditions and source context may cross adjacent
file boundaries; there is no new-camera or new-day generalization claim.

The source-only routing selected 61 type records, including 48 whose automatic
class was already definite, and 144 nearby event pairs. The type prompt and
pair policy are unchanged from the previous selected configuration. The rejected
body-evidence and motion-recovery experiments are excluded from this policy.

## Type decisions: event records and unique units

Four of the 61 type records have no eligible in-clip physical reference unit
(a reflection or a front outside the interval), so they are not silently scored
as classification errors or successes. All inference results are retained;
there are no missing outputs or case errors.

| Reference class, 57 eligible event records | Agreement |
| --- | ---: |
| Passenger car | 22/28 |
| Truck | 27/27 |
| Unknown | 0/2 |
| All | 49/57 (86.0%) |
| Known type only | 49/55 (89.1%) |

The original automatic labels agree on 35/57 of these records. Gemma corrects
19 and regresses five. Among 45 eligible already-definite records, agreement
changes from 35/45 to 37/45; all 12 eligible initially uncertain records agree
after review. An unknown automatic class and an uncertain reference class are
different categories and must not be conflated.

These records include repeated observations of some trucks. At the distinct-unit
level, the full scenario improves class agreement from 68/86 to 73/86 on
unambiguously represented vehicles: cars remain 52/61, trucks improve from 16/21
to 21/21, and reference-uncertain types remain 0/4. Two additional uncertain
reference units have no matched event. The type-record percentage therefore
cannot be presented as an independent-vehicle accuracy estimate.

## Pair verification and count accounting

Of 144 pairs, 139 have an evaluable reference relation: 11 same-unit pairs,
114 different-unit pairs and 14 pairs containing a nonvehicle anchor.
The other five remain outside this reference scope.

| Pair decision stage | Known wrong same-unit claims | Correct same-unit claims |
| --- | ---: | ---: |
| Initial timeline proposal | 21 | 9/11 |
| Conditional event-frame verification | 3 | 7/11 |
| Accepted equivalence components | 0 of those wrong claims retained | See count-level result below |

The three remaining wrong claims connect four distinct vehicles in clip 019.
Other answers contradict that connected component, so the pre-existing graph
rule rejects the entire component. This rejection uses candidate answers and
source event constraints, not Astra labels. Five other components are accepted
structurally and remove six redundant records. Conditional model verification
alone does not provide the final safety property.

| Identity-aware accounting on these clips | Original | Experimental scenario |
| --- | ---: | ---: |
| Counted source anchors | 101 | 95 |
| Astra reference units | 96 | 96 |
| Unambiguously represented reference units | 86 | 86 |
| Missed-unit lower bound | 10 | 10 |
| Extra-anchor lower bound | 15 | 9 |
| Missed plus extra lower bound | 25 | 19 |
| Known components merging different reference units | 0 | 0 |

The near-total count of 95 versus 96 hides ten misses and nine extras. Four
confirmed reflection/background anchors remain counted; the pair policy has
not solved false-trigger rejection. Matching solely by nearby time/position
would instead suggest original misses of three and scenario misses of five.
That shortcut attaches some anchors to the wrong physical vehicles and is
retained only as a diagnostic, not the primary acceptance result.

Lane agreement is 81/86 in both conditions. The median absolute front-time
difference from the Astra reference is 0.040 s. These measurements inherit
reference bracketing/occlusion uncertainty. Speed remains a geometric estimate
under the existing calibration; Astra is not an absolute-speed instrument.
Merged components lose inherited speed estimates when identity binding changes.

## Outputs, usage and limits

The [dashboard review JSON](traffic_review_runs/astra_confirmation_combined_v2/dashboard_review.json)
contains the complete 675-event source ledger and this confirmation scenario
(669 counted events overall). It preserves original labels/counts, records
canonical links and source evidence, and marks suggestions unvalidated for
automatic application. This is a separate scenario from the earlier 671-event
export; the two experimental overlays were not silently combined.

The run used 61 type requests and 176 pair requests, **237 HTTP requests total**.
Thirty-two same-unit proposals triggered extra event-bound frame retrievals.
Median candidate wall times were 1.05 s for type and 1.68 s for a pair; the 95th
percentiles were 1.39 s and 2.94 s. Eight Astra review tasks ran through Codex
quota; internal token usage and dollar billing are not exposed.

The pair process ended with exit 143 after 119 completed pairs and resumed with
the exact frozen configuration. Its journal had 144 started and 144 completed
HTTP attempts at interruption, all bound to saved results. The completed run
has 144 pair results, no missing/duplicate IDs, zero case errors and no unmatched
HTTP starts. No request count is inferred from the number of model decisions.

The [audited report](traffic_review_runs/astra_confirmation_report_v2.json)
checks saved source/code hashes, candidate and reference evidence, request
journals, canonical links, lane totals, flow units, speed invalidation and
preservation of the previous outputs. The software check passes 55 review tests
and three client tests. The detector experiment's GPU job was released; this
confirmation used the existing lab Gemma endpoint.

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.confirmation_report
# Raw inference is retained; replaying it would consume new model requests.
```

No upload, push or deployment was performed. The original 26/32 acceptance
remains conditional on obtaining the original 32 images/records. The measured
unknown-type failures, ten unrepresented units, four false anchors and five
lane disagreements remain explicit outstanding limitations of the broader goal.
