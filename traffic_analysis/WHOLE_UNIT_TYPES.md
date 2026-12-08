# Extended classes and whole-unit review: 6 December 2026

The prospective test below rejects automatic count changes by the selected
Gemma/verified-pair/JEV policy: it merges two different cars, increasing the
missed-unit lower bound from three to four. JEV does not catch that identity
conflict and supplies no additional class gain on this acquisition. The earlier
development bus improvement remains valid for its recorded sample, but it does
not establish a generally reliable whole-unit review stage.
The later [identity-view experiment](TRAFFIC_REVIEW.md#identity-guard-matched-source-view-experiment)
adds a separate identity check before applying merges. Qwen with source bridge
views and JEV with saved anchors both recover the lost car without losing an
applied true merge on reused samples. That development result does not rewrite
the failed prospective result below; another untouched test is still required.

## Prospective test on a new acquisition

The [pre-acquisition plan](traffic_review_data/whole_unit_holdout_v4/pre_acquisition_plan.json)
was saved before taking the next contiguous three minutes from the same public
camera. Capture began at 07:34:47 UTC on 6 December 2026. All 36 transport segments
are distinct from the previous acquisition; 5,400 frames span 180.0013 seconds.
Background registration passes with 176 inliers and 0.193-pixel maximum control
shift. The unchanged inference code and client match the selected policy hashes.
This is another acquisition of the same camera, not a new-camera test; host
receipt times do not establish absolute camera capture time.

Three reused Astra reviewers enumerate disjoint windows before receiving source
anchors, then associate all 49 source anchors without candidate answers. Their
reference contains 47 vehicles: 37 cars, eight trucks, one bus and one uncertain
type. One anchor's identity is unresolved. The independent acquisition was not
used to tune this policy, but the model references are not human ground truth.

| Identity-aware accounting | Automatic | Gemma + verified pairs | Plus JEV whole-unit type |
| --- | ---: | ---: | ---: |
| Counted anchors | 49 | 45 | 45 |
| Reference vehicles | 47 | 47 | 47 |
| Missed-unit lower bound | 3 | 4 | 4 |
| Extra-anchor lower bound | 5 | 2 | 2 |
| Missed plus extra lower bound | 8 | 6 | 6 |
| Known wrong merged groups | 0 | 1 | 1 |

The lower aggregate error does **not** pass the requirement that deduplication
must not increase misses. Two accepted groups correctly combine truck parts,
removing three redundant anchors. A third group incorrectly combines cars at
92.734 and 95.234 seconds. The contradiction rule rejects another component but
has no contrary pair answer for this two-car group. A targeted Astra check by a
different-window reviewer, shown only the four source images, also finds two
distinct cars: the follower is already visible upstream when the leader reaches
the first mark. Its [countercheck](traffic_review_data/whole_unit_holdout_v4/live_v4/pair_countercheck/astra_identity_check.json)
is a diagnostic, not an additional independent benchmark sample.

JEV returns truck for the two genuine truck groups and passenger car for the
mixed-identity group. Its prompt explicitly asks for unknown when the anchors
do not support one unit. Thus its two correct vehicle types must not be reported
as 100% success over the three requested group reviews. It detects zero of the
one known identity conflicts. The separate bus is not in an accepted group and
never reaches this conditional JEV stage; its Gemma truck suggestion stays wrong.

On the original three-choice task, Gemma agrees on 25/30 eligible records:
17/21 passenger cars and 8/9 trucks. The bus and unresolved identity are outside
that denominator. The uncertain reference vehicle has no confirmed source
association, so this
test gives no queued unknown-type score. Among 15 eligible already-definite
records, agreement regresses from 14 to 13. Counting repeated records as separate
vehicles would overstate coverage.

For the 41 physical units unambiguously represented in both conditions, class
agreement improves from 28 to 34, with eight improvements and two regressions.
This comes from Gemma: adding JEV changes no class score. The wrong merge removes
two units from unambiguous class scoring, and their count loss remains explicit
in the table. Lane agreement is 39/41 for those represented scenario units;
median absolute front-time difference is 0.028 seconds. One reflection anchor
remains counted. Twelve provisional speeds remain, with no absolute-speed
validation; merged identities cannot inherit invalidated speeds. Scenario flow
is about 900 vehicles/hour, a three-minute rate equivalent with the count errors
above, not an observed hourly total.

The [audited prospective report](traffic_review_runs/whole_unit_holdout_report_v4.json)
and [experimental dashboard](traffic_review_runs/whole_unit_holdout_combined_v4/dashboard_review.json)
preserve source evidence, failed merges and the paired baseline. Frozen runner
metadata still says development; a separate
[prospective binding](traffic_review_runs/whole_unit_holdout_combined_v4/prospective_binding.json)
links the untouched outputs to the pre-acquisition plan and frozen code.

This test used **92 model HTTP requests**: 32 Gemma type, 57 Gemma pair and three
JEV whole-unit calls. All attempts have matching journal finishes and results.
Seven Astra tasks used Codex quota, including the targeted countercheck; their
internal token billing is not exposed. Median stage latencies are 1.01, 1.66 and
6.85 seconds respectively; these are small samples and exclude server startup.
Detector job 8760687 completed in 55 seconds; JEV job 8760690 was released after
six minutes. One pre-readiness health probe failed, with no failed model request.
All 68 review tests and three client tests pass.

**Decision:** do not apply automatic count updates or promote this frozen
candidate. Retain model type suggestions and the complete failure evidence.
The next development task is source-identity verification for proposed merges,
followed by another untouched test if the policy changes. The original 32-case
target remains untested. No human review, upload, push or deployment occurred.

## Earlier development evidence

These experiments reuse already evaluated footage. The
[audited report](traffic_review_runs/extended_type_report_v1.json) preserves raw
answers, references, evidence, request journals and separate experiment scopes.

## Expanded taxonomy on the same initial images

The model protocol, operational workload option, evaluator and export now support
`bus` and `motorcycle` alongside passenger car, truck and unknown. The original
three-class benchmark retains its original denominator and reports. The new
five-class comparison scores the two records of one bus that were previously
outside that task's taxonomy. One unresolved source identity remains unscored.

| Five-class prompt, 19 eligible event records | Car /12 | Truck /5 | Bus /2 | Total /19 |
| --- | ---: | ---: | ---: | ---: |
| Gemma, original four frames | 11 | 5 | 0 | 16 |
| Qwen, same four frames | 11 | 5 | 1 | 17 |
| JEV decision adapter, same four frames | 11 | 5 | 2 | 18 |
| Gemma, target-region retrieval | 8 | 5 | 0 | 13 |

The two bus records are one vehicle, not two independent successes. None of
these 19 reference records is unknown or motorcycle. The region tool preserves
one full frame and retrieves three nearby enlarged views of a fixed road region;
it does not assume a detector track is correct. Its three additional car errors
make it unsuitable here.

Expanding choices also regresses the reused first Astra comparison:

| Reused 63-record comparison | Car /40 | Truck /20 | Unknown /3 | Total /63 |
| --- | ---: | ---: | ---: | ---: |
| Retained three-class Gemma | 35 | 19 | 0 | 54 |
| Five-class Gemma | 32 | 20 | 0 | 52 |
| Five-class JEV | 34 | 19 | 0 | 53 |

This does not support replacing every ordinary Gemma call with the expanded
prompt or JEV. A separate source-selected control was also reviewed by Astra
without candidate answers: the archive's sole automatic bus label actually
shows a white enclosed van whose passenger/cargo use remains uncertain. All
three candidates call it a passenger car. The original detector class is not
treated as reference truth, and abstention remains unresolved.

## Actual whole-unit evidence retrieval

The new tool retrieves each grouped event at its own timestamp and marker,
adding nearby full-frame context within four images. It asks for the class of
the entire unit supported by all anchors, or unknown if identity/type cannot
be established. It uses every structurally accepted pair group, without Astra
labels or selecting only favorable type disagreements. Current coverage is
groups of two to four anchors in one bounded recording-session window.

On the two groups in the new acquisition, Qwen and JEV each identify one bus
and one truck correctly; Gemma identifies only the truck. Qwen's direct answer
at the canonical bus event was truck, so the combined-anchor condition improves
that same-model result. JEV already recognized that event directly. The prompt
and views both change in this condition, so this is not an isolated estimate
of crop/pixel effects.

Keeping the other Gemma suggestions and the same pair decisions, either Qwen
or JEV whole-unit review changes class agreement from **26/30 to 27/30 unique
represented vehicles**. Counted anchors remain 34, missed-unit lower bounds
remain five and extra-anchor lower bounds remain three. One confirmed reflection
and one unresolved anchor remain. Lane/time results and all speed invalidations
are unchanged. Child records retain their own evidence and expose the canonical
unit's class separately.

The same tool also reviews all three accepted groups from the first Astra set
and all five from the later confirmation set. Both backends agree on all eight
truck units. Full-event class totals remain 82/94 and 73/86 respectively; no
counted flag changes. Thus each backend agrees on **10/10 reviewed groups**
across these reused samples, nine trucks and one bus. This small conditional
sample contains no uncertain types and is not an independent confirmation.

The [JEV whole-unit scenario](traffic_review_runs/gemma_event_jev_whole_unit_live_development_v2/dashboard_review.json)
and [Qwen scenario](traffic_review_runs/gemma_event_qwen_whole_unit_live_development_v2/dashboard_review.json)
contain the new-acquisition ledger and traceable suggestions. They preserve the
previously frozen dashboard files. Their selected stages comprise 20 initial
Gemma type calls, 33 pair calls and two whole-unit calls: **55 requests**, compared
with 53 for the retained short-type/pair pipeline. These are assembled saved
stages, not a newly timed end-to-end trial. Every initial call remains in usage
accounting even when its answer is superseded. A previously unqueued canonical
event can receive a whole-unit call without inventing an initial model call.

The [next policy](traffic_review_data/whole_unit_policy_v1/frozen_policy.json)
selects JEV for that conditional stage. On the two new-acquisition groups its
median latency was 6.44 seconds versus Qwen's 9.19 on the same local four-GPU
server. Ordinary Gemma and pair logic remain unchanged. A single-record bus
does not trigger this group-based route; general bus coverage is still not
established. The next test must use data not used to select this policy.

## Resources and checks

The experiments used **237 new HTTP requests**: 111 Gemma, 31 Qwen and 95 JEV.
All are bound to saved results and finished journal entries, with no missing
model output or case error. Four requests belong to two retained rendering
probes, excluded from quality comparisons: one overlapped caption rows; the
other inherited the canonical target-time caption on other anchors. The final
tool writes each event's own identity and time. Source-time and complete-member
coverage tests check that invariant.

One additional Astra review task supplied the van control reference through
Codex quota. No human annotation was requested. GPU server job 8760500 used four
RTX A4000s, full-window prefill and 4 GiB CPU offload per worker, then was released
after inference. Startup health probes that ran before readiness are not model
inference failures. JEV uses the checkpoint's decision adapter; Qwen uses its
base chat path. Native JEV scores remain uncalibrated for this traffic task.

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.extended_type_report
# No model calls: audit and assemble the retained experiments.
```

No upload, push or deployment occurred. Unknown preservation, misses, false
triggers, broader class coverage and the missing original 32-case acceptance
remain explicit limitations. The type improvement does not validate absolute
speed or establish superiority to the original Astra 26/32 result.

The later [prospective identity-guard test](TRAFFIC_REVIEW.md#prospective-identity-guard-test-no-additional-benefit)
also fails to establish valid automatic identities. Qwen bridge retrieval and
JEV saved-anchor checks both accept two pavement/vehicle relations while retaining
two genuine duplicates. Neither improves the baseline count or type result on
that acquisition. This is a separate identity test; it does not retroactively
change the whole-unit type experiments above.
