# New-acquisition Astra validation: 6 December 2026

The new three-minute acquisition supports a limited benefit from verified pair
deduplication. It does not support the extra body-shape/context type stage:
ordinary Gemma and the added stage produce identical final type answers, while
the latter uses 21 more requests. Keep short Gemma type suggestions and verified
pairs as the lower-cost experimental configuration. Unknown-type handling,
missed vehicles, false triggers and bus coverage remain unresolved.

## Frozen test and source

The public CHART feed for camera 403028 supplied 36 consecutive HLS segments,
decoded to 5,400 frames at 640 × 480 over 180.0003 seconds. Host receipt ran from
06:20:28 to 06:23:23 UTC on 6 December 2026. These host timestamps do not prove
the camera's absolute capture time. The
[capture receipt](traffic_review_data/live_holdout_v3/capture.json) retains
segment ordering, hashes, source metadata and presentation-time checks. Its
`captured_unviewed` status describes the capture-stage checkpoint, before later
model inspection. No adjacent archive frames are used as context.

This is a separate acquisition from the same camera, not a new-camera test.
Automatic background alignment found 174 inliers and a maximum control-point
shift of 0.138 pixels. The unchanged road geometry was therefore retained.
Source-only detection and motion fusion produced 36 event anchors and selected
20 high-risk type records, including nine whose automatic classes were already
definite. There were 29 source-only nearby pairs.

The [frozen policy](traffic_review_data/astra_live_v3/frozen_policy.json) binds
the source, inputs, code and model client before reference inspection or model
inference. It combines short Gemma type, a body-shape question and conditional
target-context retrieval when those answers disagree. The direct answer is
retained as a predeclared paired baseline. Pair verification and contradiction
rejection are unchanged. Rejected motion-recovery proposals are not included.

Three existing Astra agents reviewed disjoint one-minute windows, including
boundary context and the final decoded frame. They then separately associated
all 36 source anchors to the frozen physical-unit reference. They had previous
review context but never saw current candidate answers or historical labels.
Enumeration preceded exposure to source anchors. The reference is **36 vehicles:
32 cars, three trucks and one bus**, with no unresolved count interval and no
reference-unknown type. One source-anchor identity remains unresolved because
two cars overlap at its marker. Astra labels are model references, not human
ground truth.

## Type and pair results

| Eligible type records | Direct Gemma | Shape plus conditional context |
| --- | ---: | ---: |
| Passenger car | 11/12 | 11/12 |
| Truck | 5/5 | 5/5 |
| Total | 16/17 | 16/17 |
| Actual type HTTP requests | 20 | 41, including the same 20 direct calls |

One context retrieval was triggered; it retained the direct car answer. All
20 final answers match their initial direct answer. Two records of the bus are
outside the current passenger/truck/unknown benchmark and receive the incorrect
suggestion `truck`. A third record has unresolved identity. These three records
are not counted as successes or failures in the 17-record type denominator.
The bus is included as a failure in the full-unit class score below.

The original automatic labels agree on 8/17 eligible records. The model corrects
nine initially uncertain labels but changes one already-correct car to truck.
Among eligible already-definite records it therefore regresses from 8/8 to 7/8.
There is no independent unknown-type test in this acquisition. Repeated records
of the same truck are not independent class examples.

Of the 29 pairs, 27 are evaluable: four same-unit and 23 different-unit pairs.
The two remaining pairs include the unresolved anchor. Initial timeline answers
identify three of four same-unit pairs but wrongly merge one different-unit
pair. Conditional event-frame verification removes that wrong claim and retains
two of four correct same-unit claims. The graph accepts two components and
removes two extra records, with no known wrong component. No confirmed
nonvehicle anchor appears in the evaluable pair set, so this pair trial does
not measure false-trigger recall.

## Physical vehicles, geometry and output

| Identity-aware accounting | Original | Experimental scenario |
| --- | ---: | ---: |
| Counted anchors | 36 | 34 |
| Astra reference vehicles | 36 | 36 |
| Unambiguously represented units | 30 | 30 |
| Missed-unit lower bound | 5 | 5 |
| Extra-anchor lower bound | 5 | 3 |
| Missed plus extra lower bound | 10 | 8 |
| Unique-unit class agreement | 20/30 | 26/30 |

Six reference units have no confirmed anchor association. The one unresolved
anchor is allowed an optimistic match for count bounds only, yielding at least
five misses. It is not awarded class, lane or timing credit. One confirmed
pavement-reflection anchor remains counted. The original equal totals of
36 and 36 therefore hide identity errors; lowering the count to 34 improves
matched-event accounting even though total-count agreement worsens.

Unique-unit class groups change from 18/26 to 23/26 for cars, 2/3 to 3/3 for
trucks, and remain 0/1 for the bus. Both type policies produce the same score.
Lane agreement is 29/30 and the median absolute front-time difference from
Astra is 0.0265 seconds. These inherit visual reference uncertainty.

Eleven provisional speed estimates remain available. Speed is computed from
the existing calibration and source trajectories; neither the VLM nor Astra
supplies an absolute-speed reference. Identity changes cannot inherit a speed
without the existing binding checks. Flow is 720 vehicles/hour for the original
36 anchors and 680 for the 34-anchor scenario, using the actual decoded duration.
These are short-window rate equivalents, not observed hourly totals.

The [direct-type dashboard JSON](traffic_review_runs/live_direct_combined_v3/dashboard_review.json)
and the [tested context-policy JSON](traffic_review_runs/live_combined_v3/dashboard_review.json)
retain all 36 baseline records, source evidence, canonical links, speed
exclusions and separate scenario aggregates. They are scoped to this acquisition
and do not alter or combine the older 675-event archive overlays. Every proposed
change remains marked unvalidated for automatic application.

## Usage and reproducibility

This test used **74 actual Gemma HTTP requests**: 41 type and 33 pair requests.
Twenty direct type calls are already included in the 41; extracting the paired
baseline made no new calls. Short type plus the same verified pairs would use
the 53 recorded calls belonging to those stages and produces the same output
here. Median type latency is 0.99 seconds for the direct stage and 1.78 seconds
for the expanded policy; median pair latency is 1.60 seconds. Six Astra review
tasks used Codex quota; their internal token counts and dollar billing are not
exposed. The preceding shape-development experiments used a separate 161 calls.

All 20 type records and 29 pairs completed with zero case errors. The outer
shell reported exit 143 after complete artifacts had been saved. Every started
HTTP attempt has a finish and a result record, with no pending/unbound attempt;
no inference was restarted. Detector GPU job 8760027 completed in 72 seconds
and was released. Sixty review tests and three client tests pass.

The [audited report](traffic_review_runs/live_report_v3.json) checks frozen
code, source/evidence hashes, requests, accounting, preserved archive results
and older dashboard hashes. Regenerate the reports without new inference:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.live_report
.venv-client/bin/python -m traffic_analysis.traffic_review.shape_context_report
```

No upload, push or deployment was performed. The broader objective remains
active. This sample neither replaces the original 32-case benchmark nor proves
that JEV, Gemma or Qwen reaches the historical Astra 26/32 result.
