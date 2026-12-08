# JEV / Gemma / Qwen traffic-review objective

Status: active. All queued local v10 stages, the matched Gemma control and the
frozen v8 Gemma recovery are complete as of 7 December 2026. GPU allocations
are released. The experiments are complete; the full acceptance goal is not.
All work remains local, with no upload, push or deployment.

The subsequent [whole-unit time-window experiment](traffic_review_runs/whole_front_v3_report.json)
is also complete and rejected. On six eligible groups, Qwen/JEV/Gemma obtain
1/3/2 matching crossing intervals and 4/3/2 correct lanes; none withholds a
crossing on either of the two mixed-unit groups. All 56 actual requests are
retained, including the original Gemma refinement pilot; eight coarse responses
are reused without new calls. Source replay verifies 185 panels and 80 packed
images. No source policy or validated result is replaced. A native JEV option
limit was corrected before local inference, with its stopped startup retained.
The [next identity-evidence package](traffic_review_data/late_joint_evidence_v1/preparation_receipt.json)
contains all ten supporting edges and verifies 40 source views. Five joint-image
sets change when sampling later observations. This is preparation only, with
zero new identity calls and no claimed count gain.

The [completed task acceptance report](traffic_review_runs/local_policy_holdout_v10/completed_task_acceptance_v1.json)
keeps the original and supplementary references together. It verifies the frozen
policy, stage results and dashboard against their completion receipts and
rechecks the retained pipeline evidence hashes. Reports and model answers from
the original trials remain unchanged. Astra supplies model references, not human
ground truth; the user authorized this validation without human review.

The new six-minute v10 acquisition has 485 source events and 349 queued type
cases. Its original source-only Astra enumeration contains 471 units. A targeted
post-hoc countercheck adds three units, two near the lateral gate endpoint; the
472-unit interior-only and 474-unit supplemented variants remain separate.

| Supplemented reference, event-level type agreement | JEV | Gemma |
| --- | ---: | ---: |
| Passenger car | 268/288 | 210/288 |
| Truck | 31/45 | 36/45 |
| Unknown | 0/14 | 0/14 |
| All eligible records | 299/347 (86.2%) | 246/347 (70.9%) |
| Already-definite queued records | 246/287 | 202/287 |
| Initially uncertain queued records | 53/60 | 44/60 |

The [matched control](traffic_review_runs/gemma_type_control_v10/evaluation/report.json)
uses the same 1,396 image files, core prompts and choice order. Gemma uses JSON
chat dispatch; JEV uses its decision head. The comparator was added after JEV
results and references were known, without Gemma prompt or threshold tuning.
There are 337 distinct reference units among the 347 eligible records. JEV
corrects 135 source type decisions and regresses 24; Gemma corrects 111 and
regresses 53. On the original reference their scores are 299/344 and 246/344.
JEV leads overall, but Gemma leads on trucks. No fusion rule has been validated,
and neither model preserves reference-unknown types. Original-32 inputs remain
unavailable, so no equality to or improvement over Astra's historical 26/32 is
claimed. The supplied client ZIP contains access configuration, not those cases.

The frozen local count workflow uses Qwen pair proposals and JEV synchronized
identity checks. Its [primary evaluator](traffic_review_runs/local_policy_holdout_v10/evaluation_primary_v1/report.json)
passes its original count checks, reducing 485 records to 481. However, the
[supplementary membership audit](traffic_review_runs/local_policy_holdout_v10/evaluation_reference_sensitivity_v1.json)
finds two wrong merged groups, 726/746 and 860/856. With the supplemented
reference, missed-unit lower bounds rise from 0 to 1 and extra-record lower
bounds fall from 11 to 8. These are optimistic bounds, not measured error rates.
Even the primary has two merged groups containing unresolved children. Robust
count/identity acceptance therefore fails; the primary pass is not sufficient.

Qwen's whole-unit front review fixes lanes on the two fully reference-eligible
merged groups (0/2 to 2/2), but both crossing intervals miss the reference.
Median absolute time error rises from 0.042 to 0.650 seconds. The
[post-hoc source diagnostic](traffic_review_runs/local_policy_holdout_v10/front_window_diagnostic_v1.json)
shows that both timing inputs lack a complete reference crossing bracket;
saved proposal images show Qwen selecting carried vehicles. The tool centers
its frames on that proposal and can miss the physical unit's front. This is
failure diagnosis, not a repaired or newly validated policy. There are no
confirmed false events in this acquisition, so false-trigger recall is untested.

The earlier [frozen v8 Gemma trial](traffic_review_runs/trajectory_pair_holdout_report_v8.json)
also finishes after quota recovery. It preserves 84 successful original pairs,
retries only 78 failed/missing pairs and reuses all 154 JEV point decisions.
Qwen's guard leaves missed/extra bounds at 3/10 versus source 3/12. The added
Gemma trajectory-pair stage makes seven wrong merged groups and raises misses
to 10, with six extras. That extension is rejected. Its [integrity audit](traffic_review_runs/trajectory_pair_holdout_integrity_v8.json)
reconstructs source evidence and preserves the original outputs and failures.

The local v10 pipeline uses [1,751 HTTP requests](traffic_review_runs/local_policy_holdout_v10/resource_usage.json)
and 2,599,627 reported tokens. Its wall time is 15,065.90 seconds (4.19 hours),
including allocation handoff, for six minutes of source video. The additional
Gemma control uses 349 requests and 305,386 reported tokens; observed median
latency is 1.01 s versus JEV's 6.23 s, across different serving hardware.
The [completed frozen v8 ledger](traffic_review_runs/trajectory_pair_holdout_resource_usage_v8.json)
counts 482 HTTP attempts, including four failed attempts without retained usage.
Its 597,218 known tokens exclude those unknown amounts; all-attempt token totals
remain null. Costs are not inferred from tokens or unavailable GPU pricing.
Astra internal tokens are not exposed. No real-time capacity is demonstrated.

The [weight verification](traffic_review_data/local_model_weight_integrity_v1/validation_receipt.json)
checks all 18 local base shards and the decision adapter against the pinned
public SHA-256 metadata. JEV and the local Qwen chat route share this checkpoint;
they are not independently deployed base weights. Remote lab Gemma weight
identity is not independently verified. The 56 GB CPU/NFS read overlapped local
inference, so its observed timings are not isolated performance benchmarks.

All 218 v10 speed estimates remain provisional; merged-unit speeds remain null.
The [source timing diagnostic](traffic_review_data/speed_timing_v10/report.json)
checks eight estimates and four rejected controls. All eight estimates fit
same-scale reference timing intervals, which span 6.5–19.4 mph. This does not
establish absolute speed accuracy or 0.45-mph precision. There is no independent
radar/distance truth. The four controls remain excluded.

Next work is to test the later joint observations for target identity separately
from lane/time selection, then freeze any useful policy before fresh validation.
The broader time-window proposal above is rejected and will not be promoted. Unknown preservation,
false-event coverage, independent absolute speeds, real-time capacity and the
missing original-32 benchmark remain unresolved. Experimental dashboard JSON
is available, but automatic updates remain disabled. A changed policy cannot
claim independent acceptance on these now-inspected v10 cases.

Earlier development and source audits are retained in
[the detailed experiment record](TRAFFIC_REVIEW.md), including the
[frozen local policy](traffic_review_data/local_policy_v1/frozen_policy.json),
[saved-answer replay](traffic_review_runs/local_pipeline_replay_v8_v2/replay_report.json),
[v9 pose failure](traffic_review_data/local_policy_holdout_v9/source_eligibility_failure.json),
[illumination bridge](traffic_review_data/pose_illumination_bridge_v1/policy.json),
and [v10 acquisition plan](traffic_review_data/local_policy_holdout_v10/pre_acquisition_plan.json).
These distinguish development selection, source/reference corrections and
prospective tests; improvements in type scores do not validate counts or speed.

## Acceptance by task

| Task | Required output | Evaluation and acceptance |
| --- | --- | --- |
| Vehicle type | Passenger car / truck / unknown for the original review benchmark; preserve other existing classes outside that benchmark | When original 32 are available: at least 26 agreements to match the reported Astra total; report all class groups and any loss among the 24 known types. Score same-frame and extra-video conditions separately. The authorized new Astra reference supports a held-out model-agreement check, not a substitute claim about the original 32. |
| Independent vehicle, duplicate or false trigger | Status, evidence, and a canonical event link for every proposed duplicate | Measure duplicate/false-trigger detection and mistaken suppression of real vehicles separately. Reduce matched-event count error without increasing missed real vehicles on validation footage. An unknown vehicle class must not itself reduce the count. |
| Identity, crossing and lane | Source track candidates, continuity evidence, crossing timestamp/position and lane, with unresolved status where necessary | Check one-to-one matches, identity switches, lane agreement and crossing-time error. Different parts of a tractor/trailer or carrier are one traffic unit. Candidate detector associations are not automatically treated as verified identities. |
| Speed and flow | Geometrically computed speed or an explicit exclusion reason; counts divided by actual observation duration | No VLM-generated speed values. Check existing timestamp/pose/trajectory validity and same-scale manual timing error. Do not claim radar-level accuracy without independent scale/speed references. Recompute or invalidate speed when the underlying identity or calibrated lane changes. |
| Dashboard integration | JSON event ledger, review suggestions, canonical links, uncertainty, evidence and aggregate statistics | Unique counted units; no duplicate-link cycles; consistent lane totals, timestamps and units; every displayed result traceable to source evidence. Keep experimental proposals distinguishable from the original automatic baseline. |

Exact-point occupancy and whole-event validity are separate fields. A marked
pixel on pavement, reflection or an uncertain boundary cannot by itself prove
that a source trajectory does not represent a real crossing. Establish event
identity from its temporal evidence before excluding it; keep geometric timing
or anchor offsets distinct from false events. Unknown vehicle type does not
reduce the count.

Neither the earlier eight-case agent experiment nor the completed 36-task and
20-pair development comparisons satisfy final acceptance. Their failures and
ablations are retained. The 26/32 target only applies to vehicle type, and the
specific 32-case data is still unavailable locally.

## Model roles to evaluate

* **Qwen:** short-prompt classification baseline and candidate planner for
  retrieving evidence. Retain the stronger earlier baseline during every
  comparison; do not claim success only against the weaker evidence-heavy prompt.
* **Gemma:** the lab baseline and an alternative review backend under the same
  input and request budget. Route only after measuring task-specific quality and
  latency; do not assume that repeating its judgment provides independent proof.
* **JEV:** bounded choice decisions over the same evidence, including event
  validity and candidate identity links. Test the decision adapter separately
  from base Qwen chat. Its supplied probabilities are not calibrated confidence
  estimates for this traffic domain until independently validated.

There is no requirement to call all three models for each event. Benchmark them
on identical task inputs, then choose a single backend or a measured conditional
route. Astra is a comparison reference, not a runtime dependency.

## Work sequence

1. **Baseline and data audit (initial audit completed).** Create stable event IDs, connect
   raw trajectories and motion observations, record source hashes, separate
   historical labels from inference inputs, and inventory the validation gaps.
2. **Evidence tools (implemented and source-time checks passed).** Inspect candidate tracks; request context at earlier or
   later times; select source frames with useful body evidence; crop actual
   candidate boxes while retaining full-frame context. Validate coordinate
   mapping and target continuity. Additional frames must actually be retrieved
   before claiming a video-evidence benefit.
3. **Model comparisons (development and held-out Astra comparison complete).** Vehicle class and event validity are
   separate tasks. Include independently moving vehicles among duplicate-test
   controls, and inspect already-definite classifications selected by source
   quality, occlusion and track consistency rather than only model `unknown`.
4. **Event accounting and geometry (scenario export and model-reference checks complete; remaining errors reported).** Resolve supported duplicate links into
   canonical units; reject cycles and unresolved or unsupported suppression;
   verify lane/time changes and speed eligibility; generate review-overlay JSON.
5. **Validation and selection (Astra reference completed; human package unused).** Freeze prompts, tool policy, model revisions,
   candidate construction and thresholds. Use matched cases to compare gains,
   regressions, coverage, request counts, tokens and latency. Check the original
   32 when supplied, then an independent set split by video/session. Report
   remaining failures and limits before enabling automatic changes.

## Experiment rules

* Start with the short-prompt baseline, then add track-derived views, then
  adaptive source-frame retrieval. Test same-model auditing as a separate
  ablation rather than a mandatory step.
* Record actual tool use, not just which tools were available. Default to at most
  two extra evidence requests per event for the first new comparison; measure the
  tradeoff before increasing the budget.
* Source-only input manifests must not contain historical labels, review prose,
  Astra/Gemma/Luna answers, or reference duplicate links. Model tools may access
  only listed visual evidence and automatic source observations.
* Missing/error cases stay in evaluation denominators. Keep unknown class,
  unknown event validity, and missing model output distinct.
* Historical review labels are useful regression references but are not a new
  independent human gold standard. Clip 018's existing detector validation is
  historical validation, not automatically a new held-out agent test.

## Dependencies and completion limits

The original `paired_results.csv` and four-frame inputs are still needed for the
specific historical 26/32 comparison. They are not being replaced by a new sample.
For the broader system validation, the user's later instruction authorizes
Astra-generated full-clip references without human review. Four fresh-context
GPT-6.2 Astra reviewers enumerate clips 005, 010, 020 and 026 without detector
proposals, model outputs or historical labels. A separate association pass links
source anchors to physical units, still without seeing candidate answers. The
reference and results are explicitly model-generated. Unresolved counts and
identities remain unresolved.

Candidate prompts and the tool policy were frozen before reading Astra outputs
in [frozen_policy.json](traffic_review_data/astra_validation_v1/frozen_policy.json).
This includes 64 queued events (44 already definite), 384 tasks across three
backends, and 150 Gemma pairs with conditional verification. No human-attestation
file is filled or bypassed; the new model-reference scorer is separate.

Independent distance/speed references are needed for an absolute-speed accuracy
claim. This is a limitation, not an extra prerequisite for the already supported
provisional-speed output: all 139 original estimates reproduce to stored
precision, using the unchanged calibration. The three manual timings share that
scale and do not independently validate it.

Work is local development and validation. No upload, push, external message or
production deployment is part of this objective without a user request.

## Initial audit and development outcome

The [inventory](traffic_review_data/inventory.json) covers 675 crossings and 513
events with stored detector trajectory points. Another 29 have an automatic
appearance-track association but no points in the exported crossing-trajectory
file, and 133 are unbound motion events. These associations cannot be assumed to
provide a verified vehicle track for every uncertain event.

Combining the 155-event review, its follow-ups and carrier links yields 159
historically reviewed events: 102 independent, 54 duplicates, two false triggers
and one unresolved event. Class references cover 70 passenger cars, 22 trucks
and ten unresolved types. No conflicting labels, duplicate-link cycles or
cross-session reference links were found. All referenced duplicate parents are
available within the initial three-second candidate window in this dataset.

There are 139 provisional speed estimates and only three same-scale manual
timing comparisons. They do not supply independent absolute-speed validation.

Reproduce the audit and source-based review queue from the repository root:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.prepare
.venv-client/bin/python -m traffic_analysis.traffic_review.routing
```

`source_events.json` contains only source observations and candidate connections;
`baseline_events.json` preserves the original automatic labels;
`historical_references.json` is for offline evaluation only. The
[review queue](traffic_review_data/review_queue.json) uses automatic quality flags
and a deterministic sample of definite classifications, with no historical
reference labels. Its initial thresholds are unvalidated routing choices; they
do not authorize suppressing any event.

The implementation and experiment results are recorded in [TRAFFIC_REVIEW.md](TRAFFIC_REVIEW.md).
Actual source-frame tools, a reconstructed track bank, geometry diagnostics,
canonical-link checks and dashboard review overlays are now implemented. The
36-task development comparison separates class, event status, duplicate identity
and mistaken suppression. All nine model/condition runs are complete (324 task
decisions). Gemma and Qwen did not use optional tools; JEV made six retrievals
without aggregate type improvement. The best retained type baseline is still
Qwen's older short prompt at 13/16 on the development type cases, not 26/32 on
the missing benchmark. Qwen with required context is a candidate for status
review, with 14/20 agreement and only 3/10 correct duplicate identities.

Paired identity experiments show that all three models can agree on a wrong
merge. A live Gemma policy that checks every proposed merge against newly
retrieved event-time frames used 28 actual requests for 20 pairs. It removed two
wrong proposals but retained only two of eight true same-unit pairs. Its
experimental accounting removes two duplicate records; independent validation
is still required. No model or policy is selected for automatic count changes.

The source-only operational workload is prepared for 440 events, including 285
that already had definite automatic classes. It has not undergone full model
inference. Dashboard-ready JSON overlays preserve the 675-event baseline and
mark all proposals unvalidated. Thirty-eight review tests and three client tests
pass; the allocated GPU job has been released.

Clips 005, 010, 020 and 026 are frozen for independent full-clip annotation. Their
blank human package remains unfilled. The later user-authorized Astra validation
is stored separately in `traffic_review_data/astra_validation_v1`. The original
32-case inputs remain unavailable in the supplied client archive and remote
`190c5ed` checkout; no historical Astra-level score is claimed. The earlier
[completion audit](traffic_review_runs/completion_audit.json) is retained as a
dated record from before the user authorized model-reference verification.

## Completed Astra verification and remaining work

The [Astra validation report](ASTRA_VALIDATION.md) supersedes the earlier pending
independent-reference status above. Four source clips contain 99 confirmed
crossings and one possible additional crossing. Source-only model inputs covered
64 high-risk events (44 already definite), with 63 evaluable type records and 150
nearby event pairs. Gemma matched 54/63 types, JEV 53/63 and Qwen 51/63; all three
matched 0/3 unknown types. A development-fitted JEV abstention threshold did not
improve that result. There were 553 actual candidate HTTP requests, plus four
blind Astra annotation tasks and four association/endpoint follow-ups through
Codex quota. The Astra internal API usage is not exposed.

Conditional Gemma merge verification reduced ten known wrong pair proposals to
zero, while same-unit pair recall fell from 6/8 to 4/8. The resulting accounting
removed four duplicate records without increasing the missed-unit lower bound
of five. Lane agreement was 91/94 on unambiguously matched units; median absolute
crossing-time difference from the Astra reference was 0.026 s. These reference
timestamps have their own frame brackets and uncertainty; this is not absolute
timing or speed truth. No confirmed false-trigger positive occurred in this
held-out sample, so its false-trigger recall cannot be established.

Gemma is the observed default candidate for type suggestions in this comparison;
selecting its type output after the comparison is explicitly post-hoc. JEV is a
local alternative, and the current result does not support replacing Gemma with
Qwen. The predeclared Qwen/Gemma policy and post-hoc Gemma/Gemma policy both have
traceable dashboard JSON exports. All suggestions remain experimental.

Remaining work concerns evidence-insufficient type decisions, five unrepresented
reference units, three lane disagreements, and independent false-trigger
coverage. Any policy tuned using these new references needs another untouched
test. The original 32-case acceptance remains conditional on its inputs; no
human review is required by the current user instruction. Forty-four review
tests and three client tests pass. GPU job 8755836 was released. The broader
objective is not marked achieved merely because this comparison is complete.

On 6 December, [two body-evidence policies](BODY_EVIDENCE_EXPERIMENTS.md) were
developed and rejected: a detailed evidence checklist scored 4/16, and a narrower
gate with actual source retrieval scored 11/16 versus the 12/16 short prompt.
On the reused Astra data the gate scored 39/63 versus 54/63, still 0/3 unknown.
This later use makes these clips development data for subsequent policy changes.
Three fresh-context Astra countercheck tasks matched all 25 confirmed crossings
in selected windows, including all five unrepresented units, but agreed on only
22/25 types. Two uncertain vehicle types remained uncertain in both reviews.
The failed policies do not change the current experimental dashboard selection.
Clips 006, 019, 022 and 025 were reserved for testing the development-selected
policy; their source-only selection and recorded-evidence overlap audit are
in [selection.json](traffic_review_data/body_holdout_v2/selection.json).

## Recovery experiments and reserved-clip confirmation

The [recovery experiments](RECOVERY_EXPERIMENTS.md) diagnose source-motion
suppression and test 67 additional candidates plus nine controls. Repeated Gemma
checks still confuse reflections with fronts. A pinned local YOLO detector veto
removes many false claims but loses the only candidate for a previously
unrepresented front; no recovery additions are accepted. The stage records 135
Gemma HTTP attempts, three Astra candidate-review tasks, and 1,824 local detector
image inferences. GPU job 8758648 completed and released its allocation. An
accidental base-environment PyAV upgrade was restored and the setup now guards
the selected virtualenv prefix; the incident is recorded in the environment receipt.

The [second confirmation](ASTRA_CONFIRMATION.md) uses all four reserved clips
after freezing the previously selected Gemma type/verified-pair policy. This
stage is complete without human review. Four full-clip Astra annotations contain
96 vehicles; four later association tasks bind source events without candidate
answers. The reviewers are three reused Astra agents with earlier different-clip
context, not four fresh contexts. New references were not used to tune the policy.

Gemma agrees on 49/57 evaluable type records, including 22/28 cars, 27/27 trucks
and 0/2 unknown; four other requested records have no eligible in-clip vehicle.
At the distinct-unit level, type agreement improves from 68/86 to 73/86, still
0/4 uncertain units. There are 19 improved and five regressed type records.
Verified pairs retain three wrong merge claims, but the existing contradiction
rule rejects their component. The final scenario removes six extra anchors,
reducing identity-aware missed-plus-extra error from 25 to 19 while misses remain
ten. Four confirmed false anchors and five lane disagreements remain. Counts
alone (101 original, 95 scenario, 96 reference) hide the residual errors.

This stage uses 237 recorded HTTP requests, with all start/finish records bound
to saved results after one exact process resume. Its separate 675-event JSON
scenario has 669 counted events; it does not combine the earlier 671-event
scenario. Source/code/evidence checks, canonical accounting, original-output
preservation, 55 review tests and three client tests pass. The original 32-case
acceptance and independent absolute-speed claims remain unsupported. Unknown
types, false triggers, missed units and lane errors remain limitations; the
broader objective is still active rather than being marked achieved from a net
count improvement alone. Further policy changes must treat these four clips as
used test data and reserve new validation data before development.
