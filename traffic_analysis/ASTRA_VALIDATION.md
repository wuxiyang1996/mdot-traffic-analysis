# Astra-reference validation: 5 December 2026

**6 December reference correction:** the [complete event-trajectory audit](TRAFFIC_REVIEW.md#archive-trajectory-audit-and-motion-clock-correction)
supersedes the association-dependent scores below. Corrected Gemma, JEV and
Qwen type agreement is 55/64, 54/64 and 52/64; all three preserve unknown in
0/3 reference-unknown records. The selected Gemma/pair candidate still has
missed/extra-record lower bounds of 5/4. Raw model answers and primary vehicle
enumerations are unchanged; these are reference corrections, not model gains.

This first comparison is retained unchanged below. The subsequent
[reserved-clip confirmation](ASTRA_CONFIRMATION.md) tests the selected policy on
four new clips, and [recovery experiments](RECOVERY_EXPERIMENTS.md) record the
rejected attempts to add missed vehicles.

The user authorized direct verification with Astra quota instead of human review.
Fresh-context GPT-6.2 Astra reviewers inspected timed samples spanning four
reserved full clips (4 fps, with denser source frames as needed and endpoint
checks), without detector proposals, candidate decisions or historical labels. They enumerated
**99 crossings and one possible additional crossing**
over 179.999 seconds. A later source-anchor association pass
identified physical units without exposing candidate decisions. These are model
references, not human ground truth.

The [frozen policy](traffic_review_data/astra_validation_v1/frozen_policy.json)
predates reading the references. The workload includes 64 high-risk source events,
44 with already-definite automatic types, and 150 neighboring event pairs.
All comparisons below use the same source inputs for each task. The four clips
share the development camera/session; transfer to another camera is not tested.

## Type and event-record comparisons

| Backend | Car | Truck | Unknown type | Total type agreement | Canonical record-status agreement | Actual HTTP requests | Median end-to-end s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gemma | 35/40 | 19/20 | 0/3 | 54/63 | 44/64 | 128 | 1.06 |
| jev | 34/40 | 19/20 | 0/3 | 53/63 | 49/64 | 128 | 6.27 |
| qwen | 31/40 | 20/20 | 0/3 | 51/63 | 52/64 | 128 | 8.39 |

There are 64 type tasks, but only 63 have an identifiable Astra-reference unit.
`B:026:4540` lies between a departing car and an approaching truck and remains
unscored for type. The other 63 are **event records**, including repeated records
of some vehicles, not 63 independent vehicles. Unknown-type performance is
reported separately. The reference sees the full video, while the type baseline
sees four source frames. These are not the missing original 32 cases and do not
establish the historical Astra 26/32 target.

Canonical record status chooses the record closest to each Astra front-crossing
time as representative and labels other records of that physical unit duplicate.
Changing the representative can disagree with this label without losing a vehicle.
The unit-level table below is therefore the count acceptance measure.

## Physical-unit accounting

| Policy | Counted anchors in four clips | Missed-unit lower bound | Extra-anchor lower bound | Known wrong mixed-unit components | Class agreement on unambiguous matched units | Lane agreement on those units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 102 | 5 | 8 | 0 | 72/94 | 91/94 |
| astra_holdout_gemma_v1 | 92 | 11 | 4 | 10 | 69/77 | 74/77 |
| astra_holdout_jev_v1 | 95 | 10 | 6 | 6 | 73/82 | 80/82 |
| astra_holdout_qwen_v1 | 95 | 10 | 6 | 4 | 69/84 | 82/84 |
| astra_holdout_pair_accounting_v1 | 98 | 5 | 4 | 0 | 72/94 | 91/94 |
| astra_holdout_combined_v1 | 98 | 5 | 4 | 0 | 79/94 | 91/94 |
| astra_posthoc_selected_gemma_v1 | 98 | 5 | 4 | 0 | 82/94 | 91/94 |

The full-video reference count is 99–100. A near-correct net count can hide both
misses and duplicates. Unresolved anchors receive only optimistic count matches,
never hypothetical type, lane or timing credit. Known merges of different
reference vehicles are always reported, even if another duplicate happens to
compensate for the count. Timing/position-only matching was also run, but it
mistook a neighboring vehicle for a match; the identity association pass is the
authoritative comparison in this table.

The pair policy first asks Gemma about a 12-frame timeline. Every definite
same-unit proposal triggers new event-bound full-frame evidence and a second
decision without the first answer in its prompt. Disagreement becomes unknown.
Software then rejects contradictory or out-of-window components and selects a
deterministic representative. It does not use Astra in the runtime pipeline.

Of 150 pairs, 138 have an assessable Astra relation:
8 same-unit and 130 different-unit pairs. The initial stage had
10 known wrong merge proposals; verification reduced
that to 0. Same-unit recall fell from
6/8 to 4/8.
Two remaining unevaluable merge proposals form a contradictory component and are
rejected by the software graph. The retained components remove four duplicate
records without increasing the missed-unit lower bound. Five reference units
remain unrepresented in these validation windows. A separate
[source diagnostic](traffic_review_runs/astra_unrepresented_diagnostic.json)
records nearby detector tracks and event anchors; these are candidates for
investigating detector misses, identity switches or timing attribution, not
verified new vehicles or automatic corrections.

The combined policy was declared in advance: Qwen short-prompt types plus Gemma's
verified pair identities. Its [dashboard JSON](traffic_review_runs/astra_holdout_combined_v1/dashboard_review.json)
retains the original 675-event baseline, source evidence and separate experimental
aggregates. Merged units require whole-unit type review and revalidation of their
crossing-time/speed binding. Suggested changes are not silently promoted to
production measurements.

After this comparison, Gemma is the observed default candidate for type
suggestions: it matched one more event than JEV and three more than Qwen, with
lower measured latency on this setup. Those small differences are not a general
superiority claim. The
[Gemma-type/Gemma-pair ledger](traffic_review_runs/astra_posthoc_selected_gemma_v1/dashboard_review.json)
is explicitly marked as a post-hoc backend selection from the same measured
outputs. It is not a new untouched test or a deployment. JEV remains a local
alternative to evaluate; this run does not justify a wholesale Qwen replacement.

## Requests, evidence and remaining limits

The three main runs contain 384 decisions. The pair run used
169 actual HTTP requests for 150 pairs,
including 19 second opinions. Total candidate comparison requests:
**553**. Reused components for the combined policy
comprise 64 type requests and 169 pair requests; this is a count of selected
measured operations, not a separate live deployment timing.

Astra ran four fresh-context annotation tasks and four endpoint/association
follow-ups through Codex quota. Internal model turns, API token counts and dollar
billing are not exposed. No API-price savings are inferred. Candidate request,
retry, token and latency records are retained in raw JSONL and the
[machine-readable report](traffic_review_runs/astra_holdout_report.json).

A subsequent offline JEV abstention analysis selected a winning-option score
threshold of 0.5150315568562936 using only the older 16 development type cases.
It maximized development agreement while retaining at least 11/12 known types;
ties favored known-type agreement and then the lower threshold. Development
agreement increased from 12/16 to 13/16 with all 12 known types retained.
The threshold was saved before applying it to the new cases. New agreement stayed
at **53/63**, including **0/3 unknown**; one wrong definite answer became unknown.
It is not adopted as an improvement. This was a post-hoc analysis after seeing
the main aggregate results, not part of the original frozen policy. It required
no additional model requests. [Fit and evaluation](traffic_review_runs/jev_abstention_v1/evaluation.json)

All four primary references survived endpoint checks unchanged. Their timestamps
cite actual source frames. Definite model type decisions on
reference-unknown cases must not be treated as evidence that unknown is solved;
use the group results above. The held-out associations contain no confirmed
false-trigger positives, so false-trigger recall remains unmeasured here.
Existing calibrated speed estimates remain provisional: Astra's visual review
does not provide independent distance or speed truth. The original 32-case
benchmark remains unavailable and has not been substituted by this dataset.

[Model comparison CSV](traffic_review_runs/astra_model_comparison.csv) ·
[Ledger comparison CSV](traffic_review_runs/astra_ledger_comparison.csv) ·
[Source/reference manifest](traffic_review_data/astra_validation_v1/manifest.json)

## Reproduce scoring

From the repository root, with the retained raw outputs:

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.astra_evaluate
.venv-client/bin/python -m traffic_analysis.traffic_review.astra_identity_evaluate \
  --run traffic_analysis/traffic_review_runs/astra_holdout_qwen_v1 \
  --output traffic_analysis/traffic_review_runs/astra_holdout_qwen_v1/astra_task_evaluation.json
.venv-client/bin/python -m traffic_analysis.traffic_review.astra_report
```

Later [body-evidence experiments and Astra counterchecks](BODY_EVIDENCE_EXPERIMENTS.md)
reuse these clips for development. They preserve this original comparison and
document uncertainty-label disagreements instead of silently changing references.

All results remain local. No public dataset upload, git push or deployment occurred.
