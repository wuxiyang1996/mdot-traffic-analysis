# Shape and target-context experiments: 6 December 2026

A simpler body-shape prompt and target-bound frame retrieval produced a small
development gain. That gain did not appear in the subsequent frozen test on a
new acquisition. The extra type stage is therefore not adopted. All raw runs,
including a failed local-tool probe, remain available in the
[audited report](traffic_review_runs/shape_context_report.json).

The shape prompt distinguishes car/SUV, pickup, heavy truck, enclosed van and
unresolved body. Pickup and heavy truck map to `truck`; enclosed van and
unresolved body map to `unknown`. The target-context tool retrieves one full
frame with the event marker and candidate box, plus up to three nearby crops of
that automatic candidate track. Crops stay within 0.6 seconds of the event and
retain actual frame times. Where there are fewer than two distinct track points,
the tool uses nearby full frames. It asks whether the candidate is the intended
target before using the shape answer. This judgment is not proof of identity.
No image generation or learned image enhancement is used.

| Historical development, 16 records | Car /6 | Truck /6 | Unknown /4 | Total /16 |
| --- | ---: | ---: | ---: | ---: |
| Retained short-prompt Gemma | 6 | 6 | 0 | 12 |
| Shape, same initial frames | 5 | 6 | 1 | 12 |
| Target context on every case | 6 | 6 | 1 | 13 |
| Context only when short type and shape disagree, offline replay | 6 | 6 | 1 | 13 |

| Reused first Astra comparison, 63 eligible records | Car /40 | Truck /20 | Unknown /3 | Total /63 |
| --- | ---: | ---: | ---: | ---: |
| Retained short-prompt Gemma | 35 | 19 | 0 | 54 |
| Shape, same initial frames | 30 | 20 | 2 | 52 |
| Target context on every case | 33 | 20 | 1 | 54 |
| Context only on disagreement, offline replay | 34 | 20 | 1 | 55 |

The first Astra set is explicitly reused for development here. Its original
reference, model outputs and selected dashboard remain unchanged. One of its
64 records has unresolved reference identity, so 63 types are evaluable. These
records are not all distinct physical vehicles.

The disagreement policy was selected after these results: ask the short type
and shape questions on the same four images; retrieve target context only when
their mapped classes disagree. Three of 16 and eight of 64 records would take
that branch. The replay's 35 and 136 policy calls are hypothetical costs, not
new HTTP requests. The development runs actually used **161 new HTTP requests**:
80 shape calls, 80 successful context calls, and one successful call in the
failed context probe. The latter stopped on its second record because the local
tool had too few distinct track points. The fallback was fixed in a separate
run; the failed record was preserved. All dispatched requests are journaled and
bound to retained records.

The [new-acquisition test](LIVE_VALIDATION.md) froze code, input hashes and this
decision rule before candidate inference or Astra reference inspection. It
executed the policy live, with 20 type records and one conditional retrieval.
The final answers equal the retained direct answers on every record: both score
16/17 eligible types. Requests increase from 20 to 41, with no measured gain.
There are no reference-unknown vehicles in that acquisition, so the development
unknown result has no independent confirmation.

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.shape_context_report
```

This command audits and summarizes saved artifacts; it makes no model calls.
The original 32-case benchmark remains unavailable and is not replaced by any
of these samples.
