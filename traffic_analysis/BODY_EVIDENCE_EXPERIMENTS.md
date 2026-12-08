# Body-evidence experiments and Astra countercheck: 6 December 2026

Two attempts to preserve unknown types were tested and rejected. Neither changes
the selected experimental Gemma-type/verified-pair dashboard policy.

| Sample and condition | Car | Truck | Unknown | Total |
| --- | ---: | ---: | ---: | ---: |
| Historical development: short prompt | 6/6 | 6/6 | 0/4 | 12/16 |
| Historical development: detailed body observations and tools | 0/6 | 0/6 | 4/4 | 4/16 |
| Historical development: narrow evidence gate and tools | 4/6 | 6/6 | 1/4 | 11/16 |
| Reused Astra set: short prompt rerun | 35/40 | 19/20 | 0/3 | 54/63 |
| Reused Astra set: gate before retrieval | 19/40 | 14/20 | 1/3 | 34/63 |
| Reused Astra set: gate with conditional retrieval | 22/40 | 17/20 | 0/3 | 39/63 |

The detailed observation policy required a confirmed target, distinctive body
structure and supporting source frames. It abstained on every development case.
The narrower gate asked only whether the body was usable, van configuration was
unclear, the body was obscured, or identity was unresolved. The model could request
earlier/later video frames or candidate-track crops, with at most two retrievals.
It made four retrievals on the 16-case development set and 17 on the reused
64-event Astra set. One of the latter events has unresolved reference identity,
so all 64 inference records remain but only 63 types are scored. These are event
records, not independent vehicles.

Retrieval improved the gate's 34/63 intermediate result to 39/63 but failed
against the stronger 54/63 short prompt. It also changed the one initially
preserved unknown back to a definite class. This is not an accepted tool benefit.
The four previously evaluated clips are explicitly reused for development here;
the original frozen comparison and raw outputs remain unchanged.

## Independent Astra reference countercheck

Three fresh-context Astra reviewers inspected four selected source windows,
without previous references, detector proposals or candidate decisions. All
25 confirmed crossings matched the earlier reference one-to-one, including the
five previously unrepresented vehicles. All 25 lane assignments agreed. The
clip 005 window also had two interval-boundary uncertainties; these do not add
new interior vehicles or change the original full-clip count.

Class agreement between the Astra reviews was 22/25. Three previously uncertain
units were called cars: 005-v009, 005-v018 and 020-v016. Two uncertain units stayed
uncertain: the van 005-v017 and the obscured rear body 026-v023. All three native
candidate models had given definite labels to both of those stable-unknown
cases. Thus uncertainty-label variability does not remove the unresolved
abstention problem. The original references are preserved, not silently replaced.
These are selected-window model counterchecks on the same footage and model
family, not human ground truth or an independent camera/session test.

## Resources and reproducibility

The completed cases contain 211 recorded HTTP attempts across the three new
Gemma runs. The 64-event process was interrupted with exit 143 after 21 complete
records and resumed using the same policy. The incomplete case's prior HTTP
attempts were not persisted, so 211 is a lower bound, not an exact billing count.
Every attempt from the resume onwards was journaled before dispatch. All 64
cases ultimately completed without a case error. The countercheck used three
Astra reviewer tasks through Codex; internal model turns/tokens are not exposed.

A frame-extraction bug was fixed: a rounded time just after the final video PTS
now resolves to the actual final frame within the existing 0.12-second tolerance.
It cannot extrapolate farther. The focused test checks both outcomes.

[Machine-readable experiment report](traffic_review_runs/body_evidence_report.json) ·
[Astra countercheck and evidence](traffic_review_runs/astra_countercheck_report.json)

```bash
.venv-client/bin/python -m traffic_analysis.traffic_review.body_report
.venv-client/bin/python -m unittest traffic_analysis.traffic_review.test_astra_validation
```

No new model policy was adopted, uploaded, pushed or deployed.
