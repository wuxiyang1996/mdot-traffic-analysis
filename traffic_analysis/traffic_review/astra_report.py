"""Consolidate held-out Astra-reference comparisons and measured resource use."""
import argparse
import csv
import json
from pathlib import Path

from .astra_identity_evaluate import references
from .followup_report import resources
from .prepare import digest


def write_markdown(result,path):
    type_rows=[]
    for r in result['model_task_comparison']:
        type_rows.append(f"| {r['backend']} | {r['car_correct']}/{r['car_n']} | {r['truck_correct']}/{r['truck_n']} | {r['unknown_correct']}/{r['unknown_n']} | {r['type_correct']}/{r['type_reference_evaluable']} | {r['record_status_correct']}/{r['record_status_n']} | {r['http_requests']} | {r['median_end_to_end_latency_s']:.2f} |")
    ledger_rows=[]
    for r in result['ledger_comparison']:
        ledger_rows.append(f"| {r['condition']} | {r['full_clip_counted_anchors']} | {r['missed_unit_lower_bound']} | {r['extra_anchor_lower_bound']} | {r['known_false_merge_components']} | {r['class_agreements']}/{r['unambiguous_unit_matches']} | {r['lane_agreements']}/{r['unambiguous_unit_matches']} |")
    pair=result['conditional_pair_evaluation'];before=pair['stages']['proposal'];after=pair['stages']['final']
    text=f'''# Astra-reference validation: 5 December 2026

The user authorized direct verification with Astra quota instead of human review.
Fresh-context GPT-6.2 Astra reviewers inspected timed samples spanning four
reserved full clips (4 fps, with denser source frames as needed and endpoint
checks), without detector proposals, candidate decisions or historical labels. They enumerated
**{result['confirmed_reference_units']} crossings and one possible additional crossing**
over {result['source_seconds']:.3f} seconds. A later source-anchor association pass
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
{chr(10).join(type_rows)}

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
{chr(10).join(ledger_rows)}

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

Of 150 pairs, {pair['reference_evaluable']} have an assessable Astra relation:
8 same-unit and 130 different-unit pairs. The initial stage had
{len(before['known_wrong_merges'])} known wrong merge proposals; verification reduced
that to {len(after['known_wrong_merges'])}. Same-unit recall fell from
{before['groups']['same_unit']['correct']}/8 to {after['groups']['same_unit']['correct']}/8.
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
{result['conditional_pair_resources']['http_requests']} actual HTTP requests for 150 pairs,
including 19 second opinions. Total candidate comparison requests:
**{result['total_candidate_http_requests']}**. Reused components for the combined policy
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
.venv-client/bin/python -m traffic_analysis.traffic_review.astra_identity_evaluate \\
  --run traffic_analysis/traffic_review_runs/astra_holdout_qwen_v1 \\
  --output traffic_analysis/traffic_review_runs/astra_holdout_qwen_v1/astra_task_evaluation.json
.venv-client/bin/python -m traffic_analysis.traffic_review.astra_report
```

Later [body-evidence experiments and Astra counterchecks](BODY_EVIDENCE_EXPERIMENTS.md)
reuse these clips for development. They preserve this original comparison and
document uncertainty-label disagreements instead of silently changing references.

All results remain local. No public dataset upload, git push or deployment occurred.
'''
    path.write_text(text)


def generate(root,package):
    _,clips,units,segments,associations,provenance,receipts=references(package)
    comparison=[];ledger_comparison=[];runs={}
    for backend in ('gemma','jev','qwen'):
        directory=root/f'astra_holdout_{backend}_v1'
        tasks=json.loads((directory/'astra_task_evaluation.json').read_text())
        identity=json.loads((directory/'astra_identity_evaluation.json').read_text())
        raw=[json.loads(line) for line in (directory/'results.jsonl').read_text().splitlines()]
        if len(raw)!=128 or any(r.get('error') for r in raw):raise ValueError('Incomplete primary comparison')
        usage=resources(raw);types=tasks['tasks']['vehicle_class'];status=tasks['tasks']['event_validity']
        comparison.append({'backend':backend,'type_correct':types['correct'],
            'type_reference_evaluable':types['reference_evaluable'],
            'car_correct':types['groups']['passenger_car']['correct'],'car_n':types['groups']['passenger_car']['n'],
            'truck_correct':types['groups']['truck']['correct'],'truck_n':types['groups']['truck']['n'],
            'unknown_correct':types['groups']['unknown']['correct'],'unknown_n':types['groups']['unknown']['n'],
            'record_status_correct':status['correct'],'record_status_n':status['reference_evaluable'],
            'wrong_known_identity_links':tasks['known_wrong_identity_links'],**usage})
        runs[backend]={'task_evaluation':tasks,'identity_evaluation':identity,'resources':usage,
                       'results_sha256':digest(directory/'results.jsonl')}
    for name in ('astra_holdout_gemma_v1','astra_holdout_jev_v1','astra_holdout_qwen_v1',
                 'astra_holdout_pair_accounting_v1','astra_holdout_combined_v1','astra_posthoc_selected_gemma_v1'):
        directory=root/name
        report=json.loads((directory/'astra_identity_evaluation.json').read_text())
        payload=json.loads((directory/'dashboard_review.json').read_text())
        for condition in ('baseline','scenario'):
            if condition=='baseline' and ledger_comparison:continue
            scored=report['conditions'][condition]
            count=sum(e['clip_id'] in clips and e[condition]['counted'] for e in payload['events'])
            ledger_comparison.append({'condition':'baseline' if condition=='baseline' else name,
                'full_clip_counted_anchors':count,'missed_unit_lower_bound':scored['missed_unit_lower_bound'],
                'extra_anchor_lower_bound':scored['extra_anchor_lower_bound'],
                'known_false_merge_components':len(scored['known_false_merge_components']),
                'unresolved_count_anchors':len(scored['unresolved_anchors']),
                'unambiguous_unit_matches':scored['unambiguous_unit_matches'],
                'class_agreements':scored['class_agreements'],'lane_agreements':scored['lane_agreements'],
                'median_absolute_crossing_time_error_s':scored['median_absolute_crossing_time_error_s']})
    pair_run=root/'astra_holdout_verified_pairs_v1'
    pair_report=json.loads((pair_run/'astra_pair_evaluation.json').read_text())
    pair_rows=[json.loads(line) for line in (pair_run/'results.jsonl').read_text().splitlines()]
    pair_usage=resources(pair_rows)
    abstention_path=root/'jev_abstention_v1/evaluation.json'
    abstention=json.loads(abstention_path.read_text())
    result={'scope':'Four held-out source clips, source-routed high-risk events, and Astra model references requested by the user.',
        'reference_kind':'model_reference_not_human_gold','source_clips':sorted(clips),
        'source_seconds':sum(c['duration_s'] for c in clips.values()),
        'confirmed_reference_units':len(units),'possible_additional_units':sum(s['possible_additional_vehicles_max'] for s in segments),
        'full_clip_reference_provenance':provenance,'association_provenance':receipts,
        'primary_reference_blind_to_detector_proposals':True,'secondary_association_sees_source_anchors':True,
        'both_reference_stages_blind_to_candidate_answers':True,
        'model_task_comparison':comparison,'ledger_comparison':ledger_comparison,'runs':runs,
        'conditional_pair_evaluation':pair_report,'conditional_pair_resources':pair_usage,
        'total_candidate_http_requests':sum(x['http_requests'] for x in comparison)+pair_usage['http_requests'],
        'posthoc_jev_abstention':abstention,
        'astra_resource_note':'Four fresh-context Astra annotation tasks and four follow-up endpoint/association tasks ran through Codex quota. Per-request API tokens, internal turns and a dollar bill are not exposed; they are not estimated as HTTP requests.',
        'original_astra_32_evaluated':False,'absolute_speed_validated':False,
        'limits':['The camera and recording session are shared with development, although these clips were reserved.',
                  'The held-out source associations contain no confirmed false-trigger positives, so false-trigger recall is unmeasured here.',
                  'Model-reference agreement does not establish independent human accuracy or equality to the historical 26/32 result.',
                  'Class, physical-unit identity, counting, lane, time and speed are different acceptance tasks.',
                  'Full-clip counts alone can conceal missed units and duplicates. Identity-aware bounds and mixed-unit components are reported separately.',
                  'Candidate policies were frozen before reading Astra references. No confidence threshold was tuned on these references.',
                  'Hardware, cold compilation and client timing differ; measured latency is not an API price comparison.'],
        'report_code_sha256':digest(Path(__file__))}
    (root/'astra_holdout_report.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('astra_model_comparison.csv',comparison),('astra_ledger_comparison.csv',ledger_comparison)]:
        with (root/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_markdown(result,root.parent/'ASTRA_VALIDATION.md')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('traffic_analysis/traffic_review_runs'))
    p.add_argument('--package',type=Path,default=Path('traffic_analysis/traffic_review_data/astra_validation_v1'))
    a=p.parse_args();result=generate(a.runs,a.package)
    print(json.dumps({'reference_units':result['confirmed_reference_units'],
        'candidate_http_requests':result['total_candidate_http_requests'],
        'ledger_comparison':result['ledger_comparison']},indent=2))
