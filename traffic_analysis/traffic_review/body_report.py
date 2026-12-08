"""Report failed evidence-gating ablations and independent Astra counterchecks."""
import json
import shutil
from pathlib import Path

from .prepare import digest


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(raw, references, field):
    groups = {g: {'n':0, 'correct':0} for g in ('passenger_car','truck','unknown')}
    unscored = []
    for row in raw:
        ref = references[row['case_id']]
        if ref is None:
            unscored.append(row['case_id']); continue
        groups[ref]['n'] += 1
        groups[ref]['correct'] += row.get(field) == ref
    return {'correct':sum(g['correct'] for g in groups.values()),
            'n':sum(g['n'] for g in groups.values()), 'groups':groups, 'unscored_case_ids':unscored}


def countercheck(root):
    package = root/'traffic_review_data/astra_countercheck_v1'
    primary = root/'traffic_review_data/astra_validation_v1'
    results = []; pairs = []; checked = set()
    for clip in ('005','010','020','026'):
        folder = package/clip
        packet_path = folder/'packet.json'; reference_path = folder/'independent_reference.json'
        packet = json.loads(packet_path.read_text()); reference = json.loads(reference_path.read_text())
        assert reference['source_packet_sha256'] == digest(packet_path)
        assert not any(reference[k] for k in ('prior_reference_seen','candidate_outputs_seen','detector_proposals_seen'))
        assert set(v['path'] for v in packet['contact_sheets']) <= set(reference['all_sheets_inspected'])
        views = packet['contact_sheets'][:]
        for path in folder.glob('detail_*/frames.json'): views += json.loads(path.read_text())
        view_map = {v['path']:v for v in views}
        for view in views:
            assert digest(Path(view['path'])) == view['sha256']
            checked.add(view['path'])
        for vehicle in reference['vehicles']:
            start, end = vehicle['crossing_bracket_s']
            assert start <= vehicle['crossing_clip_time_s'] <= end
            cited = []
            for evidence in vehicle['evidence']:
                times = [f['clip_time_s'] for f in view_map[evidence['sheet']]['frames']]
                for t in evidence['frame_times_s']:
                    assert min(abs(t-v) for v in times) <= .0011
                cited += evidence['frame_times_s']
            assert min(abs(start-t) for t in cited) <= .0011
            assert min(abs(end-t) for t in cited) <= .0011
        original_path = primary/clip/'astra_reference.json'
        original = json.loads(original_path.read_text())
        old = [v for v in original['vehicles'] if packet['window_start_s'] <= v['crossing_clip_time_s'] <= packet['window_end_s']]
        matches = []
        for vehicle in reference['vehicles']:
            candidates = [v for v in old if abs(v['crossing_clip_time_s']-vehicle['crossing_clip_time_s']) <= .2
                          and abs(v['gate_x_px']-vehicle['gate_x_px']) <= 25]
            # Do not silently resolve ambiguous matching by temporal proximity.
            assert len(candidates) == 1
            before = candidates[0]
            matches.append(before['reference_id'])
            pairs.append({'clip_id':clip,'primary_unit':before['reference_id'],
                          'counter_unit':vehicle['reference_id'],'primary_class':before['vehicle_class'],
                          'counter_class':vehicle['vehicle_class'],'lane_agrees':before['lane']==vehicle['lane'],
                          'crossing_time_delta_s':vehicle['crossing_clip_time_s']-before['crossing_clip_time_s']})
        assert len(set(matches)) == len(matches) == len(old)
        results.append({'clip_id':clip,'primary_confirmed':len(old),'counter_confirmed':len(reference['vehicles']),
                        'boundary_or_other_uncertainty':reference['unresolved_segments'],
                        'primary_reference_sha256':digest(original_path),'counter_reference_sha256':digest(reference_path)})
    unrepresented = json.loads((root/'traffic_review_runs/astra_unrepresented_diagnostic.json').read_text())['cases']
    matched_ids = {p['primary_unit'] for p in pairs}
    assert all(c['reference']['reference_id'] in matched_ids for c in unrepresented)
    result = {'scope':'Post-hoc selected windows; independent fresh-context Astra reviewers, same model family and footage, not human truth or a new held-out test.',
              'reviewer_tasks':3,'reviewed_windows':results,'unit_matches':pairs,
              'confirmed_unit_agreements':len(pairs),'class_agreements':sum(p['primary_class']==p['counter_class'] for p in pairs),
              'lane_agreements':sum(p['lane_agrees'] for p in pairs),
              'previously_unrepresented_units_reconfirmed':[c['reference']['reference_id'] for c in unrepresented],
              'stable_unknown_units':[p['primary_unit'] for p in pairs if p['primary_class']==p['counter_class']=='uncertain'],
              'class_disagreements':[p for p in pairs if p['primary_class']!=p['counter_class']],
              'verified_evidence_images':len(checked),'primary_references_modified':False}
    (root/'traffic_review_runs/astra_countercheck_report.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    root=Path('traffic_analysis'); runs=root/'traffic_review_runs'
    historical=json.loads((root/'traffic_review_data/benchmark_v1/labels.json').read_text())
    dev_refs={k:v['reference_label'] for k,v in historical.items()}
    astra=json.loads((runs/'astra_holdout_gemma_v1/astra_task_evaluation.json').read_text())
    new_refs={r['case_id']:r['reference'] if r['eligible'] else None for r in astra['details'] if r['task']=='vehicle_class'}
    summaries=[]
    checked_evidence={}
    for name, refs, count in [('gemma_body_development_v1',dev_refs,16),
                              ('gemma_evidence_gate_development_v1',dev_refs,16),
                              ('gemma_evidence_gate_astra_development_v1',new_refs,64)]:
        directory=runs/name; raw=rows(directory/'results.jsonl');config=json.loads((directory/'config.json').read_text())
        assert len(raw)==len(set(r['case_id'] for r in raw))==count
        assert {r['case_id'] for r in raw}==set(config['requested_case_ids'])
        assert not any(r.get('error') for r in raw)
        for row in raw:
            assert row['prediction_is_validated'] is False
            for image in row['evidence']:
                path=image['path']
                if path not in checked_evidence:checked_evidence[path]=digest(Path(path))
                assert checked_evidence[path]==image['sha256']
        for path,expected in config['code_sha256'].items():assert digest(directory/'source'/path)==expected
        summary={'run':name,'decision_records':len(raw),'completed_case_http_requests':sum(r['http_requests'] for r in raw),
                 'tool_retrievals':sum(r['tool_calls'] for r in raw),'conditions':{},'adopted':False,
                 'results_sha256':digest(directory/'results.jsonl')}
        for field in ('direct_prediction','gated_prediction','prediction'):
            if field in raw[0]: summary['conditions'][field]=score(raw,refs,field)
        if (directory/'resume_instrumentation.json').exists():
            summary['interruption']=json.loads((directory/'resume_instrumentation.json').read_text())
            journal=rows(directory/'resume_http_journal.jsonl')
            started={r['attempt_id'] for r in journal if r['phase']=='started'}
            finished={r['attempt_id'] for r in journal if r['phase']!='started'}
            assert started==finished
            before=summary['interruption']['completed_rows_before_resume']
            assert len(started)==sum(r['http_requests'] for r in raw[before:])
            summary['total_http_attempts_exact']=False
            summary['interruption_note']='One process exited with SIGTERM (143). Completed rows were preserved and the exact policy resumed. Requests from the incomplete pre-resume case are not recoverable; reported completed-case usage is a lower bound.'
            wrapper=Path('.runtime/resume_gate_journal.py')
            assert digest(wrapper)==summary['interruption']['wrapper_sha256']
            shutil.copyfile(wrapper,directory/'source/resume_gate_journal.py')
        summaries.append(summary)
    checked=countercheck(root)
    dashboard=runs/'astra_posthoc_selected_gemma_v1/dashboard_review.json'
    prior=json.loads((dashboard.parent/'astra_identity_evaluation.json').read_text())
    assert digest(dashboard)==prior['overlay_sha256']
    result={'scope':'Development ablations after the completed initial Astra comparison; no new untouched performance claim.',
            'runs':summaries,'astra_countercheck':checked,
            'completed_case_http_requests_lower_bound':sum(s['completed_case_http_requests'] for s in summaries),
            'candidate_evidence_files_verified':len(checked_evidence),
            'selected_dashboard_hash_unchanged':digest(dashboard),
            'selected_policy_changed':False,'original_astra_32_evaluated':False,
            'next_required_work':'Resolve target identity and useful body evidence before another type-policy trial. Keep the unused source clips reserved for testing a development-selected improvement.'}
    (runs/'body_evidence_report.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'BODY_EVIDENCE_EXPERIMENTS.md').write_text('''# Body-evidence experiments and Astra countercheck: 6 December 2026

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
''')
    print(json.dumps({'recorded_http_lower_bound':result['completed_case_http_requests_lower_bound'],
                      'reference_unit_agreements':checked['confirmed_unit_agreements'],
                      'reference_class_agreements':checked['class_agreements'],
                      'selected_policy_changed':False},indent=2))


if __name__=='__main__':main()
