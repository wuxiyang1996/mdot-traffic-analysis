"""Replay actual development evidence/answers through the reusable local pipeline."""
import ast
import copy
import hashlib
import json
from pathlib import Path

from . import local_pipeline_overlay as overlay
from . import synchronized_guard_tool as guard
from . import unit_crossing_tool as unit
from .evidence import SourceStore
from .local_review_pipeline import write_guarded_pairs,empty_types,audit_http,utc
from .pair_accounting import components
from .prepare import digest
from .prepare_workload import prepare
from .synchronized_pair_evidence import prompt
from .trajectory_pair_route import read,rows,save,options

BASE=Path('traffic_analysis/traffic_review_data')
RUNS=Path('traffic_analysis/traffic_review_runs')
SOURCE=BASE/'live_holdout_v8/review'
OUTPUT=RUNS/'local_pipeline_replay_v8_v2'
SELECTION=BASE/'local_model_role_selection_v8_front_v2.json'
PARENT=RUNS/'local_pair_qwen_v8'
GRAPH=RUNS/'local_pair_qwen_accounting_v8/identity_graph.json'
TYPES=RUNS/'local_type_jev_short_v8'
GUARD=RUNS/'synchronized_merge_guard_jev_v8'
UNITS=RUNS/'unit_crossing_qwen_v8'


def normalized(value):
    if isinstance(value,dict):return {k:normalized(v) for k,v in value.items() if k!='path'}
    if isinstance(value,list):return [normalized(v) for v in value]
    return value


def compare_images(first,second):
    assert len(first)==len(second)
    for a,b in zip(first,second):
        assert a['sha256']==b['sha256']==digest(Path(a['path']))==digest(Path(b['path']))
        assert normalized(a)==normalized(b)


def main():
    assert not OUTPUT.exists()
    OUTPUT.mkdir(parents=True)
    store=SourceStore(SOURCE);policy_sha=digest(SELECTION)
    # The accounting decision functions must be unchanged from the sealed trial.
    def functions(path):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
    current=functions(Path(overlay.__file__))
    prior=functions(Path(__file__).with_name('native_merge_guard_v8.py'))
    assert all(current[n]==prior[n] for n in ('accepted_pairs','veto'))
    for name,sha in read(TYPES/'config.json')['code_sha256'].items():
        assert digest(Path('traffic_analysis')/name)==sha
    for name,sha in read(PARENT/'config.json')['code_sha256'].items():
        assert digest(Path(__file__).with_name(name))==sha
    # Rerender the source-only workload, without reading any reference labels.
    prepare(SOURCE,OUTPUT/'workload')
    rebuilt=read(OUTPUT/'workload/inputs.json')
    original=read(BASE/'trajectory_pair_holdout_v8/candidate_inputs.json')
    actual=[c for c in rebuilt['cases'] if c['task']=='vehicle_class']
    assert len(actual)==len(original['cases'])==77
    for a,b in zip(actual,original['cases']):
        assert {k:v for k,v in a.items() if k!='images'}=={k:v for k,v in b.items() if k!='images'}
    assert read(OUTPUT/'workload/pairs/inputs.json')['pairs']==read(BASE/'trajectory_pair_holdout_v8/pairs/inputs.json')['pairs']
    old_guard=read(BASE/'synchronized_merge_guard_v8/inputs.json')
    new_guard=guard.prepare(SOURCE,PARENT,GRAPH,OUTPUT/'guard_inputs')
    assert new_guard['unsupported_pairs']==old_guard['unsupported_pairs']
    assert [c['pair_id'] for c in new_guard['cases']]==[c['pair_id'] for c in old_guard['cases']]
    raw_guard={r['pair_id']:r for r in rows(GUARD/'results.jsonl')}
    for a,b in zip(new_guard['cases'],old_guard['cases']):
        assert normalized(a)==normalized(b)
        compare_images(a['evidence'],b['evidence'])
        text=prompt(a,options(a['pair_id']))
        assert text==raw_guard[a['pair_id']]['calls'][0]['prompt']
    expected=write_guarded_pairs(SOURCE,PARENT,GRAPH,new_guard,GUARD,OUTPUT/'guarded_pairs',policy_sha)
    assert expected==read(RUNS/'synchronized_merge_guard_jev_scenario_v8/accounting/identity_graph.json')
    assert rows(OUTPUT/'guarded_pairs/results.jsonl')==rows(RUNS/'synchronized_merge_guard_jev_scenario_v8/pairs/results.jsonl')
    parent=overlay.combine(SOURCE,TYPES,OUTPUT/'guarded_pairs',OUTPUT/'guarded',policy_sha,replay=True)
    unit.prepare(SOURCE,OUTPUT/'guarded/accounting/identity_graph.json',OUTPUT/'unit_inputs')
    manifest=read(OUTPUT/'unit_inputs/inputs.json');old_units=read(BASE/'unit_crossing_v8/prepared/inputs.json')
    assert len(manifest['cases'])==len(old_units['cases'])==4
    raw=rows(UNITS/'results.jsonl');by_id={r['case_id']:r for r in raw}
    for a,b in zip(manifest['cases'],old_units['cases']):
        assert normalized(a)==normalized(b)
        compare_images(a['evidence'],b['evidence'])
        row=by_id[a['case_id']]
        assert unit.selection_prompt(a)==row['calls'][0]['prompt']
        candidate=next(c for c in a['candidates'] if c['alias']==row['selected_alias'])
        dense,panels=unit.timing_views(store,a,candidate,read(Path(manifest['geometry_path'])),OUTPUT/'timing'/a['case_id'])
        saved=[{k:v for k,v in f.items() if k!='id'} for f in row['evidence'] if f['id'].startswith('physical_crossing_')]
        compare_images(dense,saved)
    final=overlay.apply_crossings(parent,raw,manifest,UNITS,digest(UNITS/'results.jsonl'),policy_sha,replay=True)
    original=read(UNITS/'dashboard_review.json')
    assert len(final['events'])==len(original['events'])==154
    for a,b in zip(final['events'],original['events']):
        for key in ('event_id','session_time_s','baseline','scenario'):assert a[key]==b[key],(a['event_id'],key)
    for key in ('baseline_aggregates','scenario_aggregates'):assert final[key]==original[key]
    assert final['scenario_aggregates']['vehicles']==149
    assert final['selected_policy_resource_usage']['http_requests']==287
    assert final['selected_policy_resource_usage']['actual_new_http_requests']==0
    save(OUTPUT/'dashboard_review.json',final)
    # A genuine unresolved result retains the physical-unit count, but no lane/time.
    unknown=copy.deepcopy(raw)
    for r in unknown:r.update(status='unknown',lane=None,crossing_interval_s=None,selected_alias='unknown')
    abstained=overlay.apply_crossings(parent,unknown,manifest,UNITS,digest(UNITS/'results.jsonl'),policy_sha,replay=True)
    unknown_lane=next(l for l in abstained['scenario_aggregates']['per_lane'] if l['lane']=='unknown')
    assert unknown_lane['vehicles']==4 and abstained['scenario_aggregates']['vehicles']==149
    roots={r['canonical_event_id'] for r in unknown}
    assert all(e['scenario']['session_time_s'] is None for e in abstained['events'] if e['event_id'] in roots)
    # Empty routes make zero requests and preserve the complete automatic ledger.
    empty=OUTPUT/'empty'
    type_manifest=dict(read(BASE/'trajectory_pair_holdout_v8/candidate_inputs.json'),cases=[])
    empty_types(type_manifest,empty/'types')
    cfg=dict(read(PARENT/'config.json'),requested_pair_ids=[],code_sha256={})
    save(empty/'pairs/config.json',cfg);(empty/'pairs/results.jsonl').touch();(empty/'pairs/http_journal.jsonl').touch()
    assert audit_http(empty/'types',dict(frozen_utc=''),{})['http_requests']==0
    assert audit_http(empty/'pairs',dict(frozen_utc=''),{})['http_requests']==0
    save(empty/'graph.json',components(store.events,[]))
    empty_guard=guard.prepare(SOURCE,empty/'pairs',empty/'graph.json',empty/'guard_inputs')
    guard.run(empty/'guard_inputs','jev',empty/'guard')
    assert guard.complete_reviews(empty_guard,[])==[]
    empty_parent=overlay.combine(SOURCE,empty/'types',empty/'pairs',empty/'combined',policy_sha,replay=True)
    unit.prepare(SOURCE,empty/'graph.json',empty/'unit_inputs')
    unit.run(empty/'unit_inputs','qwen',empty/'units')
    (empty/'units/http_journal.jsonl').touch(exist_ok=True)
    assert audit_http(empty/'guard',dict(frozen_utc=''),{})['http_requests']==0
    assert audit_http(empty/'units',dict(frozen_utc=''),{})['http_requests']==0
    empty_final=overlay.apply_crossings(empty_parent,[],read(empty/'unit_inputs/inputs.json'),empty/'units',digest(empty/'units/results.jsonl'),policy_sha,replay=True)
    assert empty_final['scenario_aggregates']['vehicles']==154 and empty_final['selected_policy_resource_usage']['http_requests']==0
    assert all(e['scenario'][k]==e['baseline'][k] for e in empty_final['events'] for k in ('counted','lane','vehicle_class','provisional_mph'))
    assert all(e['scenario']['session_time_s']==e['session_time_s'] for e in empty_final['events'])
    files=[p for p in OUTPUT.rglob('*') if p.is_file()]
    save(OUTPUT/'replay_report.json',dict(completed_utc=utc(),semantic_replay_passed=True,
        new_http_requests=0,reused_http_requests=287,source_records=154,scenario_count=149,
        source_only_type_cases_reproduced=77,base_pair_candidates_reproduced=162,
        guard_supported_cases=11,guard_source_abstentions=7,unit_crossing_cases=4,
        prompt_and_image_equivalence=True,scenario_events_and_aggregates_exact=True,
        all_unit_unknown_branch_passed=True,empty_all_stages_passed=True,
        reference_labels_loaded=False,independent_model_validation=False,
        selection_sha256=policy_sha,code_sha256=digest(Path(__file__)),
        generic_code_sha256={str(p):digest(p) for p in [Path(overlay.__file__),Path(guard.__file__),Path(__file__).with_name('local_review_pipeline.py')]},
        artifact_sha256={str(p):digest(p) for p in files}))
    print(json.dumps(dict(replay='passed',reused_http_requests=287,new_http_requests=0,source_records=154,scenario_count=149)))


if __name__=='__main__':main()
