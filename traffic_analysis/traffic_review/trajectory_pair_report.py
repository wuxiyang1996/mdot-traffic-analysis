"""Audit paired trajectory evidence and score every unchanged-source replay."""
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .anchor_holdout_report import audit_http, group_reference
from .astra_identity_evaluate import evaluate, references
from .prepare import digest
from .trajectory_pair_assemble_v2 import RULE, MODES, assemble, select_reviews
from .trajectory_pair_route import options
from .trajectory_pair_route_v2 import DATA, RUNS, BACKENDS, CONDITIONS, prompt, read, rows


def audit_pair_export(path,source_data):
    """Check the new assembler's provenance and the same ledger/flow invariants."""
    payload=read(path);cfg=read(path.parent/'config.json')
    assert cfg['route_rule_sha256']==digest(RULE)
    for run,sha in cfg['source_runs'].items():assert digest(Path(run)/'results.jsonl')==sha
    assert payload['validated_for_automatic_updates'] is False
    original=read(source_data/'baseline_events.json');by_id={e['event_id']:e for e in payload['events']}
    assert len(by_id)==len(payload['events'])==len(original)
    for event in payload['events']:
        prior=original[event['event_id']];base=event['baseline'];state=event['scenario']
        assert base['counted'] and base['vehicle_class']==prior['vehicle_class'] and base['lane']==prior['lane']
        parent=by_id[state['canonical_event_id']]
        assert state['validated'] is False and parent['scenario']['canonical_event_id']==parent['event_id']
        if state['counted']:assert parent['event_id']==event['event_id']
        if state.get('class_identity_binding') or state.get('crossing_time_status'):assert state['provisional_mph'] is None
    for mode in ('baseline','scenario'):
        aggregate=payload[mode+'_aggregates'];counted=[e for e in payload['events'] if e[mode]['counted']]
        assert len(counted)==aggregate['vehicles']==sum(aggregate['classes'].values())==sum(l['vehicles'] for l in aggregate['per_lane'])
        assert math.isclose(aggregate['all_lanes_flow_veh_h'],len(counted)*3600/aggregate['observed_seconds'])
        for lane in aggregate['per_lane']:
            assert lane['vehicles']==sum(e[mode]['lane']==lane['lane'] for e in counted)
            assert math.isclose(lane['flow_veh_h_lane'],lane['vehicles']*3600/lane['observed_seconds'])
    return payload


def main():
    manifest=read(DATA/'inputs.json');rule=read(RULE);cases={c['case_id']:c for c in manifest['cases']}
    assert rule['inputs_sha256']==digest(DATA/'inputs.json') and rule['frozen_utc']>manifest['frozen_utc']
    packages={n:Path(f'traffic_analysis/traffic_review_data/event_cohort_audit_v1/{n}/evaluation_package') if n!='v7'
        else Path('traffic_analysis/traffic_review_data/event_trajectory_audit_v1/evaluation_package') for n in manifest['cohorts']}
    refs={n:references(p) for n,p in packages.items()};labels={}
    for key,case in cases.items():
        associations=refs[case['dataset']][4];a=associations[case['event_a']]['unit_reference_id'];b=associations[case['event_b']]['unit_reference_id']
        assert a and b;labels[key]='same_unit' if a==b else 'different_units'
    evidence={};resources={};raw={};scores={}
    for backend in BACKENDS:
        for condition in CONDITIONS:
            name=backend+'_'+condition;run=RUNS/f'trajectory_pair_{name}_v2'
            resources[name]=audit_http(run,rule,evidence);raw[name]={r['case_id']:r for r in rows(run/'results.jsonl')}
            assert read(run/'config.json')['manifest_sha256']==digest(DATA/'inputs.json')
            for key,row in raw[name].items():
                case=cases[key];assert len(row['calls'])==1 and row['calls'][0]['prompt']==prompt(case,options(key))
                assert list(row['calls'][0]['options'].items())==list(options(key).items())
                expected=case['anchors']+(case['trajectory_strips'] if condition=='trajectory' else [])
                assert [r['sha256'] for r in row['evidence']]==[r['sha256'] for r in expected]
                assert len(expected)<=4
            scores[name]={'n':len(labels),'correct':sum(not r.get('error') and r['prediction']==labels[k] for k,r in raw[name].items()),
                'groups':{label:{'n':sum(v==label for v in labels.values()),
                    'correct':sum(not raw[name][k].get('error') and raw[name][k]['prediction']==label for k,v in labels.items() if v==label),
                    'predictions':dict(Counter(raw[name][k]['prediction'] for k,v in labels.items() if v==label))} for label in ('same_unit','different_units')}}
    recovery=read(DATA/'protocol_recovery.json');failed_attempts=0
    for name,spec in recovery['prior_runs'].items():
        run=Path(spec['path']);assert digest(run/'results.jsonl')==spec['results_sha256']
        assert digest(run/'http_journal.jsonl')==spec['http_journal_sha256']
        journal=rows(run/'http_journal.jsonl');old=rows(run/'results.jsonl');ids={a['attempt_id'] for r in old for a in r['http_attempts']}
        assert {r['attempt_id'] for r in journal if r['event']=='started'}=={r['attempt_id'] for r in journal if r['event']=='finished'}==ids
        assert len(journal)==2*len(ids);failed_attempts+=len(ids)
    assert failed_attempts==recovery['prior_http_attempts']
    conditions={};parent_results={};pair_decisions={}
    for backend in BACKENDS:
        anchor=raw[backend+'_anchors'];trajectory=raw[backend+'_trajectory']
        for mode in MODES:
            key=backend+'_'+mode;datasets={}
            pair_decisions[key]=[{'pair_id':p,'dataset':cases[p]['dataset'],'event_a':cases[p]['event_a'],
                'event_b':cases[p]['event_b'],'reference':labels[p],
                'prediction':select_reviews(anchor[p],trajectory[p],mode)[1],
                'selected_http_requests':sum(r['http_requests'] for r in select_reviews(anchor[p],trajectory[p],mode)[0])} for p in cases]
            for name,spec in manifest['cohorts'].items():
                payload=assemble(name,backend,mode);root=RUNS/f'trajectory_pair_candidate_{key}_{name}_v2'
                path=root/'combined/dashboard_review.json';audit_pair_export(path,Path(spec['source_data']))
                score=evaluate(packages[name],path,RUNS/f'trajectory_pair_identity_{key}_{name}_v2.json')['conditions']['scenario']
                if name not in parent_results:
                    parent_path=RUNS/f'negative_confirm_parent_{name}_v1/dashboard_review.json' if name!='v7' else RUNS/'presence_holdout_qwen_combined_v7/dashboard_review.json'
                    parent_results[name]=evaluate(packages[name],parent_path,RUNS/f'trajectory_pair_parent_identity_{name}_v2.json')['conditions']['scenario']
                parent=parent_results[name];associations=refs[name][4]
                graph=read(root/'accounting/identity_graph.json');groups=group_reference(graph,associations)
                parent_graph=read(Path(spec['parent_ledger'])/'identity_graph.json')
                invalid=[g for g in groups if g['reference_kind']!='same_vehicle']
                before={r['reference_id']:r for r in parent['matches'] if r['association_unambiguous']}
                after={r['reference_id']:r for r in score['matches'] if r['association_unambiguous']};common=set(before)&set(after)
                records={e['event_id']:e for e in payload['events']}
                for event in payload['events']:
                    state=event['scenario']
                    if not state['counted']:
                        assert state['canonical_event_id']!=event['event_id']
                        assert records[state['canonical_event_id']]['scenario']['counted']
                    if graph['canonical'][event['event_id']]!=event['event_id'] or any(event['event_id'] in g['members'] for g in graph['components']):
                        assert state['provisional_mph'] is None
                assert all(len({graph['canonical'][i] for i in g['members']})==1 for g in parent_graph['components'])
                datasets[name]={'parent':parent,'candidate':score,'identity_groups':groups,'invalid_groups':invalid,
                    'parent_groups_preserved':True,'false_event_deletions':0,
                    'same_unambiguous_class_units':{'n':len(common),'parent_correct':sum(before[i]['class_agrees'] for i in common),
                        'candidate_correct':sum(after[i]['class_agrees'] for i in common)},
                    'dashboard':str(path),'dashboard_sha256':digest(path),
                    'resource_usage':payload['selected_policy_resource_usage'],
                    'provisional_speed_estimates':sum(e['scenario']['counted'] and e['scenario']['provisional_mph'] is not None for e in payload['events'])}
            same=sum(d['same_unambiguous_class_units']['candidate_correct'] for d in datasets.values())
            previous=sum(d['same_unambiguous_class_units']['parent_correct'] for d in datasets.values())
            conditions[key]={'datasets':datasets,'parent_misses':sum(d['parent']['missed_unit_lower_bound'] for d in datasets.values()),
                'candidate_misses':sum(d['candidate']['missed_unit_lower_bound'] for d in datasets.values()),
                'parent_extras':sum(d['parent']['extra_anchor_lower_bound'] for d in datasets.values()),
                'candidate_extras':sum(d['candidate']['extra_anchor_lower_bound'] for d in datasets.values()),
                'invalid_groups':sum(len(d['invalid_groups']) for d in datasets.values()),
                'selected_new_pair_http_requests':sum(r['selected_http_requests'] for r in pair_decisions[key]),
                'saved_policy_http_attempts':sum(d['resource_usage']['http_requests'] for d in datasets.values()),
                'same_unit_class_before':previous,'same_unit_class_after':same,
                'passes_development_checks':all(d['candidate']['missed_unit_lower_bound']<=d['parent']['missed_unit_lower_bound'] and not d['invalid_groups'] for d in datasets.values())
                    and sum(d['candidate']['extra_anchor_lower_bound'] for d in datasets.values())<sum(d['parent']['extra_anchor_lower_bound'] for d in datasets.values()) and same>=previous}
    report={'audited_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_reuse_whole_event_canonical_link_route',
        'manifest_sha256':digest(DATA/'inputs.json'),'accounting_rule_sha256':digest(RULE),
        'source_events':manifest['source_events'],'reference_units':sum(len(r[2]) for r in refs.values()),
        'routed_pairs':len(cases),'reference_pair_groups':dict(Counter(labels.values())),
        'pair_scores':scores,'policy_pair_decisions':pair_decisions,'conditions':conditions,'resources':resources,
        'completed_matched_comparison_http_requests':sum(r['http_requests'] for r in resources.values()),
        'preserved_initial_protocol_http_attempts':failed_attempts,
        'actual_new_http_requests':sum(r['http_requests'] for r in resources.values())+failed_attempts,
        'protocol_recovery':recovery,'new_astra_tasks':0,'evidence_files_verified':len(evidence),
        'actual_prepared_trajectory_bundles':len(cases)*2,
        'trajectory_evidence_scope':'Source crops are retrieved once in preparation, then the identical cached images are supplied to every backend. Per-run tool traces record bundle use, not new video decoding.',
        'type_model_answers_changed':False,'point_based_false_event_deletions':0,
        'original_references_preserved':True,'original_32_evaluated':False,'absolute_speed_validated':False,
        'independent_validation':False,'validated_for_automatic_updates':False,
        'uploaded':False,'pushed':False,'deployed':False,'report_code_sha256':digest(Path(__file__))}
    (RUNS/'trajectory_pair_report_v2.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{s:v[s] for s in ('candidate_misses','candidate_extras','invalid_groups','selected_new_pair_http_requests','passes_development_checks')} for k,v in conditions.items()},indent=2))


if __name__=='__main__':main()
