"""Identity-aware scoring from the separate Astra source-event association pass."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .astra_evaluate import load_reference, resolved_region
from .prepare import digest
from .type_taxonomy import LEGACY_LABELS, reference_label


def references(package):
    manifest,clips,rows,segments,provenance=load_reference(package)
    units={r['reference_id']:r for r in rows}
    associations={};receipts=[]
    for clip in clips:
        folder=package/clip
        packet=json.loads((folder/'associations/inputs.json').read_text())
        path=folder/'astra_associations.json';annotation=json.loads(path.read_text())
        if packet['reference_sha256']!=digest(folder/'astra_reference.json'):
            raise ValueError('Primary reference changed after association setup')
        if annotation.get('candidate_model_outputs_seen') is not False or annotation.get('historical_labels_seen') is not False:
            raise ValueError('Associator was exposed to candidate decisions or historical labels')
        items=annotation['items'];expected={p['event_id'] for p in packet['items']}
        if len(items)!=len(expected) or {p['event_id'] for p in items}!=expected:
            raise ValueError('Every requested source anchor needs an association result')
        for item in packet['items']:
            if digest(Path(item['sheet']))!=item['sheet_sha256']:
                raise ValueError('Source association evidence changed')
        for row in items:
            key=row['event_id'];unit=row['unit_reference_id']
            if (row['association_status']=='matched_reference')!=(unit is not None):
                raise ValueError('Inconsistent association status')
            if unit is not None and unit not in units:
                raise ValueError('Unknown primary reference unit')
            if key in associations and associations[key].get('unit_reference_id')!=unit:
                raise ValueError('Conflicting independent source-anchor association')
            associations[key]=row
        endpoint=folder/'endpoint_audit.json';end=json.loads(endpoint.read_text())
        if 'additional_vehicles' not in end:
            raise ValueError('Endpoint audit must explicitly record additional vehicles')
        if end['additional_vehicles']:
            raise ValueError('Endpoint audit found additional units; preserve and adjudicate the primary reference before scoring')
        receipts.append({'clip_id':clip,'association_sha256':digest(path),
                         'endpoint_audit_sha256':digest(endpoint),'requested_anchors':len(expected)})
    return manifest,clips,units,segments,associations,provenance,receipts


def score_units(events,unit_references,associations,clips,segments,condition):
    reference={key:r for key,r in unit_references.items() if resolved_region(r,segments)}
    by_id={e['event_id']:e for e in events}
    roots=[e for e in events if e['clip_id'] in clips and e[condition]['counted'] and resolved_region(e,segments)]
    members=defaultdict(list)
    for event in events:
        root=event['event_id'] if condition=='baseline' else event['scenario']['canonical_event_id']
        members[root].append(event['event_id'])
    possibilities={};unresolved=[];mixed={}
    for event in roots:
        key=event['event_id']
        known={associations.get(member,{}).get('unit_reference_id') for member in members[key]}-{None}
        known &= set(reference)
        if len(known)>1:mixed[key]=sorted(known)
        possibilities[key]=known
        if not known:
            # Unresolved anchors can hide a reference unit. Permit any unit in
            # that clip only for optimistic count bounds; never award class,
            # lane, timing or identity correctness for that hypothetical match.
            status=associations.get(key,{}).get('association_status','unresolved')
            if status not in ('no_physical_vehicle','outside_primary_clip'):
                unresolved.append(key)
                possibilities[key]={rkey for rkey,r in reference.items() if r['clip_id']==event['clip_id']}
    keys=sorted(reference)
    costs=np.full((len(keys),len(roots)),1e6)
    for i,key in enumerate(keys):
        for j,event in enumerate(roots):
            identity=event['event_id']
            if key in possibilities[identity]:
                costs[i,j]=min(abs(event['session_time_s']-reference[key]['session_time_s']),100)+(100 if identity in unresolved else 0)
    pairs=[]
    if len(keys) and roots:
        a,b=linear_sum_assignment(costs)
        for i,j in zip(a,b):
            if costs[i,j]>=1e6:continue
            key=keys[i];event=roots[j];identity=event['event_id'];r=reference[key]
            certain=(identity not in unresolved and identity not in mixed and
                     associations.get(identity,{}).get('unit_reference_id')==key)
            pairs.append({'reference_id':key,'event_id':identity,'association_unambiguous':certain,
                'lane_agrees':event[condition]['lane']==r['lane'] if certain else None,
                'class_agrees':event[condition]['vehicle_class']==r['vehicle_class'] if certain else None,
                'reference_class':r['vehicle_class'],
                'crossing_time_error_s':event['session_time_s']-r['session_time_s'] if certain else None})
    certain=[p for p in pairs if p['association_unambiguous']]
    return {'reference_units':len(keys),'counted_anchors':len(roots),'optimistic_unit_matches':len(pairs),
        'missed_unit_lower_bound':len(keys)-len(pairs),'extra_anchor_lower_bound':len(roots)-len(pairs),
        'matched_event_error_lower_bound':len(keys)+len(roots)-2*len(pairs),
        'known_false_merge_components':mixed,'unresolved_anchors':unresolved,
        'unambiguous_unit_matches':len(certain),'lane_agreements':sum(p['lane_agrees'] for p in certain),
        'class_agreements':sum(p['class_agrees'] for p in certain),
        'class_groups':{label:{'matched':sum(p['reference_class']==label for p in certain),
            'agrees':sum(p['reference_class']==label and p['class_agrees'] for p in certain)}
                        for label in sorted({r['vehicle_class'] for r in reference.values()})},
        'median_absolute_crossing_time_error_s':float(np.median([abs(p['crossing_time_error_s']) for p in certain])) if certain else None,
        'matches':pairs,
        'unrepresented_reference_units':[key for key in keys if not any(key in values for values in possibilities.values())]}


def evaluate(package,overlay,output):
    manifest,clips,units,segments,associations,provenance,receipts=references(package)
    payload=json.loads(overlay.read_text())
    if payload['sources']['source_manifest_sha256']!=manifest['source_manifest_sha256']:
        raise ValueError('Candidate source ledger differs from the blind packet')
    conditions={name:score_units(payload['events'],units,associations,clips,segments,name) for name in ('baseline','scenario')}
    baseline,scenario=conditions['baseline'],conditions['scenario']
    result={'reference_kind':'astra_model_reference_not_human_gold','full_clip_reference_provenance':provenance,
        'association_provenance':receipts,'source_clips':sorted(clips),'unresolved_reference_segments':segments,
        'overlay_sha256':digest(overlay),'conditions':conditions,
        'model_reference_checks':{
            'fewer_unit_errors':scenario['matched_event_error_lower_bound']<baseline['matched_event_error_lower_bound'],
            'no_increase_in_missed_units':scenario['missed_unit_lower_bound']<=baseline['missed_unit_lower_bound'],
            'no_known_false_merge_components':not scenario['known_false_merge_components'],
            'no_new_unresolved_count_anchors':not (set(scenario['unresolved_anchors'])-set(baseline['unresolved_anchors']))},
        'limits':['Astra generated both full-clip references and proposal-guided source associations; neither is human ground truth.',
                  'Full-clip enumeration was blind to detector proposals; the later association stage sees source event anchors, but no candidate decisions.',
                  'Unresolved anchors are allowed optimistic reference matches for lower bounds only. Known mixed-unit components are always reported.',
                  'Class, lane and time scores exclude hypothetical matches and mixed-unit components.'],
        'original_astra_32_evaluated':False,'absolute_speed_validated':False,
        'evaluator_sha256':digest(Path(__file__))}
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result


def task_scores(package,run,output):
    _,clips,units,_,associations,_,_=references(package)
    candidate_inputs=json.loads((package/'candidate_inputs.json').read_text())
    source_data=Path(candidate_inputs['source_data'])
    source=json.loads((source_data/'source_events.json').read_text())['events']
    source={e['event_id']:e for e in source}
    representative={}
    for identity,a in associations.items():
        unit=a['unit_reference_id']
        if unit is not None:
            key=(abs(source[identity]['session_time_s']-units[unit]['session_time_s']),identity)
            if unit not in representative or key<representative[unit]:representative[unit]=key
    rows=[json.loads(line) for line in (run/'results.jsonl').read_text().splitlines()]
    config=json.loads((run/'config.json').read_text())
    type_labels=config.get('type_labels',LEGACY_LABELS)
    if len(rows)!=len(config['requested_case_ids']) or {r['case_id'] for r in rows}!=set(config['requested_case_ids']):
        raise ValueError('Task comparison requires a record, including errors, for every requested case')
    baseline=json.loads((source_data/'baseline_events.json').read_text())
    details=[]
    for row in rows:
        identity=row['event_id'];association=associations.get(identity);unit=association.get('unit_reference_id') if association else None
        target=None
        if row['task']=='vehicle_class' and unit:
            target=reference_label(units[unit]['vehicle_class'],type_labels)
        if row['task']=='event_validity' and association:
            if unit:target='independent_vehicle' if representative[unit][1]==identity else 'duplicate'
            elif association['association_status']=='no_physical_vehicle':target='false_trigger'
            elif association['association_status']=='unresolved':target='unknown'
        record={'case_id':row['case_id'],'event_id':identity,'task':row['task'],'reference':target,
            'prediction':row.get('prediction'),'eligible':target is not None,
            'correct':target is not None and not row.get('error') and row.get('prediction')==target,
            'reference_unit_id':unit,'error':row.get('error'),
            'baseline_vehicle_class':baseline[identity]['vehicle_class'],
            'baseline_class_was_definite':baseline[identity]['vehicle_class']!='uncertain'}
        if row['task']=='vehicle_class':
            prior=reference_label(baseline[identity]['vehicle_class'],type_labels)
            record.update(baseline_prediction=prior,baseline_correct=target is not None and prior==target)
        parent=row.get('same_vehicle_event_id')
        if row['task']=='event_validity' and row.get('prediction')=='duplicate' and parent:
            parent_unit=associations.get(parent,{}).get('unit_reference_id')
            record['parent_reference_unit_id']=parent_unit
            record['identity_link_agrees']=bool(unit and parent_unit==unit)
            record['identity_link_is_known_wrong']=bool(unit and parent_unit and parent_unit!=unit)
        details.append(record)
    tasks={}
    for task in ('vehicle_class','event_validity'):
        local=[r for r in details if r['task']==task];eligible=[r for r in local if r['eligible']]
        tasks[task]={'requested':len(local),'reference_evaluable':len(eligible),'correct':sum(r['correct'] for r in eligible),
            'unscored_case_ids':[r['case_id'] for r in local if not r['eligible']],
            'groups':{label:{'n':sum(r['reference']==label for r in eligible),
                      'correct':sum(r['reference']==label and r['correct'] for r in eligible)}
                      for label in sorted({r['reference'] for r in eligible})},
            'routing_groups':{group:{'n':sum(r['baseline_class_was_definite']==definite for r in eligible),
                                   'correct':sum(r['baseline_class_was_definite']==definite and r['correct'] for r in eligible),
                                   'baseline_type_correct':sum(r['baseline_class_was_definite']==definite and r.get('baseline_correct',False) for r in eligible) if task=='vehicle_class' else None}
                              for group,definite in [('already_definite',True),('initially_uncertain',False)]}}
    result={'reference_kind':'astra_model_reference_not_human_gold','tasks':tasks,'details':details,
        'type_labels':list(type_labels),
        'known_wrong_identity_links':sum(r.get('identity_link_is_known_wrong',False) for r in details),
        'event_status_definition':'One canonical record per Astra unit, chosen by closest source timestamp to Astra front crossing; other records of that same unit are duplicates. Record-status disagreement alone is not a missed physical unit.',
        'results_sha256':digest(run/'results.jsonl'),'original_astra_32_evaluated':False}
    output.write_text(json.dumps(result,indent=2)+'\n');return result


def pair_scores(package,run,output):
    _,_,units,_,associations,_,receipts=references(package)
    config=json.loads((run/'config.json').read_text())
    rows=[json.loads(line) for line in (run/'results.jsonl').read_text().splitlines()]
    if len(rows)!=len(config['requested_pair_ids']) or {r['pair_id'] for r in rows}!=set(config['requested_pair_ids']):
        raise ValueError('Every requested pair needs a result or error record')
    details=[]
    for row in rows:
        a,b=[associations.get(row[key],{}) for key in ('event_a','event_b')]
        ua,ub=a.get('unit_reference_id'),b.get('unit_reference_id');reference=None
        if ua and ub:reference='same_unit' if ua==ub else 'different_units'
        elif any(x.get('association_status')=='no_physical_vehicle' for x in (a,b)):reference='not_two_vehicles'
        details.append({'pair_id':row['pair_id'],'event_a':row['event_a'],'event_b':row['event_b'],
            'reference':reference,'reference_units':[ua,ub],
            'proposal':row['calls'][0].get('prediction') if row.get('calls') else None,
            'final':row.get('prediction'),'error':row.get('error')})
    eligible=[r for r in details if r['reference'] is not None]
    stages={}
    for stage in ('proposal','final'):
        stages[stage]={'reference_evaluable':len(eligible),'correct':sum(r[stage]==r['reference'] and not r['error'] for r in eligible),
            'groups':{label:{'n':sum(r['reference']==label for r in eligible),
                'correct':sum(r['reference']==label and r[stage]==label and not r['error'] for r in eligible)}
                for label in ('same_unit','different_units','not_two_vehicles')},
            'known_wrong_merges':[r['pair_id'] for r in eligible if r[stage]=='same_unit' and r['reference']!='same_unit'],
            'unevaluable_merge_proposals':[r['pair_id'] for r in details if r['reference'] is None and r[stage]=='same_unit']}
    result={'reference_kind':'astra_model_reference_not_human_gold','requested':len(rows),
        'reference_evaluable':len(eligible),'unscored_pair_ids':[r['pair_id'] for r in details if r['reference'] is None],
        'stages':stages,'details':details,'association_provenance':receipts,
        'logical_model_operations':sum(r['model_calls'] for r in rows),'http_requests':sum(r['http_requests'] for r in rows),
        'results_sha256':digest(run/'results.jsonl'),'original_astra_32_evaluated':False}
    output.write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=Path('traffic_analysis/traffic_review_data/astra_validation_v1'))
    p.add_argument('--overlay',type=Path)
    p.add_argument('--run',type=Path)
    p.add_argument('--pair-run',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.overlay:
        result=evaluate(a.package,a.overlay,a.output)
        print(json.dumps({key:{k:value[k] for k in ('missed_unit_lower_bound','extra_anchor_lower_bound','known_false_merge_components')} for key,value in result['conditions'].items()},indent=2))
    elif a.run:
        print(json.dumps(task_scores(a.package,a.run,a.output)['tasks'],indent=2))
    elif a.pair_run:
        print(json.dumps(pair_scores(a.package,a.pair_run,a.output)['stages'],indent=2))
    else:p.error('Choose --overlay, --run or --pair-run')
