"""Export immutable baseline counts and a separate, unvalidated review scenario."""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .evidence import SourceStore
from .prepare import digest, read_csv
from .type_taxonomy import TYPE_TO_LEDGER


CLASS_MAP = TYPE_TO_LEDGER
EVENT_OPTIONS = {'independent_vehicle','duplicate','false_trigger','unknown'}


def resolve_links(events, decisions):
    """Resolve only structurally admissible links; this does not verify images."""
    links, issues = {}, defaultdict(list)
    for identity, decision in decisions.items():
        if decision.get('prediction') != 'duplicate':
            continue
        parent = decision.get('same_vehicle_event_id')
        if not parent:
            issues[identity].append('duplicate_has_no_identity_link')
        elif parent == identity:
            issues[identity].append('self_link')
        elif parent not in events:
            issues[identity].append('missing_parent')
        elif events[parent]['session'] != events[identity]['session']:
            issues[identity].append('cross_session_link')
        elif parent not in decision.get('candidate_events',{}).values():
            issues[identity].append('parent_not_in_visible_candidates')
        elif abs(events[parent]['session_time_s']-events[identity]['session_time_s']) > 3.001:
            issues[identity].append('parent_outside_evidence_window')
        else:
            links[identity] = parent
    canonical = {}
    for identity in events:
        chain, current, problem = [], identity, None
        while current in links:
            if current in chain:
                problem = 'cycle_in_identity_chain'
                break
            chain.append(current)
            current = links[current]
        if problem is None and chain:
            status = decisions.get(current,{}).get('prediction')
            if current in issues or status in ('duplicate','false_trigger','unknown'):
                problem = 'unresolved_or_invalid_parent'
        if problem:
            issues[identity].append(problem)
            canonical[identity] = identity
        else:
            canonical[identity] = current
    return canonical, dict(issues)


def load_run(run, store):
    config = json.loads((run/'config.json').read_text())
    if config['source_manifest_sha256'] != digest(store.data_dir/'source_events.json'):
        raise ValueError('Model run refers to another source ledger')
    if config['track_bank_sha256'] != store.track_bank_sha256:
        raise ValueError('Model run refers to another track bank')
    rows = [json.loads(line) for line in (run/'results.jsonl').read_text().splitlines()]
    ids = [r['case_id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids)-set(config['requested_case_ids']):
        raise ValueError('Duplicate or unexpected model results')
    decisions, errors = {}, []
    for line, row in enumerate(rows,1):
        identity, task = row['event_id'], row['task']
        if identity not in store.events or task not in ('vehicle_class','event_validity'):
            raise ValueError('Unknown source event or task')
        key = (identity,task)
        if key in decisions:
            raise ValueError('Multiple decisions for the same event/task; select one run')
        if row.get('error'):
            errors.append({'event_id':identity,'task':task,'error':row['error']})
            continue
        valid = CLASS_MAP if task == 'vehicle_class' else EVENT_OPTIONS
        if row.get('prediction') not in valid:
            raise ValueError('Unsupported model prediction')
        row = dict(row,result_line=line)
        decisions[key] = row
    return config,decisions,errors,sorted(set(config['requested_case_ids'])-set(ids))


def aggregate(rows, seconds, lanes):
    lane_counts = []
    for lane in lanes:
        local = [r for r in rows if r['lane'] == lane]
        counts = Counter(r['vehicle_class'] for r in local)
        lane_counts.append({'lane':lane,'vehicles':len(local),'classes':dict(counts),
                            'observed_seconds':seconds,'flow_veh_h_lane':len(local)*3600/seconds})
    if sum(r['vehicles'] for r in lane_counts) != len(rows):
        raise ValueError('Lane totals do not equal counted units')
    return {'vehicles':len(rows),'classes':dict(Counter(r['vehicle_class'] for r in rows)),
            'observed_seconds':seconds,'all_lanes_flow_veh_h':len(rows)*3600/seconds,
            'per_lane':lane_counts}


def export(run, store, geometry_file, output):
    config, decisions, errors, missing = load_run(run,store)
    baseline_file = store.data_dir/'baseline_events.json'
    baseline = json.loads(baseline_file.read_text())
    geometry = json.loads(geometry_file.read_text())
    if geometry['source_sha256'] != digest(store.data_dir/'source_events.json') or geometry['track_bank_sha256'] != store.track_bank_sha256:
        raise ValueError('Geometry audit is stale')
    speed_file = store.artifact_path('speeds', 'traffic_analysis/results/speeds.csv')
    speed_rows = read_csv(speed_file)
    speeds = {f"{r['session']}:{r['clip_id']}:{r['track_id']}":r for r in speed_rows}
    if len(speeds) != len(speed_rows) or set(speeds) != set(store.events) or set(baseline) != set(store.events):
        raise ValueError('Baseline, speed and source ledgers must match one-to-one')
    validity = {identity:r for (identity,task),r in decisions.items() if task == 'event_validity'}
    canonical, issues = resolve_links(store.events,validity)
    members = defaultdict(list)
    for identity, parent in canonical.items(): members[parent].append(identity)
    events, baseline_units, scenario_units = [],[],[]
    for identity, source in store.events.items():
        base, speed = baseline[identity], speeds[identity]
        if speed['lane'] != base['lane'] or abs(float(speed['clip_t_s'])-source['target_time_s']) > .001:
            raise ValueError('Speed record has stale geometry')
        parent = canonical[identity]
        state = validity.get(identity,{}).get('prediction','unreviewed')
        count = state != 'false_trigger' and parent == identity
        classification = decisions.get((identity,'vehicle_class'),{}).get('prediction')
        proposed_class = CLASS_MAP[classification] if classification else base['vehicle_class']
        unit = {'event_id':identity,'lane':base['lane'],'vehicle_class':base['vehicle_class'],
                'session':source['session'],'session_time_s':source['session_time_s']}
        baseline_units.append(unit)
        if count: scenario_units.append(dict(unit,vehicle_class=proposed_class))
        speed_value = float(speed['provisional_mph']) if speed['provisional_mph'] else None
        invalidation = []
        if parent != identity or len(members[identity]) > 1: invalidation.append('identity_merge_requires_revalidation')
        if state in ('false_trigger','unknown','duplicate'): invalidation.append('event_identity_unresolved_or_excluded')
        if issues.get(identity): invalidation.extend(issues[identity])
        suggestions = []
        for task in ('vehicle_class','event_validity'):
            r = decisions.get((identity,task))
            if r:
                suggestions.append({'task':task,'prediction':r['prediction'],
                    'decision_origin':r.get('decision_origin','model'),'supporting_pair_ids':r.get('supporting_pair_ids',[]),
                    'same_vehicle_event_id':r.get('same_vehicle_event_id'),'validated':False,
                    'result_line':r['result_line'],'model_calls':r.get('model_calls',0),
                    'tool_calls':r.get('tool_calls',0),'evidence':r.get('evidence',[])})
        events.append({'event_id':identity,'clip_id':source['clip_id'],'session':source['session'],
            'clip_time_s':source['target_time_s'],'session_time_s':source['session_time_s'],
            'target_xy':source['target_xy'],'video':source['video'],'video_sha256':source['video_sha256'],
            'baseline':dict(base,counted=True,provisional_mph=speed_value,speed_status=speed['eligibility_reason']),
            'suggestions':suggestions,'geometry_audit':geometry['events'][identity],
            'scenario':{'validated':False,'event_status':state,'canonical_event_id':parent,
                'counted':count,'vehicle_class':proposed_class,'lane':base['lane'],
                'session_time_s':source['session_time_s'],'identity_link_issues':issues.get(identity,[]),
                'provisional_mph':None if invalidation else speed_value,
                'speed_status':'|'.join(invalidation) if invalidation else speed['eligibility_reason']}})
    seconds = sum(store.session_durations.values())
    geo = json.loads((store.root/store.source['geometry_file']).read_text(encoding='utf-8-sig'))
    result = {'schema_version':'mdot-review-overlay-1','generated_utc':datetime.now(timezone.utc).isoformat(),
        'camera_id':store.source['camera_id'],'speed_unit':'mph','time_unit':'seconds',
        'validated_for_automatic_updates':False,
        'scenario_description':'Experimental model suggestions with structural checks only; not accepted traffic counts.',
        'model_run':{'path':str(run),'backend':config['backend'],'mode':config['mode'],
            'config_sha256':digest(run/'config.json'),'results_sha256':digest(run/'results.jsonl')},
        'sources':{'baseline_sha256':digest(baseline_file),'speed_sha256':digest(speed_file),
            'geometry_audit_sha256':digest(geometry_file),'source_manifest_sha256':config['source_manifest_sha256']},
        'review_coverage':{'requested_tasks':len(config['requested_case_ids']),'successful_tasks':len(decisions),
            'events_with_successful_review':len({identity for identity,task in decisions}),'errors':errors,'missing_case_ids':missing},
        'baseline_aggregates':aggregate(baseline_units,seconds,geo['lanes']),
        'scenario_aggregates':aggregate(scenario_units,seconds,geo['lanes']),
        'identity_link_issues':issues,'events':events}
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temporary.replace(output)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    p.add_argument('--geometry-audit',type=Path,default=Path('traffic_analysis/traffic_review_data/geometry_audit.json'))
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    result = export(a.run,SourceStore(a.data_dir),a.geometry_audit,a.output)
    print(json.dumps({k:result[k] for k in ('review_coverage','baseline_aggregates','scenario_aggregates','identity_link_issues')},indent=2))
