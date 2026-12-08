"""Score task outputs, exact duplicate identity, and mistaken suppression offline."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def canonical(identity,references):
    seen=set()
    while references.get(identity,{}).get('event_status')=='duplicate':
        if identity in seen:
            raise ValueError('Cycle in reference identity links')
        seen.add(identity);identity=references[identity]['same_vehicle_event_id']
    return identity


def evaluate(run,labels_file,references_file):
    config=json.loads((run/'config.json').read_text())
    labels=json.loads(labels_file.read_text())
    references=json.loads(references_file.read_text())
    records=[json.loads(line) for line in (run/'results.jsonl').read_text().splitlines()]
    requested=config['requested_case_ids']
    by_id={r['case_id']:r for r in records}
    if len(by_id)!=len(records) or set(by_id)-set(requested) or set(requested)-set(labels):
        raise ValueError('Result/reference identity mismatch')
    proposed={r['event_id']:r['same_vehicle_event_id'] for r in records
              if r.get('task')=='event_validity' and r.get('prediction')=='duplicate' and r.get('same_vehicle_event_id')}
    cyclic=set()
    unresolvable=set()
    for start in proposed:
        chain=[];current=start
        while current in proposed:
            if current in chain:
                cyclic.update(chain[chain.index(current):]);unresolvable.update(chain);break
            chain.append(current);current=proposed[current]
    tasks={}
    for task in ('vehicle_class','event_validity'):
        ids=[key for key in requested if labels[key]['task']==task]
        if not ids:continue
        good={key:by_id[key] for key in ids if key in by_id and 'error' not in by_id[key]}
        groups={}
        for label in sorted({labels[key]['reference_label'] for key in ids}):
            subset=[key for key in ids if labels[key]['reference_label']==label]
            groups[label]={'n':len(subset),'correct':sum(key in good and good[key]['prediction']==label for key in subset),
                           'predictions':dict(Counter(good.get(key,{}).get('prediction','MISSING_OR_ERROR') for key in subset))}
        tasks[task]={'requested':len(ids),'completed':len(good),
                     'correct':sum(v['correct'] for v in groups.values()),'groups':groups}
        if task=='event_validity':
            duplicates=[key for key in ids if labels[key]['reference_label']=='duplicate']
            linked_correct=[]
            for key in duplicates:
                parent=good.get(key,{}).get('same_vehicle_event_id')
                identity=labels[key]['event_id']
                if (parent and parent!=identity and identity not in unresolvable
                        and parent.split(':')[0]==identity.split(':')[0]
                        and good[key]['prediction']=='duplicate'
                        and canonical(parent,references)==labels[key]['reference_canonical_id']):
                    linked_correct.append(key)
            independent=[key for key in ids if labels[key]['reference_label']=='independent_vehicle']
            suppressed=[key for key in independent if good.get(key,{}).get('prediction') in ('duplicate','false_trigger')]
            tasks[task].update(duplicate_identity_correct=len(linked_correct),duplicate_identity_n=len(duplicates),
                               duplicate_identity_correct_case_ids=linked_correct,
                               independent_controls=len(independent),mistaken_suppression=len(suppressed),
                               mistaken_suppression_case_ids=suppressed)
    usages=[]
    for r in records:
        for call in r.get('calls',[]):
            response=call.get('response',{})
            usages.append(response.get('usage') or {})
    report={'dataset_id':config['dataset_id'],'benchmark_kind':config['benchmark_kind'],
            'backend':config['backend'],'mode':config['mode'],'requested':len(requested),'completed':len(records),
            'errors':sum('error' in r for r in records),'missing':[x for x in requested if x not in by_id],
            'cyclic_proposed_duplicate_events':sorted(cyclic),
            'unresolvable_proposed_duplicate_events':sorted(unresolvable),
            'tasks':tasks,'model_calls':sum(r.get('model_calls',0) for r in records),
            'http_requests':sum(r['http_requests'] for r in records) if records and all('http_requests' in r for r in records) else None,
            'http_request_coverage_note':'Actual attempts including retries when instrumented; null means the original client did not record retries.',
            'tool_calls':sum(r.get('tool_calls',0) for r in records),
            'tool_actions':dict(Counter(t['action'] for r in records for t in r.get('tool_trace',[]))),
            'median_latency_s':statistics.median(r['latency_s'] for r in records) if records else None,
            'token_usage':{key:sum(u.get(key,0) or 0 for u in usages) for key in ('prompt_tokens','completion_tokens','total_tokens')},
            'astra_26_of_32_verified':False,
            'validation_scope':'Historical development references; no independent validation or automatic count changes.'}
    (run/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--labels',type=Path,default=Path('traffic_analysis/traffic_review_data/benchmark_v1/labels.json'))
    p.add_argument('--references',type=Path,default=Path('traffic_analysis/traffic_review_data/historical_references.json'))
    a=p.parse_args();print(json.dumps(evaluate(a.run,a.labels,a.references),indent=2))
