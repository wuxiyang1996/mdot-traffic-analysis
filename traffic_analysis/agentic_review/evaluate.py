"""Score completed outputs after inference. This module never supplies labels to a model."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def evaluate(run_dir, labels_path):
    config = json.loads((run_dir/'config.json').read_text())
    labels = json.loads(labels_path.read_text())
    records = [json.loads(x) for x in (run_dir/'results.jsonl').read_text().splitlines()]
    if len({r['case_id'] for r in records}) != len(records):
        raise ValueError('Duplicate predictions')
    by_id = {r['case_id']: r for r in records}
    requested = config['requested_case_ids']
    if len(set(requested)) != len(requested) or set(by_id) - set(requested):
        raise ValueError('Requested IDs must be unique and every result must belong to this run')
    if any(x not in labels for x in requested):
        raise ValueError('Reference labels missing for requested cases')
    if any(labels[x]['reference_label'] not in ('passenger_car','truck','unknown') for x in requested):
        raise ValueError('Reference labels must use the three canonical classes')
    groups = {}
    total_correct, astra_correct, paired = 0, 0, []
    for label in ['passenger_car', 'truck', 'unknown']:
        ids = [x for x in requested if labels[x]['reference_label'] == label]
        if not ids:
            continue
        correct = sum(x in by_id and 'error' not in by_id[x] and by_id[x]['prediction']==label for x in ids)
        total_correct += correct
        groups[label] = {'n':len(ids), 'correct':correct,
                         'predictions':dict(Counter('ERROR' if 'error' in by_id.get(x,{}) else
                                                   by_id.get(x, {}).get('prediction','MISSING') for x in ids))}
    for x in requested:
        if 'astra_prediction' in labels[x]:
            target = labels[x]['reference_label']
            ours = x in by_id and 'error' not in by_id[x] and by_id[x]['prediction']==target
            astra = labels[x]['astra_prediction']==target
            astra_correct += astra
            paired.append({'case_id':x,'ours_correct':ours,'astra_correct':astra})
    ok = [r for r in records if 'error' not in r]
    errors = sum('error' in r for r in records)
    usage = [c.get('response',{}).get('usage') or {} for r in records for c in r.get('calls',[])]
    complete = len(by_id)==len(requested) and not errors
    report = {'dataset_id':config['dataset_id'], 'benchmark_kind':config['benchmark_kind'],
              'mode':config['mode'], 'policy_sha256':config['policy_sha256'],
              'requested':len(requested),'completed':len(records),'errors':errors,
              'missing':[x for x in requested if x not in by_id], 'correct':total_correct,
              'reference_agreement':total_correct/len(requested) if requested else None,
              'groups':groups,'model_calls':sum(r.get('model_calls',len(r.get('calls',[]))) for r in records),
              'tool_calls':sum(r.get('tool_calls',0) for r in records),
              'token_usage':{key:sum(x.get(key,0) or 0 for x in usage)
                             for key in ['prompt_tokens','completion_tokens','total_tokens']},
              'median_latency_s':statistics.median(r['latency_s'] for r in ok) if ok else None,
              'astra_comparison':{'available':len(paired)==len(requested) and bool(requested),
                                  'paired_cases':len(paired),'astra_correct':astra_correct,
                                  'ours_only_correct':sum(p['ours_correct'] and not p['astra_correct'] for p in paired),
                                  'astra_only_correct':sum(p['astra_correct'] and not p['ours_correct'] for p in paired),
                                  'paired':paired},
              'target_26_of_32':{'verified':False,'reason':'Requires the ORIGINAL Astra benchmark, 32 completed cases and paired Astra predictions.'}}
    original_counts = {k:v['n'] for k,v in groups.items()} == {'passenger_car':12,'truck':12,'unknown':8}
    if config['benchmark_kind']=='original_astra_32' and original_counts and complete and len(paired)==32:
        report['target_26_of_32']={'verified':True,'met':total_correct>=26,
                                  'matches_or_exceeds_paired_astra':total_correct>=astra_correct,
                                  'matches_reported_astra_group_floors':groups['passenger_car']['correct']==12
                                      and groups['truck']['correct']==12 and groups['unknown']['correct']>=2,
                                  'scope':'Historical-review agreement, not an independent human-ground-truth accuracy claim.'}
    (run_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.run,args.labels),indent=2))
