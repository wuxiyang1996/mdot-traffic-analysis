"""Compare frozen development conditions, actual tool use and retained baselines."""
import argparse
import csv
import json
from pathlib import Path

from .accounting_audit import audit
from .evaluate import evaluate
from .prepare import digest


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def generate(root,data):
    manifest_file=data/'benchmark_v1/inputs.json'
    manifest=json.loads(manifest_file.read_text())
    labels_file=data/'benchmark_v1/labels.json'
    labels=json.loads(labels_file.read_text())
    references=data/'historical_references.json'
    cases={c['case_id']:c for c in manifest['cases']}
    old_cases=json.loads((root.parent/'qwen_pilot/cases.json').read_text())
    old_by_source={(c['clip_id'],c['event_id'],c['task']):c for c in old_cases}
    table,paired,runs=[],[],{}
    for backend in ('gemma','jev','qwen'):
        legacy={r['case_id']:r for r in rows(root.parent/f'qwen_pilot/{backend}_results.jsonl')}
        baseline_file=root/f'{backend}_baseline_v2/results.jsonl'
        baseline={r['case_id']:r for r in rows(baseline_file)} if baseline_file.exists() else {}
        for mode in ('baseline','context','agent'):
            directory=root/f'{backend}_{mode}_v2'
            if not (directory/'results.jsonl').exists():
                table.append({'backend':backend,'mode':mode,'status':'not_started','requested':36,'completed':0})
                continue
            report=evaluate(directory,labels_file,references)
            config=json.loads((directory/'config.json').read_text())
            if config['manifest_sha256']!=digest(manifest_file):raise ValueError('Comparison input manifest changed')
            run_rows=rows(directory/'results.jsonl')
            complete=not report['missing'] and not report['errors']
            item={'backend':backend,'mode':mode,'status':'complete' if complete else 'incomplete',
                'requested':report['requested'],'completed':report['completed'],'errors':report['errors'],
                'type_correct':report['tasks']['vehicle_class']['correct'],'type_n':report['tasks']['vehicle_class']['requested'],
                'event_status_correct':report['tasks']['event_validity']['correct'],'event_n':report['tasks']['event_validity']['requested'],
                'duplicate_identity_correct':report['tasks']['event_validity']['duplicate_identity_correct'],
                'duplicate_identity_n':report['tasks']['event_validity']['duplicate_identity_n'],
                'independent_record_suppression_proposals':report['tasks']['event_validity']['mistaken_suppression'],
                'independent_controls':report['tasks']['event_validity']['independent_controls'],
                'logical_model_operations':report['model_calls'],'http_requests':report['http_requests'],
                'evidence_retrievals':report['tool_calls'],'median_latency_s':report['median_latency_s']}
            if complete and (directory/'dashboard_review.json').exists():
                accounting=audit(directory/'dashboard_review.json',references,directory/'known_reference_accounting.json')
                item.update(historical_units=accounting['scenario']['reference_units'],
                    historical_missed_unit_lower_bound=accounting['scenario']['missed_reference_units_lower_bound'],
                    historical_extra_anchor_lower_bound=accounting['scenario']['extra_anchors_lower_bound'],
                    known_false_merge_components=len(accounting['scenario']['false_merge_components']),
                    anchors_without_historical_reference=len(accounting['scenario']['anchors_without_historical_reference']))
            changes={'vs_direct':{'gains':[],'regressions':[]},'vs_legacy_short_prompt':{'gains':[],'regressions':[]},
                'changed_agent_decisions_without_retrieval':[],'tool_cases':[]}
            for r in run_rows:
                key=r['case_id'];case=cases[key];reference=labels[key]['reference_label']
                _,clip,track=case['event_id'].split(':')
                old=old_by_source.get((clip,track,'trigger' if case['task']=='event_validity' else 'vehicle_class'))
                if old and (old['image_sha256']!=case['image_sha256'] or old['reference_label']!=reference):
                    raise ValueError('Legacy comparison must use the same images and reference')
                prior=legacy[old['case_id']] if old else {}
                direct=baseline.get(key,{})
                correct='error' not in r and r.get('prediction')==reference
                for name,comparison in [('vs_direct',direct),('vs_legacy_short_prompt',prior)]:
                    if not comparison:continue
                    prior_correct='error' not in comparison and comparison.get('prediction')==reference
                    if correct and not prior_correct:changes[name]['gains'].append(key)
                    if prior_correct and not correct:changes[name]['regressions'].append(key)
                if r.get('tool_calls'):changes['tool_cases'].append(key)
                if mode=='agent' and not r.get('tool_calls') and direct and r.get('prediction')!=direct.get('prediction'):
                    changes['changed_agent_decisions_without_retrieval'].append(key)
                paired.append({'backend':backend,'mode':mode,'case_id':key,'task':case['task'],'reference':reference,
                    'prediction':r.get('prediction'),'correct':correct,'direct_prediction':direct.get('prediction'),
                    'legacy_prediction':prior.get('prediction'),'same_vehicle_event_id':r.get('same_vehicle_event_id'),
                    'tool_calls':r.get('tool_calls',0),'model_calls':r.get('model_calls',0),'latency_s':r['latency_s'],
                    'image_manifest':str(manifest_file),'error':r.get('error')})
            runs[directory.name]={'summary':report,'paired_changes':changes,
                'results_sha256':digest(directory/'results.jsonl'),'config_sha256':digest(directory/'config.json')}
            table.append(item)
    result={'scope':'36 historical development tasks; not the original Astra 32 or independent validation.',
        'complete':all(r['status']=='complete' for r in table),
        'interpretation':['Event-status agreement, physical-unit identity and count errors are different metrics.',
            'An independent-record suppression proposal may only change the representative of the same vehicle.',
            'Historical accounting errors are optimistic lower bounds on reviewed units; unreviewed anchors remain unresolved.',
            'A changed decision without actual evidence retrieval is not evidence of a video-tool benefit.',
            'The retained short-prompt baseline must also be considered; new prompts can regress.'],
        'table':table,'runs':runs,'original_astra_32_evaluated':False,'independent_validation_complete':False,
        'report_code_sha256':digest(Path(__file__)),'evaluator_sha256':digest(Path(__file__).with_name('evaluate.py'))}
    (root/'report_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,records in [('comparison_v2.csv',table),('paired_decisions_v2.csv',paired)]:
        fields=list(dict.fromkeys(k for row in records for k in row))
        with (root/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('traffic_analysis/traffic_review_runs'))
    p.add_argument('--data',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    a=p.parse_args();r=generate(a.runs,a.data)
    print(json.dumps({'complete':r['complete'],'conditions':[{'backend':x['backend'],'mode':x['mode'],'completed':x['completed']} for x in r['table']]},indent=2))
