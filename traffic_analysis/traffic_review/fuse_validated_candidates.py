"""Assemble model types and verified Gemma pairs; label post-hoc backend selection."""
import argparse
import json
from pathlib import Path

from .evidence import SourceStore
from .export import export
from .prepare import digest
from .type_taxonomy import LEGACY_LABELS


def fuse(type_run,pair_run,pair_ledger,output,selection_file=None,data_dir=Path('traffic_analysis/traffic_review_data')):
    store=SourceStore(data_dir)
    type_config=json.loads((type_run/'config.json').read_text())
    pair_config=json.loads((pair_ledger/'config.json').read_text())
    if type_config['backend'] not in ('qwen','gemma','jev'):
        raise ValueError('Unsupported type backend')
    source_pair_config=json.loads((pair_run/'config.json').read_text())
    if selection_file is not None:
        selection=json.loads(selection_file.read_text())
        if (selection['candidate_input_sha256']!=type_config['manifest_sha256'] or
            selection['pair_input_sha256']!=source_pair_config['manifest_sha256'] or
            selection['selected_type_backend']!=type_config['backend']):
            raise ValueError('Frozen confirmation policy does not match these candidate runs')
    if source_pair_config['backend']!='gemma' or pair_config['pair_results_sha256']!=digest(pair_run/'results.jsonl'):
        raise ValueError('Pair ledger and source Gemma decisions must agree')
    if any(c['source_manifest_sha256']!=digest(store.data_dir/'source_events.json') or
           c['track_bank_sha256']!=store.track_bank_sha256 for c in (type_config,pair_config)):
        raise ValueError('Cannot fuse results from different source evidence')
    typed=[json.loads(line) for line in (type_run/'results.jsonl').read_text().splitlines()]
    if len(typed)!=len(type_config['requested_case_ids']) or any(r.get('error') for r in typed):
        raise ValueError('Require the complete, error-free frozen type comparison')
    typed=[r for r in typed if r['task']=='vehicle_class']
    identity=[json.loads(line) for line in (pair_ledger/'results.jsonl').read_text().splitlines()]
    rows=typed+identity
    config={'dataset_id':type_config['dataset_id'],'benchmark_kind':type_config.get('benchmark_kind','operational_unvalidated'),
        'backend':type_config['backend']+'_type_gemma_verified_pairs','mode':'combined_policy',
        'policy_selection':'predeclared_qwen_type' if type_config['backend']=='qwen' else 'posthoc_type_backend_selection_on_this_comparison',
        'source_manifest_sha256':type_config['source_manifest_sha256'],
        'track_bank_sha256':type_config['track_bank_sha256'],
        'type_labels':type_config.get('type_labels',list(LEGACY_LABELS)),
        'requested_case_ids':[r['case_id'] for r in rows],
        'source_runs':{str(run):digest(run/'results.jsonl') for run in (type_run,pair_run,pair_ledger)},
        'fusion_code_sha256':digest(Path(__file__))}
    if selection_file is not None:
        config.update(policy_selection='predeclared_confirmation_on_new_clips',
                      frozen_selection_sha256=digest(selection_file))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:
        raise ValueError('Preserve the prior fused output')
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (output/'source').mkdir(exist_ok=True)
    (output/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    (output/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    payload=export(output,store,store.data_dir/'geometry_audit.json',output/'dashboard_review.json')
    pair_payload=json.loads((pair_ledger/'dashboard_review.json').read_text())
    pair_rows=[json.loads(line) for line in (pair_run/'results.jsonl').read_text().splitlines()]
    payload['pair_review']=pair_payload['pair_review']
    payload['selected_policy_resource_usage']={
        'type_model_operations':sum(r['model_calls'] for r in typed),
        'pair_model_operations':sum(r['model_calls'] for r in pair_rows),
        'http_requests':sum(r['http_requests'] for r in typed+pair_rows),
        'note':'Measured operations selected from the frozen comparison runs. Other comparison operations are reported separately. This assembly performs no new inference.'}
    members={e['event_id']:e['scenario'] for e in pair_payload['events']}
    for event in payload['events']:
        for field in ('class_identity_binding','crossing_time_status'):
            if field in members[event['event_id']]:event['scenario'][field]=members[event['event_id']][field]
    (output/'dashboard_review.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    return payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    base=Path('traffic_analysis/traffic_review_runs')
    p.add_argument('--type-run',type=Path,default=base/'astra_holdout_qwen_v1')
    p.add_argument('--pair-run',type=Path,default=base/'astra_holdout_verified_pairs_v1')
    p.add_argument('--pair-ledger',type=Path,default=base/'astra_holdout_pair_accounting_v1')
    p.add_argument('--output',type=Path,default=base/'astra_holdout_combined_v1')
    p.add_argument('--selection-file',type=Path)
    p.add_argument('--data-dir',type=Path,default=Path('traffic_analysis/traffic_review_data'))
    a=p.parse_args();r=fuse(a.type_run,a.pair_run,a.pair_ledger,a.output,a.selection_file,a.data_dir)
    print(json.dumps(r['selected_policy_resource_usage'],indent=2))
