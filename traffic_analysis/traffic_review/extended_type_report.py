"""Audit expanded-class development without rewriting the three-class benchmark."""
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from .astra_identity_evaluate import evaluate, task_scores
from .fuse_validated_candidates import fuse
from .prepare import digest
from .type_taxonomy import EXTENDED_OPTIONS, reference_label
from .component_overlay import build as build_component_overlay


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(run, evidence):
    config = read(run / 'config.json'); raw = rows(run / 'results.jsonl')
    expected = set(config['requested_case_ids'])
    if len(raw) != len(expected) or {r['case_id'] for r in raw} != expected:
        raise ValueError('Incomplete run; do not score a selected prefix')
    for path, sha in config['code_sha256'].items():
        assert digest(run / 'source' / path) == sha
    for row in raw:
        assert row['http_requests'] == len(row['http_attempts'])
        for image in row.get('evidence', []):
            path = image['path']
            if path not in evidence: evidence[path] = digest(Path(path))
            assert evidence[path] == image['sha256']
    journal = rows(run / 'http_journal.jsonl')
    starts = [r['attempt_id'] for r in journal if r['event'] == 'started']
    finishes = [r['attempt_id'] for r in journal if r['event'] == 'finished']
    saved = [a['attempt_id'] for r in raw for a in r['http_attempts']]
    assert len(starts) == len(finishes) == len(saved) == len(set(saved))
    assert set(starts) == set(finishes) == set(saved)
    latency = sorted(r['latency_s'] for r in raw)
    return {'records': len(raw), 'http_requests': len(starts),
            'case_errors': sum(bool(r.get('error')) for r in raw),
            'unfinished_or_unbound_attempts': 0, 'tool_calls': sum(r['tool_calls'] for r in raw),
            'median_latency_s': statistics.median(latency),
            'p95_latency_s': latency[math.ceil(.95 * len(latency)) - 1],
            'results_sha256': digest(run / 'results.jsonl')}


def main():
    root = Path('traffic_analysis'); runs = root / 'traffic_review_runs'
    package = root / 'traffic_review_data/astra_live_v3'
    source_data = root / 'traffic_review_data/live_holdout_v3/review'
    direct = {r['case_id']: r for r in rows(runs / 'live_direct_gemma_v3/results.jsonl')}
    evidence = {}; experiments = {}; missing = []
    names = ['gemma_extended_types_live_development_v1', 'gemma_region_types_live_development_v1',
             'qwen_extended_types_live_development_v1', 'jev_extended_types_live_development_v1']
    for name in names:
        run = runs / name
        if not (run / 'results.jsonl').exists(): missing.append(name); continue
        resources = audit(run, evidence)
        score = task_scores(package, run, run / 'astra_task_evaluation.json')
        eligible = [r for r in score['details'] if r['eligible']]
        baseline = sum(direct[r['case_id']]['prediction'] == r['reference'] for r in eligible)
        changed = [dict(case_id=r['case_id'], reference=r['reference'],
                        previous=direct[r['case_id']]['prediction'], prediction=r['prediction'])
                   for r in eligible if direct[r['case_id']]['prediction'] != r['prediction']]
        output = runs / (name + '_combined_v2')
        if not (output / 'dashboard_review.json').exists():
            fuse(run, runs / 'live_verified_pairs_v3', runs / 'live_pair_accounting_v3', output, data_dir=source_data)
        config = read(output / 'config.json')
        assert config['benchmark_kind']=='development_reuse'
        for source, sha in config['source_runs'].items(): assert digest(Path(source) / 'results.jsonl') == sha
        assert read(output / 'dashboard_review.json')['validated_for_automatic_updates'] is False
        identity = evaluate(package, output / 'dashboard_review.json', output / 'astra_identity_evaluation.json')
        experiments[name] = {'resources': resources, 'type_scores': score['tasks']['vehicle_class'],
                            'original_direct_gemma_on_same_expanded_reference_denominator': baseline,
                            'changes_from_original_direct_gemma': changed,
                            'unique_unit_scenario': identity['conditions']['scenario'],
                            'overlay_sha256': digest(output / 'dashboard_review.json')}
    control_dir=root/'traffic_review_data/extended_types_v1/special_controls'
    control_reference=read(control_dir/'astra_reference.json')
    assert control_reference['source_packet_sha256']==digest(control_dir/'review_packet.json')
    assert control_reference['candidate_outputs_seen'] is False and control_reference['historical_labels_seen'] is False
    controls={}
    for backend in ('gemma','qwen','jev'):
        run=runs/(backend+'_special_type_control_v1')
        if not (run/'results.jsonl').exists():continue
        resources=audit(run,evidence);raw={r['case_id']:r for r in rows(run/'results.jsonl')}
        details=[]
        for ref in control_reference['items']:
            row=raw[ref['case_id']];target=reference_label(ref['vehicle_class'],EXTENDED_OPTIONS)
            details.append({'case_id':ref['case_id'],'reference':target,'prediction':row['prediction'],
                            'correct':not row.get('error') and row['prediction']==target})
        controls[backend]={'resources':resources,'details':details,
                           'correct':sum(r['correct'] for r in details),'n':len(details)}
    archive={}
    for backend in ('gemma','qwen','jev'):
        run=runs/(backend+'_extended_types_astra_development_v1')
        if not (run/'results.jsonl').exists():continue
        resources=audit(run,evidence)
        score=task_scores(root/'traffic_review_data/astra_validation_v1',run,run/'astra_task_evaluation.json')
        archive[backend]={'resources':resources,'type_scores':score['tasks']['vehicle_class'],
                          'scope':'Reused first Astra sample, including its reference-unknown types; development regression only.'}
    component_results={};render_probes={}
    for version in (1,2):
        run=runs/f'gemma_component_types_live_development_v{version}'
        if (run/'results.jsonl').exists():render_probes[str(version)]=audit(run,evidence)
    for backend in ('gemma','qwen','jev'):
        run=runs/f'{backend}_component_types_live_development_v3'
        if not (run/'results.jsonl').exists():continue
        resources=audit(run,evidence)
        score=task_scores(package,run,run/'astra_task_evaluation.json')
        output=runs/f'gemma_event_{backend}_whole_unit_live_development_v2'
        overlay=build_component_overlay(runs/'live_direct_gemma_v3',run,runs/'live_verified_pairs_v3',
                    runs/'live_pair_accounting_v3',source_data,output)
        identity=evaluate(package,output/'dashboard_review.json',output/'astra_identity_evaluation.json')
        previous=read(runs/'live_direct_combined_v3/dashboard_review.json')
        assert {e['event_id']:e['scenario']['counted'] for e in overlay['events']}=={
            e['event_id']:e['scenario']['counted'] for e in previous['events']}
        for event in overlay['events']:
            if event['scenario'].get('class_identity_binding'):
                assert event['scenario']['provisional_mph'] is None
        component_results[backend]={'resources':resources,'type_scores':score['tasks']['vehicle_class'],
            'unique_unit_scenario':identity['conditions']['scenario'],
            'selected_pipeline_usage':overlay['selected_policy_resource_usage'],
            'count_and_speed_invalidation_preserved':True,'overlay_sha256':digest(output/'dashboard_review.json')}
    component_regression={}
    samples=[('astra','astra_validation_v1','astra_holdout_gemma_v1','astra_holdout_verified_pairs_v1',
              'astra_holdout_pair_accounting_v1','astra_posthoc_selected_gemma_v1'),
             ('confirmation','astra_confirmation_v2','astra_confirmation_gemma_v2','astra_confirmation_pairs_v2',
              'astra_confirmation_pair_accounting_v2','astra_confirmation_combined_v2')]
    for sample,reference_package,base,pair_run,pair_ledger,prior_overlay in samples:
        for backend in ('qwen','jev'):
            run=runs/f'{backend}_component_types_{sample}_development_v3'
            if not (run/'results.jsonl').exists():continue
            resources=audit(run,evidence);pkg=root/'traffic_review_data'/reference_package
            score=task_scores(pkg,run,run/'astra_task_evaluation.json')
            output=runs/f'gemma_event_{backend}_whole_unit_{sample}_development_v2'
            overlay=build_component_overlay(runs/base,run,runs/pair_run,runs/pair_ledger,
                                            root/'traffic_review_data',output)
            identity=evaluate(pkg,output/'dashboard_review.json',output/'astra_identity_evaluation.json')
            previous=read(runs/prior_overlay/'dashboard_review.json')
            assert {e['event_id']:e['scenario']['counted'] for e in overlay['events']}=={
                    e['event_id']:e['scenario']['counted'] for e in previous['events']}
            component_regression[sample+'_'+backend]={'resources':resources,'type_scores':score['tasks']['vehicle_class'],
                'unique_unit_scenario':identity['conditions']['scenario'],'count_policy_unchanged':True,
                'overlay_sha256':digest(output/'dashboard_review.json')}
    prior = read(runs / 'live_report_v3.json')
    for name, key in [('live_combined_v3', 'overlay_sha256'), ('live_direct_combined_v3', 'direct_overlay_sha256')]:
        assert digest(runs / name / 'dashboard_review.json') == prior[key]
    result = {'audited_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Development reuse of the already evaluated new-acquisition sample; no new held-out result.',
        'reference_kind': 'astra_model_reference_not_human_gold', 'experiments': experiments,
        'pending_or_not_run_comparisons': missing, 'candidate_evidence_files_verified': len(evidence),
        'new_http_requests': sum(r['resources']['http_requests'] for r in experiments.values())+
                             sum(r['resources']['http_requests'] for r in controls.values())+
                             sum(r['resources']['http_requests'] for r in archive.values())+
                             sum(r['resources']['http_requests'] for r in component_results.values())+
                             sum(r['resources']['http_requests'] for r in component_regression.values())+
                             sum(r['http_requests'] for r in render_probes.values()),
        'reused_archive_regression':archive,
        'whole_unit_type_review':component_results,'retained_rendering_probes':render_probes,
        'whole_unit_reused_sample_regression':component_regression,
        'rendering_probe_note':'V1 overlapped text rows. V2 kept rows separate but inherited the root target-time caption on other anchors. V3 writes each event own identity/time directly. Earlier artifacts remain, and their four requests are included only in usage.',
        'supplementary_source_selected_control':{'reference_sha256':digest(control_dir/'astra_reference.json'),
            'scope':'One original automatically special-class record, independently reviewed by Astra before candidate answers were shown. Not a random sample.',
            'results':controls,'astra_review_tasks':1},
        'original_three_class_reports_unchanged': True, 'original_dashboards_unchanged': True,
        'denominator_note': 'The original 17-event task excludes two bus records. Expanded-schema runs score both and have 19 eligible records; one unresolved identity remains unscored. The bus records refer to one physical bus.',
        'assembly_metadata_note':'The first two development overlays used the old generic held-out metadata value. They remain preserved; the reported v2 overlays inherit the explicit development-reuse scope from their source runs.',
        'unknown_reference_cases_in_this_sample': 0, 'motorcycle_reference_cases_in_this_sample': 0,
        'gemma_region_policy_adopted': False, 'runtime_policy_changed': False,
        'original_astra_32_evaluated': False, 'absolute_speed_validated': False,
        'audit_code_sha256': digest(Path(__file__))}
    (runs / 'extended_type_report_v1.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'new_http_requests': result['new_http_requests'], 'pending_or_not_run': missing,
        'scores': {name: e['type_scores'] for name, e in experiments.items()}}, indent=2))


if __name__ == '__main__': main()
