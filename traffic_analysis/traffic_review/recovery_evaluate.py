"""Score recovery proposals by source signal and identity, without editing counts."""
import json
import statistics
from collections import Counter
from pathlib import Path

from .astra_identity_evaluate import references as original_references
from .detector_support import body_support
from .prepare import digest
from .recovery_review import LABELS


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def latency(rows, field='latency_s'):
    values=sorted(r[field] for r in rows)
    return {'n':len(values),'median_s':statistics.median(values),
            'p95_s':values[min(len(values)-1, int(.95*len(values)))],
            'sum_s':sum(values),'scope':'per candidate wall time; includes evidence and all conditional calls'}


def signal_metrics(predictions,refs,ids):
    groups={label:{'n':0,'correct':0,'predictions':Counter()} for label in LABELS}
    for key in ids:
        group=groups[refs[key]['label']];pred=predictions.get(key,'MISSING_OR_ERROR')
        group['n']+=1;group['correct']+=pred==refs[key]['label'];group['predictions'][pred]+=1
    positives=[key for key in ids if predictions.get(key)=='front_crossing']
    true=[key for key in positives if refs[key]['label']=='front_crossing']
    return {'n':len(ids),'correct':sum(g['correct'] for g in groups.values()),'groups':groups,
            'front_predictions':len(positives),'true_front_predictions':len(true),
            'reference_fronts':groups['front_crossing']['n'],
            'front_precision':len(true)/len(positives) if positives else None,
            'front_recall':len(true)/groups['front_crossing']['n'] if groups['front_crossing']['n'] else None,
            'reflection_false_fronts':sum(refs[k]['label']=='reflection_or_background' for k in positives),
            'later_part_false_fronts':sum(refs[k]['label']=='later_vehicle_part' for k in positives),
            'unknown_predictions':sum(predictions.get(k)=='unknown' for k in ids)}


def evaluate(root):
    data=root/'traffic_review_data';runs=root/'traffic_review_runs'
    packet_dir=data/'recovery_packets_v1';manifest=json.loads((packet_dir/'inputs.json').read_text())
    cases={c['candidate_id']:c for c in manifest['cases']};refs={};images={};receipts={}
    _,_,units,_,associations,_,_=original_references(data/'astra_validation_v1')
    represented={a['unit_reference_id'] for a in associations.values() if a.get('unit_reference_id')}
    for clip in ('005','010','020'):
        packet_path=packet_dir/clip/'review_packet.json';reference_path=packet_dir/clip/'astra_candidate_reference.json'
        packet=json.loads(packet_path.read_text());reference=json.loads(reference_path.read_text())
        assert reference['source_packet_sha256']==digest(packet_path)
        assert reference['candidate_model_outputs_seen'] is False and reference['previous_candidate_labels_seen'] is False
        assert {r['candidate_id'] for r in reference['references']}=={c['candidate_id'] for c in packet['cases']}
        assert len(reference['references'])==len(packet['cases'])
        receipts[clip]={'packet_sha256':digest(packet_path),'reference_sha256':digest(reference_path)}
        for ref in reference['references']:
            key=ref['candidate_id'];case=cases[key];frame_ids={f['id'] for f in case['frames']}
            assert ref['label'] in LABELS and set(ref['evidence_frame_ids'])<=frame_ids and len(set(ref['evidence_frame_ids']))>=2
            assert ref['front_frame_id'] in frame_ids|{'none'}
            assert ref['unit_reference_id'] is None or ref['unit_reference_id'] in units
            refs[key]=ref
        for case in packet['cases']:
            for image in case['frames']+[{'path':case['contact_sheet'],'sha256':case['contact_sheet_sha256']}]:
                if image['path'] not in images:images[image['path']]=digest(Path(image['path']))
                assert images[image['path']]==image['sha256']
    assert set(refs)==set(cases)
    run=runs/'recovery_gemma_verified_frames_v1';raw=read_rows(run/'results.jsonl');config=json.loads((run/'config.json').read_text())
    assert len(raw)==len({r['candidate_id'] for r in raw})==len(cases)
    assert {r['candidate_id'] for r in raw}==set(cases) and not any(r.get('error') for r in raw)
    for path,expected in config['code_sha256'].items():assert digest(run/'source'/path)==expected
    journal=read_rows(run/'http_journal.jsonl')
    starts={r['attempt_id'] for r in journal if r['event']=='started'}
    finishes={r['attempt_id'] for r in journal if r['event']=='finished'}
    assert starts==finishes and len(starts)==sum(r['http_requests'] for r in raw)
    variants=json.loads((data/'recovery_development_v1/variants.json').read_text())
    extras={p['candidate_id'] for p in variants['variants']['relax_dark'] if not p['reproduces_local_original_peak']}
    conditions={}
    for name,field in [('initial_four_frames','direct_prediction'),('conditional_native_frames','prediction')]:
        pred={r['candidate_id']:r[field] for r in raw}
        conditions[name]={'all_candidates':signal_metrics(pred,refs,list(cases)),
                          'additional_candidates':signal_metrics(pred,refs,sorted(extras)),
                          'control_candidates':signal_metrics(pred,refs,sorted(set(cases)-extras))}
        novel={refs[k]['unit_reference_id'] for k in extras if pred[k]=='front_crossing' and refs[k]['label']=='front_crossing'
               and refs[k]['unit_reference_id'] is not None and refs[k]['unit_reference_id'] not in represented}
        conditions[name]['reference_only_novel_front_units']=sorted(novel)
    detector_dir=runs/'recovery_body_detector_v1';detector=None
    if (detector_dir/'environment.json').exists():
        detections=read_rows(detector_dir/'results.jsonl');detector_config=json.loads((detector_dir/'config.json').read_text())
        environment=json.loads((detector_dir/'environment.json').read_text())
        assert environment['results_sha256']==digest(detector_dir/'results.jsonl')
        assert len(detections)==len(cases) and {r['candidate_id'] for r in detections}==set(cases)
        assert detector_config['manifest_sha256']==digest(packet_dir/'inputs.json')
        for name,expected in detector_config['code_sha256'].items():assert digest(detector_dir/'source'/name)==expected
        for row in detections:
            case=cases[row['candidate_id']];expected_frames={f['id']:f for f in case['frames']}
            assert row['new_vehicle_count_authorized'] is False
            assert row['local_image_inferences']==2*len(expected_frames)
            for condition in ('full960','roi960'):
                result=row['conditions'][condition]
                assert len(result['frames'])==len(expected_frames)
                assert {f['id'] for f in result['frames']}==set(expected_frames)
                for frame in result['frames']:
                    expected=expected_frames[frame['id']]
                    assert frame['source_id']==expected['source_id']
                    assert abs(frame['session_time_s']-expected['session_time_s'])<.000001
                for name,value in body_support(result['frames'],case['session_time_s']).items():assert result[name]==value
        detector={'config':detector_config,'environment':environment,'conditions':{},
                  'latency':latency(detections),'local_image_inferences':sum(r['local_image_inferences'] for r in detections)}
        detector['latency']['scope']='Per candidate: source decoding and both detector conditions, excluding environment/model startup; not deployment throughput.'
        by_id={r['candidate_id']:r for r in detections}
        for condition in ('full960','roi960'):
            supported={k for k in cases if by_id[k]['conditions'][condition]['body_supported']}
            truth_body={k for k in cases if refs[k]['label'] in ('front_crossing','later_vehicle_part')}
            predictions={r['candidate_id']:r['prediction'] if r['prediction']!='front_crossing' or r['candidate_id'] in supported else 'unknown' for r in raw}
            metrics=signal_metrics(predictions,refs,list(cases))
            metrics['reference_only_novel_front_units']=sorted({refs[k]['unit_reference_id'] for k in extras
                if predictions[k]=='front_crossing' and refs[k]['label']=='front_crossing' and refs[k]['unit_reference_id'] not in represented})
            detector['conditions'][condition]={'body_supported':len(supported),'supported_reference_body_signals':len(supported&truth_body),
                'reference_body_signals':len(truth_body),'supported_reflections':len(supported-truth_body),
                'verified_front_policy_with_detector_veto':metrics,
                'additional_candidates_after_veto':signal_metrics(predictions,refs,sorted(extras)),
                'control_candidates_after_veto':signal_metrics(predictions,refs,sorted(set(cases)-extras))}
    failed=runs/'recovery_gemma_dense12_v1'
    failed_rows=read_rows(failed/'results.jsonl');assert len(failed_rows)==1 and 'at most 4 images' in failed_rows[0]['error']
    result={'scope':'Development recovery proposals on previously reviewed clips 005,010,020. No new held-out claim and no automatic additions.',
            'reference_kind':'Astra model reference, not human gold','source_candidate_count':len(cases),
            'additional_candidate_count':len(extras),'original_peak_controls':len(cases)-len(extras),
            'reference_provenance':receipts,'reference_label_counts':dict(Counter(r['label'] for r in refs.values())),
            'conditions':conditions,'http_requests_completed':len(starts),'http_requests_failed_capability_probe':sum(r['http_requests'] for r in failed_rows),
            'http_requests_total':len(starts)+sum(r['http_requests'] for r in failed_rows),
            'extra_frame_group_retrievals':sum(r['tool_calls'] for r in raw),'evidence_images_verified':len(images),
            'candidate_errors':sum(bool(r.get('error')) for r in raw),'candidate_latency':latency(raw),
            'astra_review_tasks':3,'detector_tool':detector,
            'new_vehicle_count_authorized':False,'original_astra_32_evaluated':False,
            'limits':['Front-signal detection and novelty relative to existing vehicle records are separate tasks.',
                      'The reference-only novel-unit diagnostics use Astra identity labels; they are not an implemented runtime novelty filter.',
                      'Additional response peaks must not be added to traffic counts without physical-unit verification.',
                      'The local motion rerun differs slightly from archived output; both are retained.',
                      'Gemma accepts at most four images per request; extra evidence is requested in disjoint groups, never misreported as one twelve-image call.']}
    (runs/'recovery_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'reference_counts':result['reference_label_counts'],'http_requests':result['http_requests_total'],
                      'conditions':{k:v['all_candidates'] for k,v in conditions.items()},'detector_tool':detector},indent=2))
    return result


if __name__=='__main__':evaluate(Path('traffic_analysis'))
