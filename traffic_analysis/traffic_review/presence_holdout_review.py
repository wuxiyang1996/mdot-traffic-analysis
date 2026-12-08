"""Source-only bindings for unchanged point and conditional-confirmation engines."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import anchor_point_review as point
from . import negative_confirmation as confirmation
from .anchor_holdout_setup import read, save
from .evidence import SourceStore
from .negative_confirmation_report import derive
from .point_presence_assemble import assemble
from .presence_holdout_index import POLICY, PACKAGE, CAPTURE, verify_policy
from .prepare import digest

RUNS=Path('traffic_analysis/traffic_review_runs')
POINTS=PACKAGE/'point_inputs'
POINT_RUN=RUNS/'presence_holdout_point_v7'
CONFIRMATIONS=PACKAGE/'confirmation_inputs'
CONFIRM_RUN=RUNS/'presence_holdout_confirmation_v7'


def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]


def bind_case(event,frame):
    return {'case_id':'point_'+event['event_id'].replace(':','_'),'event_id':event['event_id'],
        'session':event['session'],'requested_session_time_s':event['session_time_s'],
        'target_xy':event['target_xy'],'source_frame':frame,'source_pixels_unannotated':True}


def dependencies(engine):
    code=Path(__file__).parent
    original=read(Path('traffic_analysis/traffic_review_data')/engine/'inputs.json')['code_sha256']
    return {**original,**{f'traffic_review/{name}':digest(code/name) for name in
        ('presence_holdout_review.py','presence_holdout_index.py','evidence.py','protocol.py')}}


def snapshot(output,hashes):
    code=Path(__file__).parent.parent
    for relative,sha in hashes.items():
        assert digest(code/relative)==sha
        dest=output/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((code/relative).read_bytes())


def compatibility():
    """Verify all prior source bindings and every selected conditional replay."""
    verify_policy();manifest=read(confirmation.DATA/'inputs.json');bindings=0;images=0;scenarios=0
    for name,spec in manifest['cohorts'].items():
        local=read(Path(spec['inputs']));store=SourceStore(spec['source_data'])
        old={r['case_id']:r for r in rows(Path(spec['point_run'])/'results.jsonl')}
        for case in local['cases']:
            bound=bind_case(store.events[case['event_id']],case['source_frame'])
            for field in bound:assert bound[field]==case[field]
            pixels=cv2.imread(case['source_frame']['path']);assert digest(Path(case['source_frame']['path']))==case['source_frame']['sha256']
            for i,frame in enumerate(old[case['case_id']]['evidence']):
                rendered=point.render(pixels,bound['target_xy'],frame['source_box_pixels'],
                    'SAME FRAME CROP' if i else 'FULL ANCHOR')
                np.testing.assert_array_equal(rendered,cv2.imread(frame['path']));images+=1
            bindings+=1
        previous=RUNS/f'negative_confirm_candidate_jev_anchor_only_{name}_v2/combined/dashboard_review.json'
        cfg=read(previous.parent/'config.json')
        type_runs=[Path(path) for path in cfg['source_runs'] if read(Path(path)/'config.json')['backend']=='gemma'
            and all(r.get('task')=='vehicle_class' for r in rows(Path(path)/'results.jsonl'))]
        assert len(type_runs)==1
        derived=RUNS/f'presence_holdout_wrapper_point_compat_{name}'
        derive(spec,RUNS/'negative_confirm_jev_anchor_only_v1',derived)
        payload=assemble(Path(spec['inputs']),derived,Path(spec['parent_ledger']),type_runs[0],
            RUNS/f'presence_holdout_wrapper_compat_{name}')
        prior=read(previous)
        assert {e['event_id']:e['scenario'] for e in payload['events']}=={e['event_id']:e['scenario'] for e in prior['events']}
        assert payload['scenario_aggregates']==prior['scenario_aggregates'];scenarios+=len(payload['events'])
    save(PACKAGE/'wrapper_compatibility.json',{'checked_utc':datetime.now(timezone.utc).isoformat(),
        'wrapper_sha256':digest(Path(__file__)),'selected_policy_sha256':digest(POLICY),
        'source_case_bindings_checked':bindings,'prior_model_input_images_reconstructed':images,
        'selected_event_scenarios_replayed':scenarios,'aggregates_exactly_equal':True,
        'new_http_requests':0,'new_reference_annotations':0,'v7_frames_inspected':False})
    print(json.dumps({'source_bindings':bindings,'prior_images':images,'scenario_replays':scenarios}))


def prepare_points():
    verify_policy();assert read(PACKAGE/'wrapper_compatibility.json')['wrapper_sha256']==digest(Path(__file__))
    if POINTS.exists():raise ValueError('Preserve existing point inputs')
    store=SourceStore(CAPTURE/'review');POINTS.mkdir();(POINTS/'source_frames').mkdir();cases=[]
    for event in store.events.values():
        pixels,meta=store.frame(event['session'],event['session_time_s'])
        path=POINTS/'source_frames'/('point_'+event['event_id'].replace(':','_')+'.png')
        assert cv2.imwrite(str(path),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
        cases.append(bind_case(event,dict(meta,path=str(path),sha256=digest(path))))
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'benchmark_kind':'prospective_new_acquisition_same_camera',
        'source_data':str(CAPTURE/'review'),'source_manifest_sha256':digest(CAPTURE/'review/source_events.json'),
        'track_bank_sha256':store.track_bank_sha256,'parent_manifest':str(POLICY),'parent_manifest_sha256':digest(POLICY),
        'selection_policy_sha256':digest(POLICY),'selection':'Every source event; no references or model outputs loaded.',
        'reference_labels_loaded':False,'cases':cases,'backend':'jev','condition':'anchor_crop',
        'options':point.OPTIONS,'crop_side_px':point.CROP_SIDE,'code_sha256':dependencies('anchor_point_v1')}
    save(POINTS/'inputs.json',manifest);snapshot(POINTS,manifest['code_sha256'])
    print(json.dumps({'points':len(cases)}))


def prospective_context(output,inputs,stage):
    value={'actual_scope':'prospective_new_acquisition_same_camera','stage':stage,
        'selection_policy_sha256':digest(POLICY),'source_inputs_sha256':digest(inputs),
        'wrapper_sha256':digest(Path(__file__)),
        'metadata_note':'The unmodified reusable engine retains a development_reuse config label; this outer receipt records the actual frozen prospective scope.'}
    path=output/'prospective_context.json'
    if path.exists():assert read(path)==value
    else:save(path,value)


def run_points(resume=False):
    verify_policy();prospective_context(POINT_RUN,POINTS/'inputs.json','all_source_points')
    point.DATA=POINTS
    point.run(argparse.Namespace(backend='jev',condition='anchor_crop',output=POINT_RUN,access_file=None,resume=resume))


def prepare_confirmations():
    verify_policy();local=read(POINTS/'inputs.json');cfg=read(POINT_RUN/'config.json');raw=rows(POINT_RUN/'results.jsonl')
    assert cfg['manifest_sha256']==digest(POINTS/'inputs.json')
    by_id={c['case_id']:c for c in local['cases']}
    assert len(raw)==len(by_id) and {r['case_id'] for r in raw}==set(by_id)
    cases=[dict(by_id[r['case_id']],case_id='confirm_'+r['event_id'].replace(':','_'),
        dataset='v7',point_case_id=r['case_id']) for r in raw if not r.get('error') and r['prediction']=='nonvehicle']
    manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'scope':'prospective_conditional_negative_confirmation',
        'selection_policy_sha256':digest(POLICY),'parent_source_events':len(raw),
        'selection':'Every successful initial nonvehicle proposal; all other events retained, including errors.',
        'reference_labels_loaded':False,'cases':cases,'code_sha256':dependencies('negative_confirmation_v1'),
        'cohorts':{'v7':{'source_data':local['source_data'],'source_manifest_sha256':local['source_manifest_sha256'],
            'point_run':str(POINT_RUN),'point_results_sha256':digest(POINT_RUN/'results.jsonl')}}}
    save(CONFIRMATIONS/'inputs.json',manifest);snapshot(CONFIRMATIONS,manifest['code_sha256'])
    print(json.dumps({'initial_points':len(raw),'confirmation_cases':len(cases)}))


def run_confirmations(resume=False):
    verify_policy();prospective_context(CONFIRM_RUN,CONFIRMATIONS/'inputs.json','conditional_confirmation')
    confirmation.DATA=CONFIRMATIONS
    confirmation.run(argparse.Namespace(backend='jev',condition='anchor_only',output=CONFIRM_RUN,access_file=None,resume=resume))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('compatibility','prepare_points','run_points','prepare_confirmations','run_confirmations'))
    p.add_argument('--resume',action='store_true');args=p.parse_args()
    if args.stage.startswith('run_'):globals()[args.stage](args.resume)
    else:globals()[args.stage]()
