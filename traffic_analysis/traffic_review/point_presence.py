"""Apply the unchanged selected point-review functions to complete source cohorts."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2

from . import anchor_point_review as original
from .evidence import SourceStore
from .prepare import digest

ROOT=Path('traffic_analysis')
DATA=ROOT/'traffic_review_data/point_presence_regression_v1'
PARENT=ROOT/'traffic_review_data/anchor_grounding_v1/inputs.json'
SELECTED=ROOT/'traffic_review_data/anchor_point_v1/inputs.json'
RUNS=ROOT/'traffic_review_runs'


def read(path):return json.loads(path.read_text())


def verify_selected():
    manifest=read(SELECTED);code=Path(__file__).parent
    for name,sha in manifest['code_sha256'].items():
        assert digest(code.parent/name)==sha==digest(SELECTED.parent/'source'/name)
    assert original.OPTIONS==manifest['options'] and original.CROP_SIDE==manifest['crop_side_px']
    integrity=read(RUNS/'anchor_point_integrity_v1.json')
    assert digest(RUNS/'anchor_point_report_v1.json')==integrity['comparison_report_sha256']
    assert digest(RUNS/'anchor_point_candidate_report_v2.json')==integrity['candidate_report_sha256']
    return manifest


def prepare():
    selected=verify_selected();parent=read(PARENT)
    if DATA.exists():raise ValueError('Preserve the existing regression inputs')
    DATA.mkdir(parents=True);cohorts={};code=Path(__file__).parent
    dependencies={**selected['code_sha256'],**{f'traffic_review/{name}':digest(code/name)
        for name in ('point_presence.py','evidence.py','protocol.py')}}
    for name,spec in parent['datasets'].items():
        data=Path(spec['source_data']);store=SourceStore(data)
        assert digest(data/'source_events.json')==spec['source_manifest_sha256']
        assert store.track_bank_sha256==spec['track_bank_sha256']
        cached={r['event_id']:r for r in parent['cases'] if r['dataset']==name}
        assert set(cached)==set(store.events)
        folder=DATA/name;folder.mkdir();(folder/'source_frames').mkdir();cases=[]
        for key,event in store.events.items():
            case_id='point_'+key.replace(':','_');pixels,meta=store.frame(event['session'],event['session_time_s'])
            assert pixels.shape==(480,640,3) and meta['source_id']==cached[key]['source_frame']['source_id']
            path=folder/'source_frames'/f'{case_id}.png'
            assert cv2.imwrite(str(path),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
            assert digest(path)==cached[key]['source_frame']['sha256']
            cases.append({'case_id':case_id,'event_id':key,'session':event['session'],
                'requested_session_time_s':event['session_time_s'],'target_xy':event['target_xy'],
                'source_frame':dict(meta,path=str(path),sha256=digest(path)),'source_pixels_unannotated':True})
        manifest={'frozen_utc':datetime.now(timezone.utc).isoformat(),'benchmark_kind':'development_regression',
            'dataset':name,'source_data':str(data),'source_manifest_sha256':spec['source_manifest_sha256'],
            'track_bank_sha256':store.track_bank_sha256,'parent_manifest':str(SELECTED),'parent_manifest_sha256':digest(SELECTED),
            'selection':'Every source event in this cohort; no reference/outcome-based filtering.',
            'source_frames_redecoded_and_match_prior':len(cases),'selection_reads_reference_labels':False,
            'prior_footage_and_references_reused':True,'cases':cases,'code_sha256':dependencies,
            'backend':'jev','condition':'anchor_crop','runtime_role':'presence_only',
            'point_type_predictions_applied':False,'independent_validation':False,
            'options':selected['options'],'crop_side_px':selected['crop_side_px']}
        (folder/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
        for relative in dependencies:
            dest=folder/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((code.parent/relative).read_bytes())
        cohorts[name]={**spec,'inputs':str(folder/'inputs.json'),'inputs_sha256':digest(folder/'inputs.json'),
            'point_run':str(RUNS/f'point_presence_regression_{name}_v1'),'cases':len(cases)}
    overall={'frozen_utc':datetime.now(timezone.utc).isoformat(),'scope':'development_regression_on_three_reused_acquisitions',
        'selection':'Every source event in all three complete prior cohorts; uncertain references remain in scoring.',
        'selection_labels_loaded':False,'datasets':cohorts,'cases':sum(v['cases'] for v in cohorts.values()),
        'planned_model_operations':sum(v['cases'] for v in cohorts.values()),'selected_backend':'jev','selected_condition':'anchor_crop',
        'selected_role':'nonvehicle detection only; retain original Gemma types and Qwen-guarded pair groups.',
        'decision_rule':'Only error-free nonvehicle labels propose exclusion. Withhold the entire prior group containing that record; never activate another group. Other labels, abstentions and errors cannot exclude records.',
        'regression_checks':['No known physical-body record excluded.','No unresolved-reference record excluded.',
            'Retain every prior genuine duplicate group.','Do not increase missed units in any cohort.',
            'Report false-trigger recall and invalid identities separately, retaining all failures.'],
        'no_independent_acceptance_claim':True,'parent_manifest_sha256':digest(PARENT),
        'selected_manifest_sha256':digest(SELECTED),'preparation_code_sha256':digest(Path(__file__))}
    (DATA/'inputs.json').write_text(json.dumps(overall,indent=2)+'\n')
    print(json.dumps({'cases':overall['cases'],'cohorts':{k:v['cases'] for k,v in cohorts.items()}}))


def run(inputs,output,resume=False):
    verify_selected();manifest=read(inputs)
    assert manifest['backend']=='jev' and manifest['condition']=='anchor_crop'
    assert manifest['options']==original.OPTIONS
    assert inputs.name=='inputs.json'
    # The original runner, prompt, crop, choice order and client are unchanged.
    # Only its input-directory parameter is supplied by this adapter.
    original.DATA=inputs.parent
    args=argparse.Namespace(backend='jev',condition='anchor_crop',output=output,access_file=None,resume=resume)
    original.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare()
    else:
        if not a.inputs or not a.output:p.error('Inputs and output are required')
        run(a.inputs,a.output,a.resume)
