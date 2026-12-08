"""Four-image-compatible packing of the unchanged event pair evidence."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import trajectory_pair_route as shared
from .prepare import digest
from .trajectory_pair_route import RUNS, read, rows, save

ORIGINAL=shared.DATA
DATA=Path('traffic_analysis/traffic_review_data/trajectory_pair_route_v2')
CONDITIONS=shared.CONDITIONS
BACKENDS=shared.BACKENDS


def prompt(case,choices):
    return shared_original_prompt(case,choices).replace(
        'Images 1-4 show each event at an earlier context time and its anchor time, labelled A or B.',
        'Images 1-2 are labelled A and B. Each contains TWO full source frames, earlier CONTEXT above ANCHOR below. Read each from TOP TO BOTTOM.').replace(
        'When images 5-6 are supplied,','When images 3-4 are supplied,')


shared_original_prompt=shared.prompt


def prepare():
    if DATA.exists():raise ValueError('Preserve existing comparison')
    original=read(ORIGINAL/'inputs.json');cases=[]
    for case in original['cases']:
        anchors=[]
        for label,parts in [('A',case['anchors'][:2]),('B',case['anchors'][2:])]:
            assert len(parts)==2 and all(f['bound_event_name']==label for f in parts)
            assert all(digest(Path(f['path']))==f['sha256'] for f in parts)
            pixels=[cv2.imread(f['path']) for f in parts]
            assert all(p.shape==(504,640,3) for p in pixels)
            frame=shared.image(DATA/'evidence'/case['pair_id']/f'{label}_anchors.png',np.concatenate(pixels,axis=0),
                {'operation':'two_full_source_frames_vertical','bound_event_name':label,
                 'source_panels':parts,'panel_height':504,'panel_order':'context_above_anchor',
                 'resize_applied':False,'source_pixels_changed':False})
            anchors.append(frame)
        cases.append(dict(case,anchors=anchors))
    code=Path(__file__).parent
    files={p:sha for p,sha in original['code_sha256'].items()}
    files.update({str((code/n).relative_to(code.parent)):digest(code/n) for n in
        ('trajectory_pair_route_v2.py','trajectory_pair_assemble_v2.py')})
    manifest=dict(original,frozen_utc=datetime.now(timezone.utc).isoformat(),cases=cases,
        packing='Two unchanged original full-frame panels stacked vertically per event. Both conditions use the same two packed anchors; trajectory condition adds two native crop strips. No resizing or enhancement.',
        maximum_images_per_request=4,prior_protocol_manifest_sha256=digest(ORIGINAL/'inputs.json'),
        protocol_change_reason='Gemma rejected the first six-image trajectory request with HTTP 400: at most four images.',
        condition_input_counts={'anchors':2,'trajectory':4},code_sha256=files)
    save(DATA/'inputs.json',manifest)
    for relative,sha in files.items():
        assert digest(code.parent/relative)==sha
        target=DATA/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((code.parent/relative).read_bytes())
    prior_runs={}
    for condition in CONDITIONS:
        run=RUNS/f'trajectory_pair_gemma_{condition}_v1';raw=rows(run/'results.jsonl')
        prior_runs[condition]={'path':str(run),'results_sha256':digest(run/'results.jsonl'),
            'http_journal_sha256':digest(run/'http_journal.jsonl'),'records':len(raw),
            'http_requests':sum(r['http_requests'] for r in raw),'case_errors':sum(bool(r.get('error')) for r in raw)}
    save(DATA/'protocol_recovery.json',{'recorded_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'API image-count compatibility correction before Qwen/JEV inference',
        'prior_runs':prior_runs,'prior_http_attempts':sum(v['http_requests'] for v in prior_runs.values()),
        'old_answers_preserved':True,'old_failed_case_preserved':True,'new_matched_comparison_restarts_all_models':True,
        'same_source_pair_selection':True,'same_source_pixels':True,'new_image_packing_changes_model_presentation':True,
        'old_new_answers_not_pooled':True})
    print(json.dumps({'pairs':len(cases),'new_planned_http_operations':len(cases)*6,
        'preserved_prior_http_attempts':sum(v['http_requests'] for v in prior_runs.values())}))


def run(args):
    shared.DATA=DATA;shared.prompt=prompt
    shared.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--backend',choices=BACKENDS);p.add_argument('--condition',choices=CONDITIONS)
    p.add_argument('--output',type=Path);p.add_argument('--access-file');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    else:
        if not a.backend or not a.condition or not a.output or a.backend=='gemma' and not a.access_file:p.error('Missing run options')
        run(a)
