"""Prepare later shared observations for every still-accepted duplicate edge."""
import copy
import math
from pathlib import Path

import cv2
import numpy as np

from .evidence import SourceStore
from .local_pipeline_overlay import accepted_pairs
from .prepare import digest
from .synchronized_pair_evidence import clipped_area, evidence, render, support
from .trajectory_pair_route import read, save
from .whole_front_v3 import utc

DATA=Path('traffic_analysis/traffic_review_data/late_joint_evidence_v1')
RUNS=Path('traffic_analysis/traffic_review_runs')
COHORTS={
    'v8':dict(inputs=Path('traffic_analysis/traffic_review_data/synchronized_merge_guard_v8/inputs.json'),
        parent=RUNS/'synchronized_merge_guard_jev_scenario_v8/pairs',
        graph=RUNS/'synchronized_merge_guard_jev_scenario_v8/accounting/identity_graph.json'),
    'v10':dict(inputs=RUNS/'local_policy_holdout_v10/guard_inputs/inputs.json',
        parent=RUNS/'local_policy_holdout_v10/guarded_pairs',
        graph=RUNS/'local_policy_holdout_v10/guarded/accounting/identity_graph.json')}


def late_support(store,pair):
    binding=support(store,pair)
    if not binding['supported']:return binding
    tracks=binding['track_ids'];low,high=binding['search_window_s'];available=[]
    for when in sorted(set(store.track_times[tracks[0]])|set(store.track_times[tracks[1]])):
        if not low<=when<=high:continue
        try: boxes=[store.track_box(key,when) for key in tracks]
        except ValueError:continue
        score=min(clipped_area(box) for box,_ in boxes)
        if score<=0:continue
        available.append(dict(session_time_s=when,score_min_visible_box_area=score,
            proposals=[dict(box_pixels=box,geometry_source=meta) for box,meta in boxes]))
    assert len(available)==binding['eligible_shared_times']
    last=available[-1]
    first=next(c for c in reversed(available[:-1]) if last['session_time_s']-c['session_time_s']>=.199)
    binding['original_area_ranked_selected']=binding['selected']
    binding['selected']=[first,last]
    binding['reason']='last_shared_observation_and_nearest_prior_shared_observation_at_least_0p2s_earlier'
    return binding


def main():
    assert not DATA.exists()
    code=Path(__file__).parent.parent
    files=[Path(__file__)]+[Path(__file__).with_name(name) for name in (
        'synchronized_guard_tool.py','synchronized_pair_evidence.py','evidence.py','short_review.py',
        'transport.py','prepare.py','trajectory_pair_route.py','local_pipeline_overlay.py','whole_front_v3.py')]+[code/'qwen_client.py']
    audits={}
    for cohort,paths in COHORTS.items():
        original=read(paths['inputs']);graph=read(paths['graph']);selected=accepted_pairs(graph)
        store=SourceStore(Path(original['source_data']))
        assert store.track_bank_sha256==original['track_bank_sha256']
        assert digest(store.data_dir/'source_events.json')==original['source_manifest_sha256']
        old={c['case_id']:c for c in original['cases']}
        assert selected<=old.keys()
        output=DATA/cohort; cases=[]; changed=0; decoded=0
        for key in sorted(selected):
            case=copy.deepcopy({k:old[key][k] for k in ('pair_id','event_a','event_b','case_id','events')})
            case['support']=late_support(store,case)
            assert case['support']['supported']
            case['evidence']=evidence(store,case,output/'evidence'/key,case['support'])
            new_hashes=[f['sha256'] for f in case['evidence']];old_hashes=[f['sha256'] for f in old[key]['evidence']]
            assert new_hashes[:2]==old_hashes[:2]
            changed+=new_hashes!=old_hashes
            case['old_input_images_sha256']=old_hashes
            case['images_changed']=new_hashes!=old_hashes
            # Reconstruct every new crop from original source PTS and renderer.
            for index,view in enumerate(case['evidence']):
                raw=view['source_frame'];pixels,meta=store.frame(case['events'][0]['session'],raw['requested_session_time_s'])
                assert meta['source_id']==raw['source_id'] and np.array_equal(pixels,cv2.imread(raw['path']))
                boxes=[(b['label'],b['box_pixels'],b['color']) for b in view['boxes']]
                anchor=view.get('target_xy') if index<2 else None
                expected=render(pixels,boxes,view['source_box_pixels'],view['title'],anchor)
                assert np.array_equal(expected,cv2.imread(view['path'])) and digest(Path(view['path']))==view['sha256']
                decoded+=1
            cases.append(case)
        save(output/'inputs.json',dict(frozen_utc=utc(),source_data=original['source_data'],
            source_manifest_sha256=original['source_manifest_sha256'],track_bank_sha256=store.track_bank_sha256,
            parent_run=str(paths['parent']),parent_results_sha256=digest(paths['parent']/'results.jsonl'),
            graph_path=str(paths['graph']),graph_sha256=digest(paths['graph']),
            selected_pairs=len(selected),cases=cases,unsupported_pairs=[],reference_labels_loaded=False,
            original_inputs=str(paths['inputs']),original_inputs_sha256=digest(paths['inputs']),
            code_sha256={str(p.relative_to(code)):digest(p) for p in files},
            rule='Keep original support bounds, event anchors, prompts and options; replace area-ranked joint frames with the latest shared frame and nearest earlier shared frame at least 0.2 s apart.',
            selection='Every edge supporting a currently accepted graph component, including all redundant edges; no reference filtering.',
            model_inference_completed=False))
        for path in files:
            dest=output/'source'/path.relative_to(code);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
        audits[cohort]=dict(cases=len(cases),changed_joint_image_sets=changed,source_views_redecoded=decoded,
                           anchor_images_unchanged=True,input_sha256=digest(output/'inputs.json'))
    save(DATA/'preparation_receipt.json',dict(completed_utc=utc(),cohorts=audits,new_model_requests=0,
        candidate_results_available=False,independent_validation=False,
        code_sha256=digest(Path(__file__)),count_graphs_unchanged=True))
    print(audits)


if __name__=='__main__':main()
