"""Source timing and same-scale speed checks, separate from absolute accuracy."""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import speed
from .local_review_pipeline import utc, verify
from .prepare import digest, read_csv
from .trajectory_pair_route import read, save


def audit(data):
    selection = read(data / 'selection.json')
    baseline_dir = Path(selection['speed_file']).parent
    camera = Path('traffic_analysis/camera_403028')
    cal = json.loads((camera / 'calibration.json').read_text(encoding='utf-8-sig'))
    geo = json.loads((camera / 'geometry.json').read_text(encoding='utf-8-sig'))
    verify(Path('traffic_analysis/traffic_review_data/local_policy_v1/frozen_policy.json'))
    tracks = defaultdict(list)
    for row in read_csv(baseline_dir / 'crossing_tracks.csv.gz'):
        tracks[row['session'], row['track_id']].append(row)
    source = read_csv(baseline_dir / 'crossings.csv')
    existing = {f"{r['session']}:{r['clip_id']}:{r['track_id']}": r for r in read_csv(baseline_dir / 'speeds.csv')}
    poses = {r['clip_id']: r['pose_status'] for r in read_csv(baseline_dir / 'pose_checks.csv')}
    controls = cal['video_controls']
    x_vp = float(np.polyval(np.polyfit([p['y_px'] for p in controls], [p['x_px'] for p in controls], 1), cal['model']['h_px']))
    results = {}
    for event in source:
        key = f"{event['session']}:{event['clip_id']}:{event['track_id']}"
        hits = tracks.get((event['session'],event['track_id']), [])
        actual = speed.estimate(event, hits, poses, cal, geo, x_vp)
        for field in speed.DIAGNOSTICS:
            a, b = actual.get(field, ''), existing[key][field]
            if field in ('clip_id','session','track_id','lane','vehicle_class','eligibility_reason'):
                assert str(a) == b, (key,field,a,b)
            elif a == '' or a is None:
                assert b == '', (key,field,a,b)
            else:
                assert math.isfinite(float(a)) and abs(float(a)-float(b)) < 1e-8, (key,field,a,b)
        for field in ('provisional_kmh','fixed_260_330_kmh','timing_method_difference_kmh'):
            a = speed.to_mph(actual.get(field,'')); b = existing[key][field.replace('_kmh','_mph')]
            assert (a == '' and b == '') or (a != '' and abs(float(a)-float(b)) < 1e-8)
        local = sorted((h for h in hits if h['clip_id'] == event['clip_id'] and
            abs(float(h['clip_t_s'])-float(event['clip_t_s'])) <= 2 and
            cal['valid_y_px'][0] <= float(h['y2']) <= cal['valid_y_px'][1]), key=lambda h:float(h['clip_t_s']))
        t = np.array([float(h['clip_t_s']) for h in local]); y = np.array([float(h['y2']) for h in local])
        gates = {str(g): speed.crossing_time(t,y,g) if len(t)>1 and np.all(np.diff(t)>0) else None for g in (260,300,330)}
        results[key] = dict(baseline=existing[key], recomputed=actual, automatic_gate_times_s=gates)
    assert set(results) == set(existing) and len(results) == len(source)
    files = [baseline_dir/n for n in ('crossings.csv','crossing_tracks.csv.gz','speeds.csv','pose_checks.csv')]
    files += [camera/'calibration.json', camera/'geometry.json', Path(speed.__file__)]
    report = dict(completed_utc=utc(),records=len(results),
        estimates=sum(r['baseline']['eligibility_reason']=='estimated' for r in results.values()),
        all_stored_diagnostics_and_mph_reproduced=True, events=results,
        inputs_sha256={str(p):digest(p) for p in files},code_sha256=digest(Path(__file__)),
        mechanical_reproduction_only=True, independent_speed_accuracy_validated=False)
    save(data/'automatic_speed_audit.json',report)
    print({k:report[k] for k in ('records','estimates','all_stored_diagnostics_and_mph_reproduced')})


def evaluate(data):
    freeze = read(data/'evaluation_freeze.json')
    assert digest(Path(__file__)) == freeze['code_sha256']
    selection = read(data/'selection.json'); automatic = read(data/'automatic_speed_audit.json')
    for path,sha in automatic['inputs_sha256'].items(): assert digest(Path(path)) == sha
    cal = json.loads(Path('traffic_analysis/camera_403028/calibration.json').read_text(encoding='utf-8-sig'))
    distance = speed.speed_position(330,cal['model'])-speed.speed_position(260,cal['model'])
    selected = {r['case_id']: r for r in selection['selected']}
    details, provenance = [], []
    for batch in (1,2,3):
        folder=data/f'batch_{batch}';packet=read(folder/'packet.json');annotation=read(folder/'astra_timing.json')
        assert annotation['packet_sha256'] == digest(folder/'packet.json')
        for field in ('automatic_speed_answers_seen','candidate_model_outputs_seen','primary_reference_answers_seen_for_this_task'):
            assert annotation[field] is False
        assert annotation['reviewer_context'].strip()
        cases={c['case_id']:c for c in packet['cases']}
        assert len(annotation['items']) == len(cases) and {r['case_id'] for r in annotation['items']} == set(cases)
        for row in annotation['items']:
            case=cases[row['case_id']];event=case['event_id'];sample=selected[row['case_id']]
            assert row['event_id'] == event
            assert row['identity_status'] in ('supported','ambiguous','wrong_target','no_vehicle')
            assert row['lane_at_y300'] in ('L1','L2','L3','L4','L5','unknown')
            times={};required=set()
            for field,hashfield in [('initial_contact_sheet','initial_contact_sha256'),('trajectory_sheet','trajectory_sha256')]:
                path=Path(case[field]).resolve();assert digest(path)==case[hashfield];required.add(str(path))
            for sheet in case['sheets']:
                path=Path(sheet['path']).resolve();assert digest(path)==sheet['sha256']
                required.add(str(path));times[str(path)]=[r['clip_time_s'] for r in sheet['frames']]
            assert required <= {str(Path(p).resolve()) for p in row['all_sheets_inspected']}
            for metadata in row.get('extra_evidence',[]):
                metadata_path=Path(metadata).resolve()
                assert metadata_path.is_relative_to((folder/'extra_evidence').resolve())
                for sheet in read(metadata_path):
                    path=Path(sheet['path']).resolve();assert digest(path)==sheet['sha256']
                    times[str(path)]=[r['clip_time_s'] for r in sheet['frames']]
            gates={}
            for gate in ('260','300','330'):
                result=row['gates'][gate];bracket=result['bracket_s'];cited=[]
                for evidence in result['evidence']:
                    source=times[str(Path(evidence['sheet']).resolve())]
                    for t in evidence['frame_times_s']:
                        assert any(abs(t-s)<.0011 for s in source)
                        cited.append(t)
                if bracket is not None:
                    assert len(bracket)==2 and all(math.isfinite(t) for t in bracket) and 0<=bracket[0]<=bracket[1]<361
                    assert all(any(abs(t-c)<.0011 for c in cited) for t in bracket)
                auto=automatic['events'][event]['automatic_gate_times_s'][gate]
                gates[gate]=dict(reference_bracket_s=bracket,automatic_time_s=auto,
                    automatic_interval_gap_s=max(0.,bracket[0]-auto,auto-bracket[1]) if bracket and auto is not None else None)
            ref260,row330=gates['260']['reference_bracket_s'],gates['330']['reference_bracket_s']
            eligible=(row['identity_status']=='supported' and row['lane_at_y300'] in cal['applicable_lanes']
                and ref260 is not None and row330 is not None and row330[0]>ref260[1])
            item=dict(case_id=row['case_id'],event_id=event,source_estimated=sample['estimated'],
                source_eligibility_reason=sample['source_eligibility_reason'],identity_status=row['identity_status'],
                reference_lane=row['lane_at_y300'],source_lane=sample['source_lane'],
                lane_agrees=row['lane_at_y300']==sample['source_lane'],timing_evaluable=bool(eligible),
                gates=gates,source_speed=automatic['events'][event]['baseline'],reference=row)
            if eligible:
                transit=[row330[0]-ref260[1],row330[1]-ref260[0]]
                mph=[distance/transit[1]*3.6/speed.KM_PER_MILE,distance/transit[0]*3.6/speed.KM_PER_MILE]
                center=distance/(statistics.mean(row330)-statistics.mean(ref260))*3.6/speed.KM_PER_MILE
                item.update(reference_transit_interval_s=transit,same_scale_speed_interval_mph=mph,same_scale_midpoint_mph=center)
                for name in ('provisional_mph','fixed_260_330_mph'):
                    value=item['source_speed'][name]
                    item[name+'_comparison']=None if value=='' else dict(value=float(value),
                        in_timing_interval=mph[0]<=float(value)<=mph[1],
                        difference_from_midpoint_mph=float(value)-center,
                        distance_outside_interval_mph=max(0.,mph[0]-float(value),float(value)-mph[1]))
            details.append(item)
        provenance.append(dict(batch=batch,packet_sha256=digest(folder/'packet.json'),
            annotation_sha256=digest(folder/'astra_timing.json'),reviewer_context=annotation['reviewer_context']))
    assert len(details)==len(selected)==12
    estimated=[r for r in details if r['source_estimated']];valid=[r for r in estimated if r['timing_evaluable']]
    comparable=[r for r in valid if r['provisional_mph_comparison'] is not None]
    report=dict(completed_utc=utc(),cases=len(details),estimated_cases=len(estimated),
        rejected_control_cases=len(details)-len(estimated),estimated_timing_evaluable=len(valid),
        estimated_identity_status=dict(Counter(r['identity_status'] for r in estimated)),
        estimated_reference_lane_disagreements=sum(not r['lane_agrees'] for r in estimated),
        estimated_inside_timing_interval=sum(r['provisional_mph_comparison']['in_timing_interval'] for r in comparable),
        median_absolute_same_scale_difference_mph=statistics.median(abs(r['provisional_mph_comparison']['difference_from_midpoint_mph']) for r in comparable) if comparable else None,
        calibrated_y260_y330_distance_m=distance,details=details,provenance=provenance,
        independent_distance_scale=False,absolute_speed_accuracy_validated=False,automatic_speed_updates_allowed=False,
        selection_sha256=digest(data/'selection.json'),code_sha256=digest(Path(__file__)),
        candidate_model_requests=0,astra_review_tasks=3,
        limits=['Source-stratified subset: no full-fleet speed accuracy estimate.',
            'Astra front timing is a model reference with frame/visibility uncertainty and reused reviewer context.',
            'Both methods use the same aerial-derived provisional distance calibration.',
            'Rejected controls remain excluded; successful timing does not promote their speed.',
            'Frozen candidate inference and its primary report are unchanged.'])
    save(data/'report.json',report)
    print({k:v for k,v in report.items() if k not in ('details','provenance')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('audit','evaluate'));p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();globals()[a.action](a.data)
